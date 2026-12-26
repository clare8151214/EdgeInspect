#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <limits>
#include <type_traits>

#include "dl_model_base.hpp"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_flash.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

extern const uint8_t reference_data[] asm("_binary_reference_bin_start");
extern const uint8_t reference_end[] asm("_binary_reference_bin_end");

namespace {
constexpr uart_port_t uart = UART_NUM_0;
using Activation = std::conditional_t<PATCHCORE_BITS == 16, int16_t, int8_t>;
constexpr auto activation_dtype = PATCHCORE_BITS == 16 ? dl::DATA_TYPE_INT16 : dl::DATA_TYPE_INT8;
constexpr int side = 224, grid = 28, dim = 256;
constexpr size_t rgb_bytes = side * side * 3;
constexpr int batch = 8;
struct BankHeader { char magic[4]; uint32_t count, dim; float threshold; };
static_assert(sizeof(BankHeader) == 16);
float patches[grid * grid];  // Raw squared nearest-neighbour distances.

class TensorView {
public:
    TensorView(dl::TensorBase *t, int h, int c) : tensor(t), height(h), channels(c) {
        nhwc = t->shape == std::vector<int>({1,h,h,c});
        ESP_ERROR_CHECK(nhwc || t->shape == std::vector<int>({1,c,h,h}) ? ESP_OK : ESP_ERR_INVALID_SIZE);
        ESP_ERROR_CHECK(t->dtype == activation_dtype && !t->exponent.is_per_channel() ? ESP_OK : ESP_ERR_NOT_SUPPORTED);
        data = t->get_element_ptr<Activation>();
        scale = std::ldexp(1.0f, int(t->exponent));
    }
    int offset(int y, int x, int c) const {
        return nhwc ? (y * height + x) * channels + c : (c * height + y) * height + x;
    }
    dl::TensorBase *tensor;
    int height, channels;
    bool nhwc;
    Activation *data;
    float scale;
};

float *allocate_floats(size_t count, uint32_t caps) {
    auto *data = static_cast<float *>(heap_caps_aligned_alloc(16, count*sizeof(float), caps | MALLOC_CAP_8BIT));
    if (!data) abort();
    return data;
}

// Fuse torch unfold(3x3, padding=1), adaptive pooling to 256, then adjacent-pair averaging.
void pool(const TensorView &v, float *output) {
    const int length = v.channels * 9;
    for (int y=0; y<v.height; ++y) for (int x=0; x<v.height; ++x) {
        for (int j=0; j<dim; ++j) {
            int first = j * length / dim;
            int last = ((j+1)*length + dim-1) / dim;
            int sum = 0;
            for (int k=first; k<last; ++k) {
                int yy = y + (k%9)/3 - 1, xx = x + k%3 - 1;
                if (unsigned(yy)<unsigned(v.height) && unsigned(xx)<unsigned(v.height))
                    sum += v.data[v.offset(yy,xx,k/9)];
            }
            float value = (0.5f * v.scale * sum) / (last-first);
            float &out = output[(y*v.height+x)*128 + j/2];
            if (j%2 == 0) out = value; else out += value;
        }
    }
}

void interpolate_patch(const float *lo, const float *hi, int i, float *dst) {
    memcpy(dst, lo+i*128, 128*sizeof(float));
    // layer3 is 14x14. Bilinear upsampling to 28x28 uses align_corners=false.
    float y = std::clamp((i/grid + 0.5f)*0.5f-0.5f, 0.0f, 13.0f);
    float x = std::clamp((i%grid + 0.5f)*0.5f-0.5f, 0.0f, 13.0f);
    int iy = int(y), ix = int(x), ny = std::min(iy+1,13), nx = std::min(ix+1,13);
    float a = x-ix, b = y-iy;
    for (int k=0; k<128; ++k) {
        float top=(1-a)*hi[(iy*14+ix)*128+k]+a*hi[(iy*14+nx)*128+k];
        float bottom=(1-a)*hi[(ny*14+ix)*128+k]+a*hi[(ny*14+nx)*128+k];
        dst[128+k]=(1-b)*top+b*bottom;
    }
}

void score(const float *lo, const float *hi, const float *bank, int count, float *tile, float *prototype) {
    for (int i=0; i<grid*grid; i+=batch) {
        for (int t=0; t<batch; ++t) {
            interpolate_patch(lo,hi,i+t,tile+t*dim);
            patches[i+t]=INFINITY;
        }
        for (int b=0; b<count; ++b) {
            memcpy(prototype, bank+b*dim, dim*sizeof(float));
            for (int t=0; t<batch; ++t) {
                const float *query=tile+t*dim;
                float distance=0;
                for (int k=0; k<dim; ++k) {
                    float d=query[k]-prototype[k];
                    distance += d*d;
                }
                patches[i+t]=std::min(patches[i+t],distance);
            }
        }
        if ((i%64)==0) vTaskDelay(1);
    }
}

void send_line(const char *s) { uart_write_bytes(uart,s,strlen(s)); }

bool read_frame(uint8_t *dst, size_t n) {
    size_t used=0;
    while (used<n) {
        int got=uart_read_bytes(uart,dst+used,n-used,pdMS_TO_TICKS(2000));
        if (got<=0) return false;
        used+=got;
    }
    return true;
}
} // namespace

extern "C" void app_main() {
    const auto &header=*reinterpret_cast<const BankHeader *>(reference_data);
    ESP_ERROR_CHECK(memcmp(header.magic,"PCB1",4)==0 && header.dim==dim && header.count==313 &&
        reference_end-reference_data == int(sizeof(header)+header.count*dim*sizeof(float)) ? ESP_OK : ESP_ERR_INVALID_SIZE);
    const float *bank=reinterpret_cast<const float *>(reference_data+sizeof(header));
    // Keep frozen parameters in mapped flash and reserve scarce internal RAM for UART and hot scratch.
    const esp_partition_t *model_partition = nullptr;
    ESP_ERROR_CHECK(esp_partition_register_external(esp_flash_default_chip, 0x800000, PATCHCORE_MODEL_REGION,
                    "pc_model", ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, &model_partition));
    dl::Model model("pc_model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION,
                    0, dl::MEMORY_MANAGER_GREEDY, nullptr, false);
    auto &inputs=model.get_inputs();
    auto &outputs=model.get_outputs();
    ESP_ERROR_CHECK(inputs.count("rgb") && outputs.count("layer2") && outputs.count("layer3") ? ESP_OK : ESP_ERR_NOT_FOUND);
    TensorView input(inputs.at("rgb"),side,3), layer2(outputs.at("layer2"),28,128), layer3(outputs.at("layer3"),14,256);
    float *lo=allocate_floats(grid*grid*128,MALLOC_CAP_SPIRAM);
    float *hi=allocate_floats(14*14*128,MALLOC_CAP_SPIRAM);
    float *tile=allocate_floats(batch*dim,MALLOC_CAP_INTERNAL);
    float *prototype=allocate_floats(dim,MALLOC_CAP_INTERNAL);
    auto *rgb=static_cast<uint8_t *>(heap_caps_malloc(rgb_bytes,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
    if (!rgb) abort();
    const float mean[]={0.485f,0.456f,0.406f}, stddev[]={0.229f,0.224f,0.225f};
    Activation lut[3][256];
    for (int c=0;c<3;++c) for (int v=0;v<256;++v) {
        float q=(v/255.f-mean[c])/(stddev[c]*input.scale);
        lut[c][v]=std::clamp(int(floorf(q+0.5f)), int(std::numeric_limits<Activation>::min()),
                            int(std::numeric_limits<Activation>::max()));
    }
    ESP_ERROR_CHECK(uart_driver_install(uart, 16384, 0, 0, nullptr, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(uart,921600));
    send_line("PCREADY 1\n");
    char line[128];
    size_t pos=0;
    for (;;) {
        uint8_t ch;
        if (uart_read_bytes(uart,&ch,1,portMAX_DELAY)!=1) continue;
        if (ch!='\n') {
            if (ch!='\r' && pos<sizeof(line)-1) line[pos++]=ch;
            continue;
        }
        line[pos]=0; pos=0;
        if (strcmp(line,"PING")==0) { send_line("PCREADY 1\n"); continue; }
        unsigned length,crc;
        if (sscanf(line,"INFER %u %x",&length,&crc)!=2 || length!=rgb_bytes) { send_line("PCERR command\n"); continue; }
        send_line("PCDATA\n");
        if (!read_frame(rgb,rgb_bytes) || esp_rom_crc32_le(0,rgb,rgb_bytes)!=crc) {
            send_line("PCERR frame\n"); continue;
        }
        int64_t start=esp_timer_get_time();
        for (int y=0;y<side;++y) for (int x=0;x<side;++x) for (int c=0;c<3;++c)
            input.data[input.offset(y,x,c)]=lut[c][rgb[(y*side+x)*3+c]];
        int64_t cnn=esp_timer_get_time();
        model.run();
        int64_t head=esp_timer_get_time();
        pool(layer2,lo); pool(layer3,hi);
        score(lo,hi,bank,header.count,tile,prototype);
        int64_t end=esp_timer_get_time();
        const float max_score=*std::max_element(patches,patches+grid*grid);
        uint32_t hash=esp_rom_crc32_le(0,reinterpret_cast<uint8_t *>(patches),sizeof(patches));
        snprintf(line,sizeof(line),"PCRESULT %.9g %.9g %d %lld %lld %lld %u %08lx\n",
                 max_score,header.threshold,int(max_score>header.threshold),cnn-start,head-cnn,end-head,
                 unsigned(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),(unsigned long)hash);
        send_line(line);
        uart_write_bytes(uart,patches,sizeof(patches));
    }
}
