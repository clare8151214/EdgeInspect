#include "driver/uart.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

extern const uint8_t front[] asm("_binary_front_bin_start");
extern const uint8_t front_end[] asm("_binary_front_bin_end");
extern "C" int edge_dot(const int8_t *, const int8_t *, int);

extern "C" void edge_qk(const int8_t *, const int8_t *, int *, int);
extern "C" void edge_matvec(const int8_t *, const int8_t *, int *, int, int);
extern "C" void edge_project(const float *, const float *, float *, int, int);

namespace {
constexpr int side = 224, grid = 16, dim = 384, n = 261, rank = 64, rgb_size = side * side * 3;
constexpr int max_width = 1536;
constexpr uart_port_t uart = UART_NUM_0;
struct Header {
    char magic[4];
    uint32_t width, tail_size;
    float threshold;
};
struct Cursor {
    const uint8_t *p, *end;
    const uint8_t *take(size_t size) {
        if (size > size_t(end - p))
            abort();
        const auto *start = p;
        p += size;
        return start;
    }
    const float *floats(int count) {
        return reinterpret_cast<const float *>(take(count * sizeof(float)));
    }
};
struct Matrix {
    int in, out, bits;
    const float *scale, *bias;
    const uint8_t *packed;
};
Matrix matrix(Cursor &c, int in, int out, int bits) {
    return {in, out, bits, c.floats(out), c.floats(out), c.take(size_t(in) * out * bits / 8)};
}
struct Block {
    const float *norm1, *bias1;
    Matrix qkv, project;
    const float *scale1, *norm2, *bias2;
    Matrix up, down;
    const float *scale2;
};
Block parse(Cursor &c, int width) {
    return {c.floats(dim),
            c.floats(dim),
            matrix(c, dim, 3 * dim, 4),
            matrix(c, dim, dim, 4),
            c.floats(dim),
            c.floats(dim),
            c.floats(dim),
            matrix(c, dim, width, 4),
            matrix(c, width, dim, 4),
            c.floats(dim)};
}
template <class T> T *buffer(size_t count, int caps = MALLOC_CAP_SPIRAM) {
    auto *p =
        static_cast<T *>(heap_caps_aligned_alloc(16, count * sizeof(T), caps | MALLOC_CAP_8BIT));
    if (!p)
        abort();
    return p;
}

// The main task and one pinned worker execute the same stage on disjoint rows.
// The completion semaphore keeps captured inputs alive and orders access to scratch.
SemaphoreHandle_t work_ready, work_done;
void (*run_job)(const void *);
const void *job_context;
void worker(void *) {
    for (;;) {
        xSemaphoreTake(work_ready, portMAX_DELAY);
        run_job(job_context);
        xSemaphoreGive(work_done);
    }
}

template <typename Task> void parallel(Task task) {
    job_context = &task;
    run_job = [](const void *ctx) { (*static_cast<const Task *>(ctx))(1); };
    xSemaphoreGive(work_ready);
    task(0);
    xSemaphoreTake(work_done, portMAX_DELAY);
}

constexpr int heads = 6, head_dim = dim / heads;
constexpr int padded_n = (n + 7) & ~7;
constexpr int head_elements = padded_n * head_dim;
// Reuse internal SRAM across mutually exclusive projections, attention and PCA.
// Two passes suffice even for the 1,536-channel feed-forward input.
constexpr int cache_bytes = ((n + 1) / 2) * max_width;
static_assert(cache_bytes >= 2 * head_elements * sizeof(float));
static_assert(cache_bytes >= 2 * rank * dim * sizeof(float));
float *cache;
constexpr int columns = 16;
static_assert(dim % (2 * columns) == 0 && max_width % (2 * columns) == 0);
static_assert(head_dim % 8 == 0 && rank % 8 == 0 && dim % 8 == 0);
struct Scratch {
    int8_t *weight;
    float *output;
};
Scratch scratch[2];
uint16_t unpack[256];

void start_worker() {
    work_ready = xSemaphoreCreateBinary();
    work_done = xSemaphoreCreateBinary();
    if (!work_ready || !work_done)
        abort();
    cache = buffer<float>(cache_bytes / sizeof(float), MALLOC_CAP_INTERNAL);
    for (auto &s : scratch) {
        s.weight = buffer<int8_t>(max_width, MALLOC_CAP_INTERNAL);
        s.output = buffer<float>(n * columns, MALLOC_CAP_INTERNAL);
    }
    for (int packed = 0; packed < 256; ++packed) {
        uint8_t lo = (packed & 15) - 8;
        uint8_t hi = (packed >> 4) - 8;
        unpack[packed] = lo | (hi << 8);
    }
    if (xTaskCreatePinnedToCore(worker, "subspace", 8192, nullptr, 1, nullptr, 1) != pdPASS)
        abort();
}

float *hidden, *features, *aux, *projected, *wide, *qkv, *map224, *filtered;
uint8_t *rgb;
float patches[grid * grid];
inline int floor_int(float value) {
    int result;
    asm("floor.s %0, %1, 0" : "=a"(result) : "f"(value));
    return result;
}

// In a bounded [-127,127] row, rounding a reciprocal, a multiply and an
// addition can shift a half-step by less than 2^-14. Preserve the original
// division at those boundaries to keep the linear input codes unchanged.
inline int linear_code(float x, float scale, float inv) {
    const float shifted = x * inv + .5f;
    const int code = floor_int(shifted);
    if (fabsf((shifted - float(code)) - .5f) >= .5f - 0x1p-14f)
        return std::clamp(floor_int(x / scale + .5f), -127, 127);
    return code;
}

// GELU is only consumed by the next INT8 projection. Interpolate it to
// choose a code, falling back to the original math near a rounding boundary.
constexpr int samples_per_unit = 128, radius = 6 * samples_per_unit;
static_assert(n * columns >= max_width);
float gelu_table[2 * radius + 1];

float gelu(float x) {
    return x * .5f * (1.f + erff(x * .7071067811865475f));
}

void init_gelu() {
    for (int i = -radius; i <= radius; ++i)
        gelu_table[i + radius] = gelu(float(i) / samples_per_unit);
}

float quantize_gelu(const float *src, int8_t *dst, int count, float *tmp) {
    float peak = 0;
    for (int k = 0; k < count; ++k)
        peak = std::max(peak, src[k]);
    // GELU is increasing for x >= 0. Its negative lobe has magnitude < .18.
    // Use an exact pass for rows without a dominant positive maximum.
    if (peak < .5f) {
        peak = 1.e-12f;
        for (int k = 0; k < count; ++k) {
            tmp[k] = gelu(src[k]);
            peak = std::max(peak, fabsf(tmp[k]));
        }
        const float scale = peak / 127.f;
        for (int k = 0; k < count; ++k)
            dst[k] = std::clamp(floor_int(tmp[k] / scale + .5f), -127, 127);
        return scale;
    }
    const float scale = gelu(peak) / 127.f;
    const float inv = 1.f / scale;
    // Linear interpolation on the 1/128 grid has error <= 0.8/(8*128^2).
    // Include margin for FP32 arithmetic, reciprocal and lookup rounding.
    const float limit = .5f - (2.e-5f * inv + 0x1p-14f);
    for (int k = 0; k < count; ++k) {
        const float x = src[k];
        if (!(fabsf(x) < 6.f)) {
            dst[k] = linear_code(gelu(x), scale, inv);
            continue;
        }
        const float pos = x * samples_per_unit;
        const int i = floor_int(pos);
        const float *a = gelu_table + (i + radius);
        const float y = a[0] + (a[1] - a[0]) * (pos - float(i));
        const float shifted = y * inv + .5f;
        int code = floor_int(shifted);
        if (fabsf((shifted - float(code)) - .5f) >= limit)
            code = std::clamp(floor_int(gelu(x) / scale + .5f), -127, 127);
        dst[k] = code;
    }
    return scale;
}

void linear(Matrix m, const float *x, float *y, int rows, bool fuse_gelu = false) {
    const int stride = (m.in + 15) & ~15;
    const int tile = std::min(n, int(cache_bytes / stride));
    auto *tokens = reinterpret_cast<int8_t *>(cache);
    float scales[n];
    for (int base = 0; base < rows; base += tile) {
        const int count = std::min(tile, rows - base);
        parallel([&](int core) {
            for (int j = count * core / 2; j < count * (core + 1) / 2; ++j) {
                const float *src = x + (base + j) * m.in;
                if (fuse_gelu) {
                    // Only the 768/1536-wide down projection uses this path.
                    scales[j] = quantize_gelu(src, tokens + j * stride, m.in, scratch[core].output);
                    continue;
                }
                float peak = 1.e-12f;
                for (int k = 0; k < m.in; ++k)
                    peak = std::max(peak, fabsf(src[k]));
                const float scale = peak / 127.f;
                const float inv = 1.f / scale;
                scales[j] = scale;
                int8_t *q = tokens + j * stride;
                for (int k = 0; k < m.in; ++k)
                    q[k] = linear_code(src[k], scale, inv);
                memset(q + m.in, 0, stride - m.in);
            }
        });

        // Each core expands its own output channels once for every tile of inputs.
        parallel([&](int core) {
            const auto &s = scratch[core];
            for (int start = core * m.out / 2; start < (core + 1) * m.out / 2; start += columns) {
                for (int c = 0; c < columns; ++c) {
                    const int o = start + c;
                    if (m.bits == 8) {
                        memcpy(s.weight, m.packed + o * m.in, m.in);
                        memset(s.weight + m.in, 0, stride - m.in);
                    } else {
                        const auto *packed = m.packed + o * (m.in / 2);
                        auto *pairs = reinterpret_cast<uint16_t *>(s.weight);
                        for (int k = 0; k < m.in / 2; ++k)
                            pairs[k] = unpack[packed[k]];
                    }
                    const float scale = m.scale[o], bias = m.bias[o];
                    int dots[n];
                    if (stride % 128 == 0) {
                        edge_matvec(tokens, s.weight, dots, count, stride / 128);
                    } else {
                        for (int j = 0; j < count; ++j)
                            dots[j] = edge_dot(tokens + j * stride, s.weight, stride / 16);
                    }
                    for (int j = 0; j < count; ++j)
                        s.output[j * columns + c] = (dots[j] * scales[j]) * scale + bias;
                }
                // Write contiguous 64-byte cache lines to PSRAM.
                for (int j = 0; j < count; ++j)
                    memcpy(y + (base + j) * m.out + start, s.output + j * columns,
                           columns * sizeof(float));
            }
        });
    }
}

void normalize(const float *w, const float *b) {
    parallel([&](int core) {
        for (int t = n * core / 2; t < n * (core + 1) / 2; ++t) {
            const float *x = hidden + t * dim;
            float mean = 0, var = 0;
            for (int k = 0; k < dim; ++k)
                mean += x[k];
            mean /= dim;
            for (int k = 0; k < dim; ++k) {
                float d = x[k] - mean;
                var += d * d;
            }
            float inv = 1.f / sqrtf(var / dim + 1.e-6f);
            for (int k = 0; k < dim; ++k)
                aux[t * dim + k] = (x[k] - mean) * inv * w[k] + b[k];
        }
    });
}

// Per-vector quantization, with symmetric signed codes and one scale per row.
float quantize(const float *src, int8_t *dst, int length) {
    float peak = 1.e-12f;
    for (int i = 0; i < length; ++i)
        peak = std::max(peak, fabsf(src[i]));
    const float inv = 127.f / peak;
    for (int i = 0; i < length; ++i)
        dst[i] = floor_int(src[i] * inv + .5f);
    return peak / 127.f;
}

enum class Attention { Float, QK, Both, Residual };
Attention mode = Attention::Float;

// Softmax only needs exp(x) for x <= 0. Reduce to [-ln(2)/2, ln(2)/2]
// with a split ln(2), then evaluate a degree-7 Taylor polynomial in FP32.
// Use libm directly where the scale factor would enter the subnormal range.
float softmax_exp(float x) {
    if (!(x >= -87.f && x <= 0.f))
        return expf(x);
    const int k = floor_int(x * 1.4426950408889634f + .5f);
    const float r = (x - k * .693145751953125f) - k * 1.428606765330187e-6f;
    float p = 1.f / 5040.f;
    p = p * r + 1.f / 720.f;
    p = p * r + 1.f / 120.f;
    p = p * r + 1.f / 24.f;
    p = p * r + 1.f / 6.f;
    p = p * r + .5f;
    p = p * r + 1.f;
    p = p * r + 1.f;
    const uint32_t bits = uint32_t(k + 127) << 23;
    return p * std::bit_cast<float>(bits);
}

// Keeping this loop separate lets the compiler retain the normalizer in
// a register instead of spilling to the large attention scratch frame.
__attribute__((noinline)) float softmax_weights(float *weights, float maximum) {
    float denom = 0;
    for (int j = 0; j < n; ++j) {
        weights[j] = softmax_exp(weights[j] - maximum);
        denom += weights[j];
    }
    return denom;
}

// The dot products are INT8 with integer accumulation. Keep softmax,
// the normalizer and final rescaling in FP32. For the second product,
// quantize the unnormalized probabilities to avoid another pass.
void attention_int8() {
    constexpr int stride = (n + 15) & ~15;
    static_assert(head_dim == 64);
    static_assert((n * sizeof(float) + n + stride) * head_dim <= cache_bytes);
    float *values = cache;
    auto *keys = reinterpret_cast<int8_t *>(values + n * head_dim);
    auto *transposed = keys + n * head_dim;
    const bool av = mode != Attention::QK;
    const bool refine = mode == Attention::Residual;
    float kscale[n], vscale[head_dim];
    for (int h = 0; h < heads; ++h) {
        parallel([&](int core) {
            for (int t = core * n / 2; t < (core + 1) * n / 2; ++t) {
                const float *row = qkv + t * 3 * dim + h * head_dim;
                kscale[t] = quantize(row + dim, keys + t * head_dim, head_dim);
                memcpy(values + t * head_dim, row + 2 * dim, head_dim * sizeof(float));
            }
        });
        if (av) {
            parallel([&](int core) {
                float temp[n];
                for (int k = core * head_dim / 2; k < (core + 1) * head_dim / 2; ++k) {
                    for (int j = 0; j < n; ++j)
                        temp[j] = values[j * head_dim + k];
                    int8_t *col = transposed + k * stride;
                    vscale[k] = quantize(temp, col, n);
                    memset(col + n, 0, stride - n);
                }
            });
        }
        parallel([&](int core) {
            alignas(16) int8_t query[head_dim], p[stride] = {}, rem[stride] = {};
            int logits[n];
            float weights[n], result[head_dim];
            for (int t = core * n / 2; t < (core + 1) * n / 2; ++t) {
                const float *row = qkv + t * 3 * dim + h * head_dim;
                const float scale = .125f * quantize(row, query, head_dim);
                edge_qk(keys, query, logits, n);
                float maximum = -INFINITY;
                for (int j = 0; j < n; ++j) {
                    weights[j] = (logits[j] * scale) * kscale[j];
                    maximum = std::max(maximum, weights[j]);
                }
                const float denom = softmax_weights(weights, maximum);
                if (av) {
                    // exp(logit-max) is in [0,1]. Pad both vectors with zeros
                    // to avoid reading a partial vector at the end of 261 tokens.
                    for (int j = 0; j < n; ++j)
                        p[j] = floor_int(weights[j] * 127.f + .5f);
                    // A second INT8 vector encodes the remainder within
                    // half a quantization step. Its magnitude is <= 126.
                    if (refine)
                        for (int j = 0; j < n; ++j)
                            rem[j] = floor_int((weights[j] * 127.f - p[j]) * 252.f + .5f);
                    for (int k = 0; k < head_dim; ++k) {
                        const auto *col = transposed + k * stride;
                        float sum = edge_dot(p, col, stride / 16);
                        if (refine)
                            sum += edge_dot(rem, col, stride / 16) * (1.f / 252.f);
                        result[k] = sum * (vscale[k] * (1.f / 127.f));
                    }
                } else {
                    edge_project(weights, values, result, n, head_dim);
                }
                const float inv = 1.f / denom;
                for (int k = 0; k < head_dim; ++k)
                    aux[t * dim + h * head_dim + k] = result[k] * inv;
            }
        });
    }
}

void attention() {
    if (mode != Attention::Float) {
        attention_int8();
        return;
    }
    float *keys = cache;
    float *values = cache + head_elements;
    for (int h = 0; h < heads; ++h) {
        // One transposed key matrix and one value matrix fit together in SRAM.
        // The dot-product kernel emits eight independent columns per iteration.
        for (int t = 0; t < n; ++t) {
            const float *row = qkv + t * 3 * dim + h * head_dim;
            for (int k = 0; k < head_dim; ++k)
                keys[k * padded_n + t] = row[dim + k];
            memcpy(values + t * head_dim, row + 2 * dim, head_dim * sizeof(float));
        }
        for (int k = 0; k < head_dim; ++k)
            std::fill(keys + k * padded_n + n, keys + (k + 1) * padded_n, 0.f);
        parallel([&](int core) {
            float weights[padded_n], query[head_dim], result[head_dim];
            for (int t = core * n / 2; t < (core + 1) * n / 2; ++t) {
                memcpy(query, qkv + t * 3 * dim + h * head_dim, sizeof(query));
                edge_project(query, keys, weights, head_dim, padded_n);
                float maximum = -INFINITY;
                for (int j = 0; j < n; ++j) {
                    weights[j] *= .125f;
                    maximum = std::max(maximum, weights[j]);
                }
                float denom = 0;
                for (int j = 0; j < n; ++j) {
                    weights[j] = expf(weights[j] - maximum);
                    denom += weights[j];
                }
                edge_project(weights, values, result, n, head_dim);
                for (int k = 0; k < head_dim; ++k)
                    aux[t * dim + h * head_dim + k] = result[k] / denom;
            }
        });
    }
}

void residual(const float *scale) {
    parallel([&](int core) {
        for (int t = n * core / 2; t < n * (core + 1) / 2; ++t)
            for (int k = 0; k < dim; ++k)
                hidden[t * dim + k] += projected[t * dim + k] * scale[k];
    });
}

struct Profile {
    int64_t qkv, attention, project, up, down;
};

void transformer(const Block &b, Profile &timing) {
    normalize(b.norm1, b.bias1);
    const auto start = esp_timer_get_time();
    linear(b.qkv, aux, qkv, n);
    const auto qkv_end = esp_timer_get_time();
    attention();
    const auto attention_end = esp_timer_get_time();
    linear(b.project, aux, projected, n);
    timing.project += esp_timer_get_time() - attention_end;
    timing.qkv += qkv_end - start;
    timing.attention += attention_end - qkv_end;
    residual(b.scale1);
    normalize(b.norm2, b.bias2);
    const auto ffn_start = esp_timer_get_time();
    linear(b.up, aux, wide, n);
    const auto up_end = esp_timer_get_time();
    linear(b.down, wide, projected, n, true);
    timing.up += up_end - ffn_start;
    timing.down += esp_timer_get_time() - up_end;
    residual(b.scale2);
}

void embed(Matrix projection, const float *positions) {
    float lut[3][256];
    const float mean[] = {.485f, .456f, .406f}, stddev[] = {.229f, .224f, .225f};
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 256; ++i)
            lut[c][i] = (i / 255.f - mean[c]) / stddev[c];
    for (int py = 0; py < grid; ++py)
        for (int px = 0; px < grid; ++px)
            for (int c = 0; c < 3; ++c)
                for (int dy = 0; dy < 14; ++dy)
                    for (int dx = 0; dx < 14; ++dx) {
                        int i = (((py * grid + px) * 3 + c) * 14 + dy) * 14 + dx;
                        wide[i] = lut[c][rgb[((py * 14 + dy) * side + px * 14 + dx) * 3 + c]];
                    }
    linear(projection, wide, hidden + 5 * dim, 256);
    memcpy(hidden, positions, 5 * dim * sizeof(float));
    for (int i = 5 * dim; i < n * dim; ++i)
        hidden[i] += positions[i];
}

float scoring(const float *mean, const float *basis) {
    // Reuse the linear/attention arena for both directions of the PCA projection.
    float *transpose = cache;
    float *vectors = cache + rank * dim;
    memcpy(vectors, basis, rank * dim * sizeof(float));
    for (int r = 0; r < rank; ++r)
        for (int k = 0; k < dim; ++k)
            transpose[k * rank + r] = vectors[r * dim + k];
    parallel([&](int core) {
        float centered[dim], coeff[rank], reconstructed[dim];
        for (int p = core * grid * grid / 2; p < (core + 1) * grid * grid / 2; ++p) {
            for (int k = 0; k < dim; ++k)
                centered[k] = features[p * dim + k] * .25f - mean[k];
            edge_project(centered, transpose, coeff, dim, rank);
            edge_project(coeff, vectors, reconstructed, rank, dim);
            float s = 0;
            for (int k = 0; k < dim; ++k) {
                float d = centered[k] - reconstructed[k];
                s += d * d;
            }
            patches[p] = s;
        }
    });
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            float fy = std::clamp((y + .5f) / 14 - .5f, 0.f, 15.f),
                  fx = std::clamp((x + .5f) / 14 - .5f, 0.f, 15.f);
            int iy = int(fy), ix = int(fx), ny = std::min(iy + 1, 15), nx = std::min(ix + 1, 15);
            float a = fx - ix, b = fy - iy;
            map224[y * side + x] =
                (1 - b) * ((1 - a) * patches[iy * 16 + ix] + a * patches[iy * 16 + nx]) +
                b * ((1 - a) * patches[ny * 16 + ix] + a * patches[ny * 16 + nx]);
        }
    const float g = expf(-.5f / 16), norm = 1.f / (1 + 2 * g);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            int lo = abs(y - 1), hi = y + 1 == side ? side - 2 : y + 1;
            filtered[y * side + x] =
                (map224[y * side + x] + g * (map224[lo * side + x] + map224[hi * side + x])) * norm;
        }
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            int lo = abs(x - 1), hi = x + 1 == side ? side - 2 : x + 1;
            map224[y * side + x] =
                (filtered[y * side + x] + g * (filtered[y * side + lo] + filtered[y * side + hi])) *
                norm;
        }
    constexpr int count = side * side / 100;
    float *top = map224 + side * side - count;
    std::nth_element(map224, top, map224 + side * side);
    float sum = 0;
    for (int i = 0; i < count; ++i)
        sum += top[i];
    return sum / count;
}

void line(const char *str) {
    uart_write_bytes(uart, str, strlen(str));
}
bool receive(uint8_t *p, int len) {
    while (len > 0) {
        int got = uart_read_bytes(uart, p, len, pdMS_TO_TICKS(3000));
        if (got <= 0)
            return false;
        p += got;
        len -= got;
    }
    return true;
}
} // namespace

extern "C" void app_main() {
    Cursor c{front, front_end};
    const auto &h = *reinterpret_cast<const Header *>(c.take(sizeof(Header)));
    if (memcmp(h.magic, "DS61", 4) || !(h.width == 768 || h.width == 1536) ||
        h.tail_size > 0x500000)
        abort();
    const esp_partition_t *part = nullptr;
    ESP_ERROR_CHECK(esp_partition_register_external(esp_flash_default_chip, 0xb00000, 0x500000,
                                                    "dino_tail", ESP_PARTITION_TYPE_DATA,
                                                    ESP_PARTITION_SUBTYPE_ANY, &part));
    esp_partition_mmap_handle_t handle;
    const void *mapped;
    ESP_ERROR_CHECK(
        esp_partition_mmap(part, 0, h.tail_size, ESP_PARTITION_MMAP_DATA, &mapped, &handle));
    const auto *tail = static_cast<const uint8_t *>(mapped);
    Cursor tail_cursor{tail, tail + h.tail_size};
    const float *mean = c.floats(dim), *basis = c.floats(dim * rank);
    Matrix patch = matrix(c, 588, dim, 8);
    const float *positions = c.floats(n * dim);
    Block blocks[6];
    for (int i = 0; i < 6; ++i)
        blocks[i] = parse(i < 2 ? c : tail_cursor, h.width);
    if (c.p != c.end || tail_cursor.p != tail_cursor.end)
        abort();
    hidden = buffer<float>(n * dim);
    features = buffer<float>(256 * dim);
    aux = buffer<float>(n * dim);
    projected = buffer<float>(n * dim);
    wide = buffer<float>(n * h.width);
    qkv = buffer<float>(n * dim * 3);
    rgb = buffer<uint8_t>(rgb_size);
    map224 = buffer<float>(side * side);
    filtered = buffer<float>(side * side);
    init_gelu();
    start_worker();
    ESP_ERROR_CHECK(uart_driver_install(uart, 16384, 0, 0, nullptr, 0));
    ESP_ERROR_CHECK(uart_set_baudrate(uart, 921600));
    line("SREADY 1\n");
    char cmd[160];
    Profile timing{};
    int used = 0;
    for (;;) {
        uint8_t ch;
        if (uart_read_bytes(uart, &ch, 1, portMAX_DELAY) != 1)
            continue;
        if (ch != '\n') {
            if (ch != '\r' && used < int(sizeof(cmd)) - 1)
                cmd[used++] = ch;
            continue;
        }
        cmd[used] = 0;
        used = 0;
        if (strcmp(cmd, "PING") == 0) {
            line("SREADY 1\n");
            continue;
        }
        if (strcmp(cmd, "PROFILE") == 0) {
            snprintf(cmd, sizeof(cmd), "SPROFILE %lld %lld %lld %lld %lld\n", timing.qkv,
                     timing.attention, timing.project, timing.up, timing.down);
            line(cmd);
            continue;
        }
        unsigned len, crc;
        // An explicit command per frame keeps standard INFER requests unchanged.
        char operation[12];
        if (sscanf(cmd, "%11s %u %x", operation, &len, &crc) != 3 || len != rgb_size) {
            line("SERR command\n");
            continue;
        }
        if (strcmp(operation, "INFER") == 0)
            mode = Attention::Float;
        else if (strcmp(operation, "INFER_QK") == 0)
            mode = Attention::QK;
        else if (strcmp(operation, "INFER_INT8") == 0)
            mode = Attention::Both;
        else if (strcmp(operation, "INFER_RES") == 0)
            mode = Attention::Residual;
        else {
            line("SERR command\n");
            continue;
        }
        line("SDATA\n");
        if (!receive(rgb, len) || esp_rom_crc32_le(0, rgb, len) != crc) {
            line("SERR input\n");
            continue;
        }
        timing = {};
        int64_t start = esp_timer_get_time();
        embed(patch, positions);
        memset(features, 0, 256 * dim * sizeof(float));
        int64_t embedded = esp_timer_get_time();
        for (int i = 0; i < 6; ++i) {
            transformer(blocks[i], timing);
            vTaskDelay(1); // Let the idle task run between blocks.
            if (i >= 2)
                for (int j = 0; j < 256 * dim; ++j)
                    features[j] += hidden[5 * dim + j];
        }
        int64_t encoded = esp_timer_get_time();
        float score = scoring(mean, basis);
        int64_t end = esp_timer_get_time();
        auto hash = esp_rom_crc32_le(0, reinterpret_cast<uint8_t *>(patches), sizeof(patches));
        snprintf(cmd, sizeof(cmd), "SRESULT %.9g %.9g %d %lld %lld %lld %u %08lx\n", score,
                 h.threshold, int(score > h.threshold), embedded - start, encoded - embedded,
                 end - encoded, unsigned(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
                 (unsigned long)hash);
        line(cmd);
        uart_write_bytes(uart, patches, sizeof(patches));
    }
}
