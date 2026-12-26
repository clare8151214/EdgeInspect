# ESP32-S3 上的瓶身 PatchCore

ESP32-S3 在板上執行 INT8 ResNet18（至 layer3）、兩層 patch 特徵的池化與對齊、313 個 FP32 參考向量的最近鄰搜尋，再以校準門檻輸出 PASS／FAIL。主機解碼圖片、縮放成 224×224 的 RGB 並透過 UART 傳送。板子回傳異常分數與 28×28 的原始瑕疵分數圖，完整精度及延遲紀錄在[實機結果](../../results/esp32s3-patchcore-bottle/)。

## 傳入一張圖片

在接到板子的主機執行。這次 Windows USB 序列埠是 COM3，速率為 921600 baud。單張模式會把浮點 patch 分數保存成 TIFF。

```powershell
py -m pip install pyserial Pillow
py firmware/patchcore_s3/serial_eval.py --port COM3 --image bottle.png --out output
```

## 建立模型與韌體

在專案根目錄設定 Python 模組路徑。實測使用 PyTorch 2.11.0、torchvision 0.26.0、ESP-PPQ 1.3.16 和 ONNX 1.19.1。匯出程式會取得專案使用的 ImageNet ResNet18 權重。固定使用 MVTec AD 的 bottle、4-shot、seed 11、10% coreset。INT8 量化採用同四張擬合影像重複八輪，記憶庫由這四張的量化模擬特徵建立。另用八張獨立正常影像校準 95% 分位門檻。測試圖只用於評估。

```bash
export PYTHONPATH="$PWD"
python -m pip install -r requirements-models.txt
python -m pip install 'esp-ppq==1.3.16' 'onnx==1.19.1'
export PATCHCORE_ASSETS="$PWD/results/local/esp32s3-model"
python firmware/patchcore_s3/export.py --data data/mvtec-ad --out "$PATCHCORE_ASSETS"

# 在 ESP-IDF v5.5.2 的開發 shell 中
idf.py -C firmware/patchcore_s3 -DIDF_TARGET=esp32s3 build
```

本次板子有 16 MiB Flash、8 MiB Octal PSRAM。原有分割表列出 `app0`（0x10000）、`app1`（0x340000），有效 OTA 序號 1 指向 app0。部署前已完整備份 16 MiB，並使用 esptool 比對整片快閃記憶體。應用程式寫在 app1 的空白區段，參考向量與門檻內嵌在應用程式，獨立的 `resnet18.espdl` 從實體位址 0x800000 的空白區域讀取。兩個映像均回讀驗證後，透過第二個 OTA 選擇紀錄（0xf000）切到 app1。原 bootloader、分割表、app0、NVS 與檔案系統均保留。上述位址來自這一台板的備份及分割表。其他板子要依各自分割表規劃模型空間與開機槽位。

## 比較記憶庫選點與骨幹精度

相同的 ResNet18 INT8 骨幹也能使用 FP32 特徵選出的正常參考位置。在匯出命令加上 `--coreset-source fp32` 並指定新的輸出目錄，再以該目錄作為 `PATCHCORE_ASSETS` 重建韌體。匯出時，桌機用同四張正常圖的 FP32 特徵選出 313 個代表 patch，把這些位置上的 INT8 骨幹特徵以 FP32 存進記憶庫。板端推論流程、向量數和向量維度與原配置相同。兩種配置都用另外八張正常影像獨立計算 95% 分位門檻（`higher`）。`--seed` 預設為 11。[FP32 選點的實機對照與跨 seed 結果](../../results/esp32s3-patchcore-guided-bottle/)

使用 `--bits 16 --coreset-source fp32` 可另外匯出 INT16 骨幹。韌體建置會從模型目錄讀取位元數及骨幹檔案大小，編譯對應的啟用值型別。本板 INT16 骨幹需 5,598,784 bytes，從 `0x800000` 寫入會覆蓋既有六層 SubspaceAD 的部分權重。此次實驗先回讀比對涉及的 Flash 區域並準備可復原的映像，再暫時切換韌體及骨幹。

## 重跑板端測試

在專案根目錄執行下列步驟。若 USB 接在 Windows、資料處理在 WSL，將 `inputs` 放在雙方都能存取的位置，透過 Windows Python 執行第二步，再將量測輸出交給 WSL 彙整。

```bash
export PYTHONPATH="$PWD"
out=results/local/esp32s3-eval
python firmware/patchcore_s3/prepare_images.py data/mvtec-ad "$out/inputs"
python firmware/patchcore_s3/serial_eval.py --port COM3 --inputs "$out/inputs" --out "$out/measured"
python firmware/patchcore_s3/summarize.py --data data/mvtec-ad --model "$PATCHCORE_ASSETS" \
  --pi results/rq1-compression/pi-bottle-shot-4 --measured "$out/measured" --out "$out/results"
```

協定在每張圖開始前檢查長度，以 CRC32 驗證 RGB 輸入與回傳的 784 個浮點分數。主機往返量測從送出命令到收完分數圖，涵蓋 USB 傳輸。圖片已在計時前解碼並縮放。板端推論延遲從通過校驗後的正規化開始，到算出所有 patch 距離為止。主機依原 PatchCore 規則放大、平滑分數圖，在 128×128 固定格點與 MVTec 遮罩比較。此版本透過 USB 收圖，供已連接電腦的板子使用。
