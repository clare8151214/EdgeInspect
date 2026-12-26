# ESP32-S3 六層 SubspaceAD

韌體從 USB 收到 224×224 RGB 後，在 ESP32-S3 上執行 DINOv2 Small 的 patch embedding、六個 Transformer 區塊，以及 rank-64 PCA 異常評分。保留 CLS、四個 register tokens、六個 attention heads 與 16×16 的 patch 網格。取第 3–6 層的 patch 特徵平均，回傳 256 個原始 PCA 重建殘差、異常分數與 PASS／FAIL。分數沿用專案的雙線性放大、三點高斯平滑與最高 1% 像素平均。電腦只負責輸入圖解碼、bicubic 縮放，以及測試時把熱圖對齊標註。

## 板端推論加速

主程式與第二核心共用 196.5 KiB 的內部 SRAM 暫存區。線性層分批量化輸入，兩個核心各負責一半輸出通道。Attention 每次載入一個頭的 Key 與 Value，兩個核心分別計算不同查詢位置。PCA 復用同一塊 SRAM 存放基底及其轉置。Attention 與 PCA 的 FP32 核心同時計算八個輸出，保留每個輸出的累加順序。[五張瓶身的配對實測](../../results/esp32s3-subspace-bottle/optimized/timings.csv)

### 矩陣運算與 INT8 Attention 實驗

線性層的 `edge_matvec` 每次處理同一個輸出通道的多列輸入，減少函式呼叫。量化輸入時先乘上每列共用的倒數，遇到半整數邊界再用原本的除法。FFN 將 GELU 和下一層的輸入量化合在一起，省去一次完整的 PSRAM 寫回與讀取。查表插值若接近捨入邊界，會重新呼叫 `erff`。6 KiB 的 GELU 表在開機時建好。

每張圖獨立指定 `--attention`，不改 Flash 權重、PCA 或門檻。各模式均使用 W4A8 Transformer 線性層，Softmax 正規化和 PCA 均用 FP32。下表的精度只指 Attention 內部的兩次矩陣乘法。

| 參數 | Q × Kᵀ | 注意力權重 × V | 說明 |
|---|---|---|---|
| `fp32`（預設） | FP32 | FP32 | 沿用原本的 `INFER` 指令和 `expf` |
| `qk` | INT8 | FP32 | 每個頭、每個 token 各自量化 Q、K |
| `int8` | INT8 | INT8 | V 逐通道量化，注意力權重用一次 INT8 近似 |
| `res` | INT8 | 兩次 INT8 | 第二次乘法補償權重的捨入誤差 |

三種 INT8 模式都用整數累加，還原尺度後以 FP32 計算 Softmax。先減掉每列最大值，對指數函數縮小計算區間，再用七次多項式求值。對每個尚未除以總和的權重 `w`，直接量化取 `p = floor(127w + 0.5)`。補償模式另算 `r = floor(252 × (127w − p) + 0.5)`，以 `(p × V + r × V / 252) / 127` 合併兩次乘積，再還原 V 的尺度並除以 FP32 權重總和。261 個 token 補零至 272，供 16-byte 向量指令讀取。

[實機與桌機對照](../../results/esp32s3-subspace-bottle/attention/)包含四種模式的配對影像、邊界案例及 QK 模式的 83 張實機結果。

## 跨資料集驗證

在專案根目錄執行。先依下方「重現」段落設定 `EDGEAD_DINO_MODEL_DIR` 和 `SUBSPACE_ASSETS`，後者須含原版 `w4_front.bin`、`w4_tail.bin` 和 `desktop.json`。若已取得資料，可以跳過下載指令。

```bash
export PYTHONPATH="$PWD"
export LOCO=/path/to/mvtec-loco
export AD=/path/to/mvtec-ad
hf download Rafa612/mvtec_loco --repo-type dataset \
    --revision 839fee8178c10d2e50afddc671238ba85d9975d9 \
    --include 'juice_bottle/**' --local-dir "$LOCO"
python firmware/subspace_s3/validate_transfer.py --data "$LOCO" --category juice_bottle \
    --model "$SUBSPACE_ASSETS" --out results/local/transfer
python firmware/subspace_s3/validate_transfer.py --data "$AD" --category bottle \
    --source-checks --model "$SUBSPACE_ASSETS" --out results/local/transfer
python firmware/subspace_s3/validate_transfer.py --data "$AD" --category screw metal_nut capsule \
    --model "$SUBSPACE_ASSETS" --out results/local/transfer
```

其他資料集可依 MVTec 目錄格式準備。每個產品有 `train/good`（至少 12 張）、`test/good`、`test/<瑕疵名稱>`。異常標註可用 `ground_truth/<瑕疵名稱>/<檔名>_mask.png`，或 LOCO 的 `ground_truth/<瑕疵名稱>/<檔名>/*.png`。另有 `validation/good` 時會單獨計算誤報。桌機對每個產品比較舊瓶身設定和按產品重建的設定，預設 `--seeds 11 22 33`。只有原本瓶身資料應該開 `--source-checks`。

實機 `--test-dir` 會讀取下層各資料夾的 PNG。它只更換輸入，PCA 和門檻仍為板上版本。每種資料、模式及亮度要另建輸出資料夾。下方先跑整個果汁瓶測試集，第二行示範如何複測特定明暗條件。本次實機果汁瓶只抽驗各子資料夾的前四張。

```bash
python firmware/subspace_s3/serial_eval.py --port COM3 --attention qk --profile \
    --test-dir "$LOCO/juice_bottle/test" --out results/local/loco-board
python firmware/subspace_s3/serial_eval.py --port COM3 --attention qk --input-gain 0.8 \
    --image "$AD/bottle/test/contamination/002.png" --out results/local/dark-board
```

[跨資料集報告、限制與逐張結果](../../results/esp32s3-subspace-validation/)列出哪些測試已在板端執行。原有的 `summarize.py` 專供原瓶身測試集使用。

## 模型與對照

六層線性投影的權重按輸出通道對稱量化到 4-bit，兩個權重共用一個 byte。Patch embedding 的權重採 8-bit；線性層輸入按每個 token 的峰值動態量化到 8-bit。板端分批解包權重並使用 ESP32-S3 的整數向量內積。LayerNorm、attention、殘差路徑及 PCA 保留 FP32。針對固定解析度預先計算位置編碼。未剪枝版本保留每一層全部 1,536 個 FFN 通道。

桌機比較另有兩種結構化剪枝。第一種以四張正常擬合影像估計各通道激活的 RMS，乘上輸出權重範數後保留排名最高的一半。第二種保留 75%，依中心化激活的標準差乘上輸出權重範數排名，並將刪除通道在正常樣本上的平均輸出補入下一層 bias。每種配置都重新用相同四張正常圖擬合 PCA，並用另八張正常圖校準 95% 分位門檻。結果見[瓶身測試紀錄](../../results/esp32s3-subspace-bottle/)。

## 重現

在專案根目錄使用有 PyTorch、Transformers、SciPy 與 Pillow 的環境。提供 EdgeInspect 的 DINOv2-with-registers Small 六層 checkpoint。

```bash
export PYTHONPATH="$PWD"
export EDGEAD_DINO_MODEL_DIR="/path/to/models"
# 若只有原始 12 層 checkpoint，先匯出六層
python -m edgead.export_prefix --source /path/to/original-small \
    --out "$EDGEAD_DINO_MODEL_DIR/dinov2-with-registers-small-6block"
export SUBSPACE_ASSETS="$PWD/results/local/subspace-s3-model"
python firmware/subspace_s3/export.py --data /path/to/mvtec-ad --out "$SUBSPACE_ASSETS"
ln -sf w4_front.bin "$SUBSPACE_ASSETS/front.bin"
# ESP-IDF 5.5.2 開發 shell
idf.py -C firmware/subspace_s3 -DIDF_TARGET=esp32s3 build
```

實測板有 16 MiB Flash、8 MiB Octal PSRAM。前兩個區塊、影像嵌入、PCA 與門檻編進應用程式；後四個區塊由映射的 Flash 讀取。此板的 app1 起點為 `0x340000`，額外權重 `w4_tail.bin` 起點為 `0xb00000`。這兩個位址與現有 OTA 分割表及板上資料配置有關，燒錄前須對照目標板。板端推論不需主機傳送權重。

```bash
python firmware/subspace_s3/serial_eval.py --port COM3 --image bottle.png --out measured
# 同一個韌體切換模式。每個模式分開存檔，避免混用結果。
python firmware/subspace_s3/serial_eval.py --port COM3 --image bottle.png \
    --attention qk --profile --out results/local/subspace-qk
# 使用匯出時的同一份六層 checkpoint 重跑 83 張桌機對照
python firmware/subspace_s3/attention_eval.py --data /path/to/mvtec-ad \
    --model "$SUBSPACE_ASSETS" --out results/local/attention-desktop
# 重跑加速前後使用的五張配對圖
test_dir=/path/to/mvtec-ad/bottle/test
python firmware/subspace_s3/serial_eval.py --port COM3 --out paired \
    --image "$test_dir/good/019.png" --image "$test_dir/good/000.png" \
    --image "$test_dir/broken_large/000.png" --image "$test_dir/broken_small/000.png" \
    --image "$test_dir/contamination/003.png"
# 重跑 QK 實機全測試集
python firmware/subspace_s3/serial_eval.py --port COM3 --attention qk --profile \
    --bottle-test /path/to/mvtec-ad/bottle/test --out results/local/subspace-qk-full
python firmware/subspace_s3/summarize.py --data /path/to/mvtec-ad \
    --model "$SUBSPACE_ASSETS" --measured results/local/subspace-qk-full \
    --out results/local/subspace-qk-report
```

單張輸出為一份含時間、分數與決策的 JSON，以及一份 16×16、little-endian float32 的原始分數圖。UART 速率為 921600，輸入與輸出均檢查 CRC32。彙整器僅在 83 張實機資料齊全時產生板端 AUROC。

`--profile` 在計時結束後查詢六層累計的 QKV、Attention、輸出投影、FFN 上投影與下投影時間（微秒）。下投影含 GELU，五項不含正規化、殘差及特徵累加。`summarize.py` 的 `simulation_score` 固定取自原始 W4 的 `w4_test.npz`，代表 FP32 Attention 對照。各種 INT8 模式的桌機分數由 `attention_eval.py` 另存。桌機使用 PyTorch 的指數函數與浮點歸約，模擬量化造成的差異，實際板端輸出應以串列回傳值為準。
