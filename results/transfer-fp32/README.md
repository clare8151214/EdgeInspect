# 換硬體與換產品對 SubspaceAD 的影響

2026-12-12 實測。**六層 DINOv2 Small 在 RTX 5060 與 Raspberry Pi 4B 上，沿用原瓶身設定時都把果汁瓶 330 張全判為異常。** 其中 94 張其實是正常品。另外 54 張獨立驗證正常圖也全部誤報。回到 FP32 並未解決跨產品誤判。

[果汁瓶互動圖](threshold.html) 可在本機用瀏覽器開啟，切換模型、參考資料及門檻，查看誤報、漏檢與分數分布。圖中的滑桿僅供分析。下表都使用事先校準的門檻。

[逐圖分數與判定](predictions.csv) · [混淆矩陣與 AUROC](metrics.csv) · [GPU／Pi 逐組差異](paired.csv) · [權重、版本、切分及門檻](metadata.json) · [實驗程式](../../experiments/transfer_fp32/)

## 原瓶身設定能用在哪裡？

固定 MVTec AD bottle、4-shot、seed 11。各版本都用同一批 4 張正常圖擬合 PCA，另用同一批 8 張正常圖校準。下表為**正常圖誤報數**。原瓶身 83 張包含 20 張正常品與 63 張異常品，調亮、調暗與模糊是同一批影像各自施加一種變化。

| 輸入 | RTX 5060 Small | Pi 4B Small | RTX 5060 Giant 336 | ESP32-S3 版桌機模擬 |
|---|---:|---:|---:|---:|
| 原瓶身 | 1/20 | 1/20 | 1/20 | 2/20 |
| 原瓶身 RGB × 0.8 | 1/20 | 1/20 | 1/20 | 0/20 |
| 原瓶身 RGB × 1.2 | 3/20 | 3/20 | 1/20 | 4/20 |
| 原瓶身高斯模糊 | 7/20 | 7/20 | 1/20 | 7/20 |
| LOCO 果汁瓶驗證集 | 54/54 | 54/54 | 54/54 | 54/54 |
| LOCO 果汁瓶測試集 | 94/94 | 94/94 | 94/94 | 94/94 |

- 三個 FP32 設定在原瓶身的四種條件每組均檢出 63/63 張瑕疵。ESP32-S3 版的桌機模擬在調暗時檢出 61/63，其他三組均為 63/63。原瓶身另有 197 張未參與 seed 11 擬合和校準的正常訓練圖，Small 兩台都誤報 13 張。
- 直接換成果汁瓶，Small 兩台與量化模擬均檢出 236/236 張異常，Giant 檢出 236/236。當正常圖也全部誤報時，單看檢出數會高估辨識能力。Small、Giant 直接套用的影像 AUROC 分別為 39.97% 與 37.86%。
- 以 RTX 5060 Small 為例，原瓶身門檻為 0.523。正常果汁瓶分數介於 1.797 與 2.175，結構異常則介於 1.804 與 2.191，兩群分數大幅重疊。換門檻可以改變誤報數，無法改善這組分數的排序。
- [ESP32-S3 完整資料](../esp32s3-subspace-validation/)來自 W4A8 + INT8 QK 桌機模擬。先前在 ESP32-S3 上抽測 12 張果汁瓶，其中 4 張正常圖全誤報。本次在 RTX 5060 與 Pi 4B 上跑原生 FP32，沒有改寫 ESP32-S3。

## 用每個產品的正常圖重新擬合

下表是 4-shot、seed 11／22／33 的平均**影像 AUROC**，衡量異常圖的分數能否高於正常圖。每次抽樣共用同一批測試圖。Giant 的 MVTec AD 四類沿用 [E1 的 336 px 紀錄](../e1-four-class/E1-runs.csv)，果汁瓶為這次新增。Small 的四類共 490 張，與果汁瓶 330 張合計 820 張不同的測試圖。

| 產品 | RTX 5060 Small | Pi 4B Small | RTX 5060 Giant 336 | ESP32-S3 版桌機模擬 |
|---|---:|---:|---:|---:|
| 原瓶身 | 99.81% | 99.81% | 100.00% | 99.92% |
| 金屬螺帽 | 94.35% | 94.35% | 100.00% | 85.50% |
| 膠囊 | 74.92% | 74.92% | 95.29% | 69.86% |
| 螺絲 | 50.59% | 50.59% | 90.25% | 48.79% |
| 果汁瓶 | 58.73% | 58.73% | 70.58% | 58.78% |

Small 在兩台的 3,942 筆配對中，所有判定均相同，異常分數最大絕對差 4.53e-06。配對數包含不同的參考資料、同圖變化及額外正常圖。與 [Pi 既有 4-shot 紀錄](../rq1-compression/pi-bottle-shot-4/)核對，三組共 249 筆原瓶身分數與判定均相同。

### 果汁瓶重建 PCA 後的實際判定

| 模型 | seed | 結構異常檢出 | 邏輯異常檢出 | 漏檢 | 正常誤報 | 影像 AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Small GPU／Pi | 11 | 18/94 | 17/142 | 201/236 | 6/94 | 57.65% |
| Small GPU／Pi | 22 | 12/94 | 8/142 | 216/236 | 4/94 | 55.93% |
| Small GPU／Pi | 33 | 23/94 | 15/142 | 198/236 | 4/94 | 62.60% |
| Giant 336 | 11 | 82/94 | 95/142 | 59/236 | 35/94 | 76.29% |
| Giant 336 | 22 | 9/94 | 8/142 | 219/236 | 7/94 | 59.87% |
| Giant 336 | 33 | 81/94 | 78/142 | 77/236 | 30/94 | 75.58% |

只看 AUROC 無法知道實際門檻下會漏掉多少瑕疵。應按產品與拍攝條件建立參考資料，並分開驗證結構瑕疵與內容、組合等邏輯異常。表中數字只涵蓋這些產品與測試條件。

## 比較方式

- Small 用 224×224、六層 DINOv2 Small、第 3～6 層特徵及 rank 64。逐一核對兩台的權重與輸入檔 SHA-256，再各自擬合與校準。RTX 5060 關閉 TF32。兩邊都用 CPU 雙精度計算 PCA 基底，模型前向與重建殘差用各自裝置的 FP32。異常分數取平滑後最高 1% 的平均值。
- Giant 使用 [E1 上游版本](../e1-four-class/protocol.json)的特徵、PCA 與評分函式，336×336，取第 −12 至 −18 層平均，每張訓練正常圖增加 30 次旋轉，PCA 保留 99% 變異。固定門檻評估是本次新增的測試。模型、解析度、增強與 PCA 同時變動，無法從這組數據分離各項貢獻。這次沒有用 672 px 跑果汁瓶。
- 門檻為 8 張獨立校準正常圖的 95% 分位數，使用 `higher`，即 8 張的最大值。分數嚴格大於門檻才判異常。測試圖與 LOCO 驗證圖均未用於擬合或校準。`original` 固定使用原瓶身 seed 11，`target_*` 改用該產品的正常圖。原瓶身的 `original` 與 `target_11` 是同一組。
- 先將原圖縮放至各模型的輸入尺寸，再對 RGB 乘 0.8 或 1.2、四捨五入並限制在 0～255，或施加 σ = 1.2 輸入像素的高斯模糊。兩台 Small 共用相同 RGB 位元組。Giant 的輸入解析度不同。影像變化均在記憶體內進行。
- 像素 AUROC 使用專案的 128×128 評估格點，LOCO 多個瑕疵遮罩取聯集。這項指標與 LOCO 官方區域指標不同。Pi 長時間運行時板溫曾超過 80°C，因此本次只報品質，不比較延遲。
- 資料來源與授權見[前一輪資料說明](../esp32s3-subspace-validation/#資料及重現)。保留分數與必要的實驗參數，原圖與權重另存。

## 重跑

在專案根目錄設定 `AD`、`LOCO` 為包含各類別的資料夾，`EDGEAD_DINO_MODEL_DIR` 指向含 [Small 六層權重](../../deployment/README.md#在-pi-上選用六層-subspacead) 的目錄。`E1_WORKDIR` 依[上游重現說明](../../upstream/README.md)備妥原始碼、模型與套件。

```bash
export OPENBLAS_NUM_THREADS=2
export PYTHONPATH=".:upstream/e1:$E1_WORKDIR/.runtime/SubspaceAD:$E1_WORKDIR/.runtime/SubspaceAD/src"
work=results/local/transfer-fp32
python -m experiments.transfer_fp32.pack --ad "$AD" --loco "$LOCO" --out "$work/inputs"
python -m experiments.transfer_fp32.run_small --inputs "$work/inputs" --device cuda --out "$work/gpu"

# 在 Pi 4B 的專案目錄執行，先複製同一份 inputs 和六層權重，並在 Pi 設定相同的 work 相對路徑和權重環境變數
python -m experiments.transfer_fp32.run_small --inputs "$work/inputs" --device cpu --out "$work/pi"

# 將 pi 資料夾複製回桌機，在桌機執行
python -m experiments.transfer_fp32.run_giant --ad "$AD" --loco "$LOCO" --inputs "$work/inputs" --res 336 --out "$work/giant336"
python -m experiments.transfer_fp32.summarize --ad "$AD" --loco "$LOCO" --work "$work" --out "$work/report" --giant 336
```

只比較兩台 Small 時可跳過 Giant，彙整時移除 `--giant 336`。輸出的 CSV 與 JSON 可逐筆核對，互動圖是本次果汁瓶測試分數的離線快照。
