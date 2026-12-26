# 六層 SubspaceAD 跨資料集與輸入條件驗證

2026-12-12，ESP32-S3 上的瓶身模型換到果汁瓶後，正常樣本也被判成異常。桌機重建果汁瓶的 PCA 和門檻可以降低誤報，但仍會漏掉大量異常。**目前的速度和檢出結果只適用於已驗證的產品與條件。**

本輪保留六層 DINOv2 Small、224×224、W4A8 線性層、全部 FFN 通道及 rank-64 PCA。QK 指僅對 Q × Kᵀ 使用 INT8，權重與 V 相乘保留 FP32。[原板端測試與韌體雜湊](../esp32s3-subspace-bottle/attention/) · [各組完整指標](metrics.csv) · [32 次 ESP32-S3 推論](device.csv) · [板端原始分數圖](device-maps.npz)

## 1. 固定目前部署的瓶身模型

沿用 MVTec AD bottle 4-shot、seed 11 的 PCA 與門檻 0.593110979。桌機直接讀取匯出檔，驗證前後段參數。實機檢查應用程式及權重後，以 COM3 傳圖，沒有改寫 Flash。以下完整資料皆為桌機 QK 模擬，實機抽驗另列於第 3 節。

| 驗證集 | 瑕疵檢出 | 正常誤報 | Image AUROC |
|---|---:|---:|---:|
| 原 MVTec AD bottle 測試集 | 63/63 | 2/20 | 100.00% |
| 同類別另外保留的正常圖 | — | 8/197 | — |
| MVTec LOCO AD 果汁瓶 validation | — | 54/54 | — |
| MVTec LOCO AD 果汁瓶 test | 236/236 | 94/94 | 46.34% |

197 張來自原 `train/good` 的 209 張，已排除這份部署模型擬合用的 4 張與校準用的 8 張，僅作補充誤報檢查。果汁瓶為另一套拍攝資料，測試集包含 94 張結構異常、142 張邏輯異常及 94 張正常圖。原設定將 330 張全數判為異常，不能用 236/236 的單一數字代表有辨識力。

[原場景補充正常圖](bottle/unused_normals.csv) · [果汁瓶獨立驗證集](juice_bottle/validation.csv) · [果汁瓶測試集](juice_bottle/clean.csv)

### 在相同 83 張原始測試圖上改變輸入

影像先縮放到 224×224。在記憶體內將 RGB 乘以 0.8 或 1.2 再四捨五入、限幅到 0–255，或用 σ = 1.2 像素的高斯模糊。每次只改一項。這是模擬壓力測試，沒有新增獨立拍攝樣本，也沒有重新校準。

| 條件 | 檢出 | 漏檢 | 正常誤報 | Pixel AUROC |
|---|---:|---:|---:|---:|
| [原始](bottle/clean.csv) | 63/63 | 0 | 2/20 | 98.09% |
| [RGB × 0.8](bottle/dark.csv) | 61/63 | 2 | 0/20 | 98.20% |
| [RGB × 1.2](bottle/bright.csv) | 63/63 | 0 | 4/20 | 97.90% |
| [模糊](bottle/blur.csv) | 63/63 | 0 | 7/20 | 96.89% |

## 2. 保留骨幹，按產品重建 PCA 與門檻

各類別獨立使用 seed 11、22、33，各取 4 張訓練正常圖擬合 PCA，另取 8 張正常圖校準門檻。95% 分位採 `higher`，在 8 張時等於最大值。每組用 W4A8 與 FP32 Attention 建立參數，測試時將**同一組 PCA 和門檻**交給 FP32 Attention 與 INT8 QK。兩者都保留相同的量化線性層。資料夾內 `original_qk` 表示直接讀取已部署的舊參數，`target_*` 表示重新擬合，包括原類別的重跑組。

桌機三組 seed 等權平均如下。類別連結提供每組抽樣檔名、門檻、混淆矩陣與 AUROC。Pixel AUROC 統一使用 128×128 評估格點。LOCO 將每張多個區域遮罩取聯集，這是專案內部的二元定位比較，與 LOCO 官方區域指標不同。

| 產品 | 測試圖 | FP32 Attention 影像 AUROC | QK 影像 AUROC | QK 像素 AUROC |
|---|---:|---:|---:|---:|
| [原瓶身](bottle/summary.json) | 83 | 99.97% | 99.92% | 98.06% |
| [金屬螺帽](metal_nut/summary.json) | 115 | 85.53% | 85.50% | 94.59% |
| [膠囊](capsule/summary.json) | 132 | 69.90% | 69.86% | 97.63% |
| [螺絲](screw/summary.json) | 160 | 48.92% | 48.79% | 95.04% |
| [果汁瓶](juice_bottle/summary.json) | 330 | 59.07% | 58.78% | 84.13% |

果汁瓶重新擬合後的 QK 判定結果如下。不同抽樣的門檻與檢出率差別大，三次使用相同測試集，不能將其視為三倍獨立樣本。

| seed | 結構異常檢出 | 邏輯異常檢出 | 漏檢總數 | 測試集誤報 | 驗證集誤報 |
|---|---:|---:|---:|---:|---:|
| 11 | 17/94 | 20/142 | 199/236 | 11/94 | 6/54 |
| 22 | 32/94 | 35/142 | 169/236 | 7/94 | 7/54 |
| 33 | 20/94 | 24/142 | 192/236 | 4/94 | 5/54 |

兩種 Attention 的平均影像 AUROC 差距在上述五類都小於 0.3 個百分點。這只比較 QK 的額外量化影響，未隔離四位元權重、輸入解析度和骨幹截斷的影響。跨產品後需重新驗證整套檢測方法。

## 3. ESP32-S3 直接抽驗

- 果汁瓶每個測試子資料夾取編號 000–003，共 12 張。8 張異常與 4 張正常全部回報異常。
- 原瓶身另外保留的正常圖取 000–011，共 12 張，均正確通過。
- 針對桌機出現改判的四張圖做兩種亮度共 8 次。調亮後 `good/010.png` 與 `good/016.png` 在板上也誤報。調暗後 `contamination/002.png`、`contamination/019.png` 在桌機漏檢，實機分數 0.593462 與 0.595015 仍略高於門檻，判為異常。實機與桌機在門檻附近有可能改判。

每次回傳的 16×16 分數圖均檢查 CRC32，並用桌機重新計算聚合分數。實機抽驗包含特別挑出的邊界案例，不用它估計整組準確率。重新擬合的各產品參數只在桌機評估，仍保留板上原模型。

## 資料及重現

- MVTec AD 的四個類別沿用專案原始資料。參考 Bergmann 等人，CVPR 2019，*A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*。
- 果汁瓶使用 [Hugging Face 上的 Rafa612/mvtec_loco 固定版本](https://huggingface.co/datasets/Rafa612/mvtec_loco/tree/839fee8178c10d2e50afddc671238ba85d9975d9/juice_bottle)。下載 971 個資料和說明檔，逐一核對該版本的 Git 或 LFS 雜湊。[MVTec LOCO AD 官方說明](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad)對應 Bergmann 等人，IJCV 2022，*Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization*。
- 兩套原始資料均屬 MVTec Software GmbH，依 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 提供。此處保留實驗分數、指標和推論分數圖，原始影像另存本機。

[載入其他資料集與執行方式](../../firmware/subspace_s3/README.md#跨資料集驗證)
