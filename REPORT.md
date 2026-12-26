# 少樣本工業異常偵測實驗報告

## 實驗協定

使用 MVTec AD 的 `bottle`、`screw`、`metal_nut`、`capsule`。雲端實驗使用 Linux x86_64 CPU、PyTorch 2.8.0+cpu、batch size 1 及 2 個 PyTorch 執行緒。實驗在同一組類別、seed 與 shot 內使用相同的正常參考影像、校正影像與測試樣本。門檻根據 8 張額外、獨立的訓練正常影像，用事先選定的 95% 經驗分位數與 `higher` 規則取得。以超過門檻為異常。測試集的影像標籤和像素遮罩用於評估。

可移植實作的結果分別以全測試集與限量子集呈現。全測試集包含四類共 490 張測試影像。限量子集在每類各取 12 張正常與 12 張異常影像，異常樣本依瑕疵類型輪流選取。兩組的 Pixel AUROC 格點不同，結果表保留 `test_scope` 與 `pixel_grid`。

## E1 共同協定基準

設定為 seed 11、2-shot、輸入 112×112。使用四類完整測試集，Pixel AUROC 以共同的 224×224 格點評估。下表為各類別先計算指標，再取四類等權平均。

| 指標 | SubspaceAD · DINOv2 Small · rank 16 | PatchCore · ResNet18 · 10% coreset |
|---|---:|---:|
| Image AUROC ↑ | 0.6868 | 0.6228 |
| Pixel AUROC ↑ | 0.9333 | 0.8761 |
| Defect Recall ↑ | 43.76% | 39.47% |
| False Positive Rate ↓ | 12.37% | 17.78% |
| 推論 P95 ↓ | 65.19 ms | 64.31 ms |
| 端到端 P95 ↓ | 89.28 ms | 91.76 ms |
| 峰值 RSS ↓ | 540.48 MiB | 407.12 MiB |
| 骨幹 P50 ↓ | 32.16 ms | 13.62 ms |
| 異常評分 P50 ↓ | 0.143 ms | 1.121 ms |
| 模型狀態大小 ↓ | 84.15 MiB | 10.63 MiB |
| 特徵儲存大小 ↓ | 25.50 KiB | 39.00 KiB |

在這組條件下，SubspaceAD 的影像與像素 AUROC 較高，PatchCore 的模型狀態與峰值 RSS 較小。SubspaceAD 的 PCA 狀態小於這組 PatchCore coreset，但骨幹計算 P50 仍約是後者 2.36 倍。因此需要同時看骨幹、特徵與評分成本，再解讀端到端延遲。以同一 seed 觀察，瓶身兩個方法的 Image AUROC 皆高於 0.94，螺絲均約為 0.5。整體平均會掩蓋這種物件差異。

## E1 上游基準的四類完整測試集

在 RTX 5060（8 GB）上完成四類、1／2／4-shot、三組 seed 的 108 組評估。每一個配置使用相同的 36 組切分，完整測試集共 490 張。表中 AUROC 以百分制呈現，每個 seed 先等權平均四個類別，再取三個 seed 的平均與樣本標準差。

| 方法 | 輸入（px） | Shot | Image AUROC（%） | Pixel AUROC（%） |
|---|---:|---:|---:|---:|
| PatchCore | 224 | 1 | 72.20 ± 0.74 | 93.10 ± 0.09 |
| PatchCore | 224 | 2 | 78.40 ± 3.84 | 94.78 ± 0.55 |
| PatchCore | 224 | 4 | 82.41 ± 0.70 | 95.99 ± 0.36 |
| SubspaceAD | 336 | 1 | 94.00 ± 2.36 | 98.11 ± 0.12 |
| SubspaceAD | 336 | 2 | 94.47 ± 1.60 | 98.27 ± 0.06 |
| SubspaceAD | 336 | 4 | 96.39 ± 0.68 | 98.35 ± 0.05 |
| SubspaceAD | 672 | 1 | 95.71 ± 1.78 | 98.31 ± 0.07 |
| SubspaceAD | 672 | 2 | 96.14 ± 0.94 | 98.43 ± 0.08 |
| SubspaceAD | 672 | 4 | 97.15 ± 0.19 | 98.51 ± 0.03 |

PatchCore 224 px 和 SubspaceAD 336 px 使用官方入口。SubspaceAD 672 px 使用本組的記憶體調整。同解析度下，單張參考影像的融合特徵與顯著圖皆與完整 attention 紀錄逐元素相同。這項核對涵蓋一張影像。上游 Giant 在桌機的品質結果與下方 Pi 的 Small 骨幹分別量測。[108 組明細](results/e1-four-class/E1-runs.csv) · [特徵核對](results/e1-four-class/feature-validation.json) · [重現命令](upstream/README.md)

## E2 少樣本比較

固定 seeds 11、22、33，在四類、兩種方法、三種 shot 數下完成 72 次量測。每類使用 24 張測試影像，Pixel AUROC 使用 128×128 格點。Image AUROC 以每 seed 的四類平均報告均值與樣本標準差，其餘指標報告四類三個 seeds 的平均。

| Shots | 方法 | Image AUROC | Pixel AUROC | Recall | FPR |
|---:|---|---:|---:|---:|---:|
| 1 | SubspaceAD | 0.6759 ± 0.0608 | 0.9420 | 38.89% | 11.11% |
| 1 | PatchCore | 0.6418 ± 0.0288 | 0.8641 | 27.08% | 6.25% |
| 2 | SubspaceAD | 0.6672 ± 0.0571 | 0.9444 | 40.97% | 10.42% |
| 2 | PatchCore | 0.6545 ± 0.0301 | 0.8949 | 37.50% | 11.11% |
| 4 | SubspaceAD | 0.6829 ± 0.0419 | 0.9508 | 40.97% | 14.58% |
| 4 | PatchCore | 0.6788 ± 0.0276 | 0.9181 | 45.14% | 15.97% |

從 1-shot 增至 4-shot 時，PatchCore 的平均 Recall 增加約 18 個百分點，FPR 也增加約 10 個百分點。SubspaceAD 的 Pixel AUROC 提升約 0.009，Image AUROC 的變化小於三個 seeds 的標準差。兩者都需要用足夠的正常校正影像驗證最終產線門檻。

## E3／E4 特徵壓縮

固定 2-shot、seed 11、112×112 輸入，使用和 E2 相同的限量測試集。表內為四類平均值。特徵儲存計算 PCA 的均值與基底，或 coreset 保留向量的位元組數。

| 配置 | 特徵儲存 | Image AUROC | Pixel AUROC | 異常評分 P50 |
|---|---:|---:|---:|---:|
| SubspaceAD，rank 8 | 13.50 KiB | 0.6684 | 0.9311 | 0.146 ms |
| SubspaceAD，rank 16 | 25.50 KiB | 0.6771 | 0.9483 | 0.145 ms |
| SubspaceAD，rank 32 | 49.50 KiB | 0.7170 | 0.9520 | 0.157 ms |
| PatchCore，2.5% | 9.00 KiB | 0.5417 | 0.6390 | 0.167 ms |
| PatchCore，5% | 19.00 KiB | 0.6163 | 0.8481 | 0.157 ms |
| PatchCore，10% | 39.00 KiB | 0.6354 | 0.8970 | 0.201 ms |
| PatchCore，25% | 98.00 KiB | 0.6719 | 0.9078 | 0.208 ms |

由 rank 32 壓至 rank 8，特徵空間減少 72.7%，Image AUROC 降低 0.0486。PatchCore 由 25% 降至 2.5% 時，特徵空間減少 90.8%，Pixel AUROC 由 0.9078 降至 0.6390。這兩組的異常評分 P50 變動約為百分之一至百分之四毫秒，較大的儲存節省只帶來有限的評分時間變化。

### RQ1　壓縮的代價如何隨 shot 數改變？

固定 224 px，使用部署版 DINOv2 Small 與 ResNet18，在四類全部 490 張測試影像上比較 8 個配置。1／2／4-shot 共用 E1 的巢狀正常樣本切分與 seeds 11、22、33，共 288 組。下表為壓縮後減去壓縮前的 AUROC **百分點**。先在同一類別、shot、seed 內配對，再等權平均四類與三個 seed。Pixel AUROC 採 128×128 格點。

| Shot | SubspaceAD rank 64 → 16，Image | SubspaceAD rank 64 → 16，Pixel | PatchCore 10% → 2.5%，Image | PatchCore 10% → 2.5%，Pixel |
|---|---:|---:|---:|---:|
| 1 | −2.32 | −1.31 | −4.37 | −15.35 |
| 2 | −3.51 | −1.43 | −4.75 | −5.91 |
| 4 | −3.61 | −1.54 | −2.79 | −3.08 |

**PatchCore 的 1-shot 定位對記憶庫壓縮最敏感。** 在 1-shot，10% 與 2.5% 分別保留 78 與 19 個向量，Pixel AUROC 由 93.18% 降至 77.83%。在 4-shot，兩者保留 313 與 78 個向量，Pixel AUROC 由 95.75% 降至 92.67%。其中 1-shot 的 `capsule` 與 `metal_nut` 定位降幅分別為 26.01 與 22.89 個百分點，`screw` 為 2.46 個百分點。較多正常樣本在相同比例下也增加了實際保留向量數，這個實驗量到兩者的合併效果。

**SubspaceAD 的定位降幅較穩定。** Rank 64 → 16 的參考特徵由 97.5 降到 25.5 KiB，在三種 shot 下的 Pixel AUROC 都下降約 1.3～1.5 個百分點。影像層級的影響依類別而異，例如 4-shot 的 `bottle` Image AUROC 維持相同，`capsule` 卻下降 13.66 個百分點。

另依上一節 112 px 的原條件補跑三種 shot，共 84 組（每類 24 張、seed 11）。其中原有的 28 組 2-shot 對照，擬合、校準與測試檔名均相符，Image AUROC、TP 與 FP 全數相同，Pixel AUROC 的最大絕對差為 0.00000024。兩種解析度的樣本範圍與 seed 數不同，請在各自的資料表內比較壓縮效果。[逐組結果與重跑方法](results/rq1-compression/) · [各配置平均與標準差](results/rq1-compression/summary.csv) · [配對差值與標準差](results/rq1-compression/paired.csv)

![四類完整測試集上，不同 PCA rank 與記憶庫比例在三種 shot 下的影像與定位 AUROC](results/rq1-compression/quality-224.png)

## E5 解析度與骨幹

維持 E3／E4 的測試範圍、seed 和 shot，從 112 提高至 168 像素。兩個配置的四類平均 Image AUROC 都提升。PCA rank 固定後，SubspaceAD 的特徵儲存維持 25.50 KiB。PatchCore 保留固定比例，影像產生的 patch 數量增加後，memory bank 由 39.00 KiB 增至 88.00 KiB。

| 可移植配置 | 輸入 | Image AUROC | Pixel AUROC | 端到端 P95 | 峰值 RSS |
|---|---:|---:|---:|---:|---:|
| DINOv2 Small · rank 16 | 112 px | 0.6771 | 0.9483 | 61.76 ms | 539.08 MiB |
| DINOv2 Small · rank 16 | 168 px | 0.7361 | 0.9542 | 107.01 ms | 542.49 MiB |
| ResNet18 · coreset 10% | 112 px | 0.6354 | 0.8970 | 52.42 ms | 407.17 MiB |
| ResNet18 · coreset 10% | 168 px | 0.7031 | 0.9308 | 58.78 ms | 407.05 MiB |

骨幹比較另使用每類 8 張正常與 8 張異常測試影像，完成四類共 32 次量測。維持 2-shot、seed 11 與 128×128 像素評估格點。SubspaceAD 固定 rank 64，PatchCore 固定 10% coreset。以下為此子集的四類平均。 [骨幹比較原始結果](results/cloud-backbones/runs.csv) · [骨幹比較 Pareto 圖](results/cloud-backbones/pareto.png)

| 骨幹 | 輸入 | Image AUROC | Pixel AUROC | 端到端 P95 | 峰值 RSS |
|---|---:|---:|---:|---:|---:|
| DINOv2 Small | 112 px | 0.7227 | 0.9635 | 79.48 ms | 539.94 MiB |
| DINOv2 Base | 112 px | 0.7891 | 0.9661 | 170.53 ms | 789.64 MiB |
| DINOv2 Small | 168 px | 0.7812 | 0.9729 | 115.39 ms | 541.70 MiB |
| DINOv2 Base | 168 px | 0.7891 | 0.9720 | 250.45 ms | 794.23 MiB |
| ResNet18 | 112 px | 0.6680 | 0.9293 | 52.60 ms | 407.13 MiB |
| Wide ResNet50 | 112 px | 0.6836 | 0.9279 | 73.60 ms | 714.56 MiB |
| ResNet18 | 168 px | 0.7344 | 0.9485 | 54.41 ms | 407.14 MiB |
| Wide ResNet50 | 168 px | 0.7500 | 0.9584 | 109.60 ms | 714.56 MiB |

在 168 px 下，DINOv2 Base 相對 Small 的 Image AUROC 增加約 0.008，端到端 P95 約為 2.17 倍。Wide ResNet50 相對 ResNet18 的 Image AUROC 增加約 0.016，端到端 P95 約為 2.01 倍。這些結果能界定雲端 CPU 上的候選配置，板端因運算裝置不同需要各自量測。

## 雲端 Pareto 比較

下圖對同一組類別、seed 與測試影像比較。實心代表在 Image AUROC、Pixel AUROC、端到端 P95 延遲和峰值 RSS 的共同目標下位於 Pareto 前緣，點大小表示峰值 RSS。這組 2-shot 限量測試中，DINOv2 Small 168 px 的影像與像素 AUROC 最高，ResNet18 168 px 的峰值 RSS 與延遲較低，可以作為另一個部署候選。板端取捨需以 E6 的硬體資料重算。 [原始結果](results/cloud/runs.csv) · [配對壓縮比較](results/cloud-ablation/pareto.csv)

![雲端 CPU 的品質、延遲及記憶體 Pareto 圖](results/cloud-ablation/pareto.png)

## E6 實機延遲與記憶體

以 Pi 4B（8 GB）和 i7-14700（WSL2）對測 MVTec AD 的 `bottle`。兩台均使用 CPU、4 執行緒、batch size 1、2-shot 與 seeds 11、22、33。每組暖機 3 次，再評估完整 83 張影像。表中是含 PNG 解碼的端到端 P95（三個 seed 的中位數）與獨立行程自啟動至擬合、校準、推論的最高 RSS（三個 seed 的最大值）。

| 配置 | 輸入（px） | Pi P95（ms） | i7 P95（ms） | Pi RSS（MiB） | i7 RSS（MiB） |
|---|---:|---:|---:|---:|---:|
| PatchCore · ResNet18 | 224 | 279.5 | 34.9 | 400.3 | 397.5 |
| PatchCore · ResNet18 | 336 | 564.1 | 58.3 | 401.3 | 397.2 |
| SubspaceAD · DINOv2 Small | 224 | 756.5 | 78.1 | 548.6 | 513.6 |
| SubspaceAD · DINOv2 Small | 336 | 1761.1 | 158.6 | 574.1 | 532.7 |

Pi 連續量測的最高採樣溫度為 84.2°C，韌體曾回報限頻。結果反映該板的散熱與運轉條件。[完整比較表](results/e6-bottle-cpu/comparison.csv) · [比較圖](results/e6-bottle-cpu/latency-memory.png) · [溫度紀錄](results/e6-bottle-cpu/pi4b/thermal.csv)

### Pi 六層骨幹與特徵壓縮

另在 Pi 4B 以相同的 `bottle` 2-shot 切分與 224 px 比較五個配置，逐張輪替執行順序並重新量測各自的基準。延遲為三個 seed 各自計算單張百分位後的中位數，AUROC 為三個 seed 的平均。Pixel AUROC 使用 128×128 格點。表中骨幹大小按權重與持久緩衝區位元組計算。

| 配置 | 骨幹（MiB） | 參考特徵（KiB） | 端到端 P50（ms） | P95（ms） | Image AUROC（%） | Pixel AUROC（%） |
|---|---:|---:|---:|---:|---:|---:|
| SubspaceAD 12 層，rank 64 | 84.15 | 97.5 | 720.9 | 733.3 | 99.76 | 98.55 |
| SubspaceAD 6 層，rank 64 | 43.51 | 97.5 | 413.4 | 424.0 | 99.76 | 98.55 |
| SubspaceAD 12 層，rank 16 | 84.15 | 25.5 | 718.3 | 730.8 | 99.76 | 97.33 |
| PatchCore 10% coreset | 10.63 | 156.0 | 274.1 | 282.4 | 98.33 | 98.19 |
| PatchCore 2.5% coreset | 10.63 | 39.0 | 270.7 | 277.7 | 97.43 | 96.02 |

### Pi 4B 的 1／2／4-shot 配對結果

這三種 shot 共用 83 張瓶身影像（20 張正常、63 張瑕疵）。每個 shot 評估五個配置、三個 seed。兩個差值欄都用壓縮後減去壓縮前，單位是 AUROC 百分點。

| Shot | 十二層 → 六層端到端 P50（ms） | P50 降幅 | PCA rank 64 → 16 的 Pixel AUROC 差值 | 記憶庫 10% → 2.5% 的 Pixel AUROC 差值 |
|---|---:|---:|---:|---:|
| 1 | 721.0 → 411.9 | 42.9% | −1.10 個百分點 | −10.03 個百分點 |
| 2 | 720.9 → 413.4 | 42.7% | −1.22 個百分點 | −2.17 個百分點 |
| 4 | 732.5 → 421.0 | 42.5% | −1.21 個百分點 | −0.67 個百分點 |

在 747 次「同一影像、同一 shot、同一 seed」的配對中，rank 64 的六層與十二層 SubspaceAD 異常分數、PASS／FAIL 判定及原尺寸熱圖雜湊逐張相同，九組校準門檻也相同。六層版保留第 3～6 層的特徵，省下讀取這些特徵後的骨幹計算。PatchCore 的記憶庫縮到 2.5% 時，1-shot 定位損失最大。與桌機 224 px 瓶身結果逐組核對，兩種 PCA rank 與兩種記憶庫比例共 36 組配對，Image AUROC 全部相同，Pixel AUROC 最大絕對差小於 0.00000008（0～1 尺度）。

1-shot 的 seed 33 曾於計時途中暫停，表內採用從暖機到最後一張均連續執行的重測結果。延遲取同一 shot 內的配對配置作比較，各次板溫與韌體旗標收錄於原始 JSON。[三種 shot 的 15 個配置結果](results/rq1-compression/pi-bottle-comparison.csv) · [1-shot 逐張驗證](results/rq1-compression/pi-bottle-shot-1/validation.csv) · [2-shot 逐張驗證](results/pi-compression-bottle/validation.csv) · [4-shot 逐張驗證](results/rq1-compression/pi-bottle-shot-4/validation.csv)

## ESP32-S3 獨立推論

在 16 MiB Flash、8 MiB PSRAM 的 ESP32-S3 上部署 INT8 ResNet18 與 PatchCore，完成瓶身 4-shot、seed 11、224 px 的 83 張實機測試。模型在板上產生 28×28 瑕疵圖、異常分數與 PASS／FAIL，電腦透過 USB 傳送 RGB 影像。板端推論 P50 為 4.834 秒，含串列傳輸往返為 6.500 秒。Image AUROC 為 99.29%，Pixel AUROC 為 98.27%。在固定門檻下，63 張瑕疵檢出 62 張，20 張正常誤報 2 張。相同切分的 Pi FP32 基準檢出 63 張、誤報 2 張。[逐張結果與精度對照](results/esp32s3-patchcore-bottle/) · [韌體及單張推論方式](firmware/patchcore_s3/)

在相同的 4-shot、seed 11 切分，改由 FP32 骨幹選出記憶庫代表位置，再使用這些位置的 INT8 骨幹特徵。新版 ESP32-S3 實機 83/83 張 PASS／FAIL 與 Pi 相同，兩者都檢出 63/63 張瑕疵、誤報 2/20 張正常品。新版 Pixel AUROC 為 98.303%，Pi 為 98.310%，ESP32 板端 P50 仍為 4.83 秒。其他切分的誤報數有差異。[新版韌體精度、逐張判定與跨 seed 對照](results/esp32s3-patchcore-guided-bottle/)

同板亦完成六層 SubspaceAD／DINOv2 Small 的 4-bit 實機試跑。保留 224 px、全部 FFN 通道及 PCA rank 64，模型與 PCA 共 5.97 MiB。五張板端驗證（含一張刻意選取的桌機誤報案例）與桌機量化模型的判定全部一致。雙核心加速後，五張配對的板端推論 P50 從 40.95 秒降至 9.53 秒，USB 往返 P50 從 42.59 秒降至 11.17 秒，五張分數與原始熱圖逐張相同。[配對實測](results/esp32s3-subspace-bottle/optimized/timings.csv) · [重啟後複測](results/esp32s3-subspace-bottle/optimized/restart.csv)

瓶身 4-shot、seed 11 的 83 張桌機對照中，FP32 與未剪枝 W4 均檢出 63/63 張瑕疵，正常誤報分別為 1/20、2/20，Pixel AUROC 分別為 98.62%、98.07%。同切分再保留 75% 或 50% FFN 通道，各自校準後分別檢出 55/63 與 43/63。[實機熱圖、範圍與壓縮數據](results/esp32s3-subspace-bottle/) · [韌體與匯出方式](firmware/subspace_s3/)

### ESP32-S3 矩陣與 Attention 加速

相同五張瓶身由 9.533 秒起算，連續整數內積與量化運算優化後降到 7.916 秒。再把 GELU 併入 FFN 下投影的輸入量化，預設 FP32 Attention 的中位數為 6.500 秒，五張分數與 1,280 個原始熱圖值均與舊版相同。

使用 INT8 計算 Q × Kᵀ、維持 FP32 加權求和並加速 Softmax，五張中位數為 4.964 秒，含 USB 傳輸為 6.609 秒。直接量化兩次 Attention 乘法可降至 4.741 秒，但額外測試的正常圖 `good/016.png` 被誤報。補償捨入誤差後判定恢復正常，五張中位數為 4.986 秒。[原始數據與對照條件](results/esp32s3-subspace-bottle/attention/)

QK 模式另跑完瓶身 4-shot、seed 11 的 [83 張實機測試](results/esp32s3-subspace-bottle/attention/qk-full/images.csv)。推論 P50 為 4.974 秒、P95 為 4.987 秒，含 USB 往返 P50 為 6.610 秒。檢出 63/63 張瑕疵，正常誤報 2/20，Image AUROC 為 100%，128×128 Pixel AUROC 為 98.09%。逐張判定與桌機 W4A8、FP32 Attention 對照一致，熱圖數值有差異。

### 跨資料集與拍攝條件驗證

以相同瓶身設定直接測試 MVTec LOCO AD 果汁瓶，桌機將 330 張全判為異常，ESP32-S3 抽驗的 4 張正常圖也全誤報。只用新場景正常圖重建 PCA 與門檻後，三組 seed 的桌機 QK 影像 AUROC 平均為 58.78%，與使用 FP32 Attention 的 59.07% 接近。原場景亮度提高 20% 時，桌機正常誤報從 2/20 增至 4/20，額外兩張在實機也誤報。[五類、亮度、模糊及板端驗證結果](results/esp32s3-subspace-validation/)

### RTX 5060 與 Pi 4B 跨產品對照

同一套六層 DINOv2 Small、224 px、FP32、rank 64 模型，在 RTX 5060 與 Pi 4B 上共比對 3,942 次，逐張判定一致。這些配對包含 820 張不同的測試圖、多組正常樣本切分、輸入變化及額外正常圖。原瓶身 20 張正常品中，原圖誤報 1 張，調亮 20% 後誤報 3 張，模糊後誤報 7 張。RTX 5060 上的 Giant 336 在這三種條件均誤報 1 張。

沿用原瓶身 PCA 與校準門檻時，三個版本都將 330 張 LOCO 果汁瓶判成異常，包括全部 94 張正常品。改用果汁瓶的 4 張正常品擬合 PCA、另 8 張正常品校準後，三組 seed 的平均影像 AUROC 為 Small 58.73%、Giant 336 70.58%。Giant 各組在 236 張異常圖中分別檢出 177、17、159 張。部署前須分產品檢查不同正常樣本切分下的誤報與漏檢。[逐組實測與限制](results/transfer-fp32/) · [果汁瓶門檻互動圖](results/transfer-fp32/threshold.html)

### Pi 4B 上的正常樣本增強與門檻校準

保留六層 DINOv2 Small、FP32、224 px 與 rank 64。每項產品用 4 張正常圖建立 PCA，另取 8 張校準。原瓶身將亮度與模糊變化加入擬合及校準後，三組 seed 的平均誤報率在調亮 20% 時從 36.7% 降至 15.0%，模糊時從 60.0% 降至 35.0%。在原圖、調亮、調暗、模糊、偏暖色和位移六種條件下，每組都檢出 63/63 張瑕疵。位移後仍有 41.7% 誤報。這些測試共用 83 張原圖，額外的校準策略是在看過第一輪結果後才評估的，需要用新拍的樣本複驗。

金屬螺帽採用增強擬合後，平均檢出率從 92.11% 降到 91.40%，誤報率反而上升。果汁瓶的增強擬合搭配 L2 正規化將影像 AUROC 從 58.73% 提高到 63.55%，但門檻下的檢出率只有 18.64%。因此保留每個產品的獨立參考檔，仍需逐產品驗收。[五類成績與驗證範圍](results/pi-robustness/) · [互動條件比較](results/pi-robustness/conditions.html) · [Pi 操作指引](experiments/pi_robustness/)

### Pi 4B 影像自動對齊與產品檢查

保持瓶身模型、PCA 與判定門檻不變，先以輪廓中點估計位移，將瓶身移回畫面中心。20 張正常品右移 5 px、下移 3 px 時，三組 seed 的平均誤報率從 41.67% 降至 8.33%，每組仍檢出全部 63 張瑕疵。混用八種位移時，誤報率從 30.00% 降到 8.33%。Pi 上對齊耗時中位數為 4.25 ms。固定平移又調亮 20% 時，誤報率從 55.00% 降至 11.67%，固定平移搭配模糊則從 65.00% 降至 31.67%。[互動比較每張正常圖的判定](results/pi-registration/compare.html)

此次使用數位平移，實際換相機及拍攝角度仍待驗證。

螺絲經方向校正、局部放大與區域特徵比對後，小瑕疵平均檢出率由 4.69% 提高至 34.38%，誤報率由 2.44% 升至 7.32%。果汁瓶只看邏輯異常時，原 PCA 檢出率為 9.39%，使用相同 4 張範例與 8 張校準圖檢查液體與標籤的搭配可達 39.20%。另用 16 張範例與 64 張校準圖的探索性測試達 88.26%，仍有液位異常漏檢。[分組數據與限制](results/pi-registration/) · [重現指引](experiments/pi_registration/)

### E7／RQ3　相同記憶庫預算下的小瑕疵保留

對螺絲與膠囊比較固定每格 2 筆和依 4 張正常圖的特徵差異分配 1～4 筆。兩組共用六層 DINOv2 Small、512 筆向量、局部搜尋與三組 seed。小瑕疵沿用原圖標註面積不超過 0.3% 的定義，共 64 張螺絲與 42 張膠囊。全畫面的小瑕疵 Image AUROC 分別提高 0.66 和 5.31 個百分點，螺絲的配對區間包含零。

觀察背景誤報後，另以正常圖定義前景範圍。兩組都只在前景評分時，均勻改為自適應配置後，螺絲小瑕疵 AUROC 由 74.89% 提高到 79.62%，膠囊由 68.25% 提高到 72.84%。原本 8 張校準時，螺絲誤報率也由 8.94% 上升到 13.01%，膠囊熱圖峰值命中率則由 31.75% 降至 29.37%。這是探索性結果，不能推論每種容量和產品都受益。

固定前景只需保留各格 3×3 鄰域的聯集。膠囊的完整前景庫從 1,024 降為 496 筆，螺絲的自適應庫從 512 降為 433～445 筆。兩產品各自從完整與自適應前景庫裁切後，Pi 上合計 1,752 次配對的分數和距離圖均相同。[固定誤報率的比較、區間與限制](results/rq3-small-defect/) · [重現與推論](experiments/rq3/)

### E7 延伸　門檻穩定度與跨 shot 比較

針對原 4-shot 前景自適應 512 筆記憶庫，將 8 張校準的最大值改為按影像調整的對數預測上限。螺絲與膠囊測試誤報率從 13.01%、23.19% 降至 5.69%、2.90%，小瑕疵召回也從 54.17%、41.27% 降至 46.35%、19.05%。另用不含任何建庫與校準影像的 159 張正常螺絲和 77 張正常膠囊檢驗校準穩定度。尚無法保證每批都達到 5% 誤報目標。

跨 shot 比較改用 2×2 空間區域分配記憶庫。在保留一半向量、前景評分且使用原始分數時，自適應相對均勻的小瑕疵 AUROC 差值在 1／2／4-shot 分別為螺絲 +0.75／+3.37／+3.47、膠囊 −2.07／+2.90／+3.07 個百分點。只有 4-shot 兩類的 95% 配對區間均高於零。1-shot 膠囊的半容量自適應庫搭配 8 張自適應門檻，只檢出 126 次小瑕疵評分中的 1 次，現階段不適合自動放行。[完整資料、限制與複檢量](results/rq3-shots/)

## 板端實驗與展示

提供 Pi 4B 與 Jetson Thor 共用 E6 部署與量測腳本、ESP32 接線和韌體。ESP32 Dev Module 的交叉編譯通過，Arduino CLI 1.3.1 與 Espressif core 2.0.17 下使用 264,385 bytes 程式空間，靜態全域資料 21,424 bytes。以 Linux 虛擬序列埠驗證了觸發、PASS／FAIL 回覆及看板可讀取的檢測結果。Pi 4B 的 CPU 量測見上節。Jetson Thor 對照、實際相機擷取與警示燈仍待實機驗證。 [板端部署與驗收](deployment/README.md) · [ESP32 燒錄與接線](firmware/README.md)

## 重跑本報告的抽樣規模

下列命令使用各自的輸出資料夾，會保留已完成的組合。建立 `portable` 的三個階段時，用 `--resume` 合併重複的設定與實驗標記。

```bash
python -m edgead.benchmark --data data/mvtec-ad --suite portable \
  --experiments E1 --shots 2 --seeds 11 --pixel-resolution 224 --threads 2 \
  --out results/local/portable --resume

python -m edgead.benchmark --data data/mvtec-ad --suite portable \
  --experiments E1 E2 --max-test-per-label 12 --pixel-resolution 128 --threads 2 \
  --out results/local/portable --resume

python -m edgead.benchmark --data data/mvtec-ad --suite portable \
  --experiments E3 E4 E5 --shots 2 --seeds 11 --max-test-per-label 12 \
  --pixel-resolution 128 --threads 2 --out results/local/portable --resume

python -m edgead.benchmark --data data/mvtec-ad --suite full --experiments E5 \
  --resolutions 112 168 --shots 2 --seeds 11 --max-test-per-label 8 \
  --pixel-resolution 128 --threads 2 --out results/local/backbones --resume

python -m edgead.report --inputs results/local/portable/runs.json \
  --experiments E3 E4 E5 --out results/local/ablation --plot
```
