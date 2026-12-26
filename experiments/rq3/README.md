# E7 螺絲與膠囊的小瑕疵保留

## 比較協定

主要問題是固定 512 個 FP32 正常向量時，按正常影像的局部差異分配容量，能否提高小瑕疵影像 AUROC，同時保住定位和誤報表現。第二個預算用 768 個向量，未壓縮用 1,024 個。每個向量 384 維，所有配置另存 256 個 uint8 位置計數。相同容量下，固定和自適應兩組有相同儲存格式、向量數、每格選點順序、局部搜尋範圍與後處理。

- 沿用六層 DINOv2 Small、224 px、FP32 與 seed 11、22、33。螺絲保留前次對齊放大的兩塊拼圖，膠囊使用完整影像。只有這兩類有符合上輪小瑕疵定義的影像。此實驗研究局部記憶庫，未改動原 PCA 或官方 PatchCore。
- 每組只用 4 張訓練正常圖建庫。以 8 張獨立正常圖校準，另測 64 張校準的門檻敏感度。後者保留原有 8 張，外加 56 張訓練正常圖。兩者取 95% 分位數的 higher 規則，超過門檻才判異常。測試標註只在彙整時讀取。
- 每格先選與另外三筆正常特徵的餘弦距離總和最小者，之後每次選離已保留集合最遠的正常樣本。固定組每格保留 2 或 3 筆。自適應組每格至少保留 1 筆，其餘依未覆蓋的最大距離由大到小分配，每格至多 4 筆。測試時仍在同一區塊的 3×3 鄰域中尋找最近正常特徵。
- 主要指標為原尺寸瑕疵遮罩佔比 ≤ 0.3% 的異常圖與全部正常圖之間的 Image AUROC。另記錄固定門檻檢出率、誤報率、小瑕疵 Pixel AUROC、熱圖最高點落入遮罩的比例及全測試集表現。回投至 128×128 格點評估，兩塊拼圖重疊處取最大值。量測低誤報區間的檢出率時，測試 ROC 只供離線比較，不能用其門檻部署。
- 每組 seed 分開計算再等權平均。自適應相對固定組的 AUROC 差異，以相同影像跨 seed 一起重抽、正常與小瑕疵分層的配對 bootstrap 估計區間。這只能估計固定三組參考樣本下的測試影像不確定性。

## 前景評分的額外探索

第一輪發現部分螺絲正常圖的高分位置在背景，因此又加做一輪前景評分。使用 4 張建庫圖的灰階值，各自低於該張中位數 65% 的像素視為深色。16×16 格中，只要該格的 14×14 像素在任一參考圖有深色像素，就保留其評分。推論時將其他格子的異常距離歸零，再做相同的熱圖後處理。這張固定的布林表增加 256 bytes，所有策略共用。測試圖不參與決定保留位置。評估程式會確認兩輪的每一張 16×16 分數圖都只相差這個步驟。

適用於已對齊、取景穩定的白底深色產品。背景本身有瑕疵、亮色產品、物體位置飄移或產品範圍估錯時，這個做法可能遮住真異常。不要直接拿這個輪廓規則處理新場景。這一輪已看過第一次結果，仍需獨立驗證。

## 重跑

使用[六層模型環境](../../deployment/README.md#在-pi-上選用六層-subspacead)，在專案根目錄啟用安裝模型依賴的 Python 環境。設定 `EDGEAD_DINO_MODEL_DIR` 指向六層權重的上層資料夾，`AD` 指向 MVTec AD 所在目錄。將 `W` 設為新的實驗目錄，避免混用快取。以下各步驟不需要先執行前次實驗，核對時使用專案內已保存的前次報告。

```bash
# Pi 4B
export OPENBLAS_NUM_THREADS=2
AD="$HOME/EdgeInspect/data/mvtec-ad"
W=results/local/rq3
python -m experiments.rq3.cache --data "$AD" --out "$W/cache"
export OPENBLAS_NUM_THREADS=1
python -m experiments.rq3.score --cache "$W/cache" --out "$W/scores"
python -m experiments.rq3.score --cache "$W/cache" --out "$W/foreground" --foreground-data "$AD"

# 將 W 的 cache、scores、foreground 複製到資料主機，設定相應的 W 與 AD
OUT="$W/report"
python -m experiments.rq3.evaluate --cache "$W/cache" --data "$AD" \
  --scores "$W/scores" --out "$OUT/all"
python -m experiments.rq3.evaluate --cache "$W/cache" --data "$AD" \
  --scores "$W/foreground" --unmasked "$W/scores" --out "$OUT/foreground"
python -m experiments.rq3.summarize "$OUT"
```

`cache` 保留模型與來源檔 SHA-256、切分及螺絲反投影矩陣。每張圖只跑一次六層特徵擷取。評分時各配置輪替順序，`score_ms` 包含局部搜尋、選用的遮罩與熱圖後處理，排除讀檔、特徵擷取和反投影。`bank_bytes` 計算 FP32 向量、位置計數與選用的布林表，排除檔頭、字串、兩個門檻、骨幹及執行時暫存區。`allocation.csv` 的 counts 和 active 依列排列，每 16 個數字一列。

## 單張檢測

參考檔名為 `<seed>-<策略>-<每格平均筆數>.npz`。選用 `full-4`、`uniform-2`、`adaptive-2`、`uniform-3` 或 `adaptive-3`。把 `--calibration` 設為 8 或 64，預設為 8。資料集外的拍攝條件要另行校準。

```bash
python -m experiments.rq3.predict --category screw --calibration 8 \
  --reference "$W/foreground/screw/11-adaptive-2.npz" \
  --image "$AD/screw/test/good/000.png" "$AD/screw/test/scratch_head/000.png"
```

在本次實測的 Pi 上可從 `~/EdgeInspect/results/local/pi-robustness` 執行，將 `W=rq3`、`EDGEAD_DINO_MODEL_DIR="$PWD/models"`，使用 `~/EdgeInspect/.venv/bin/python`。當 `review=true` 時，螺絲姿態無法可靠估計，需人工複檢。此命令列工具不影響看板或原本的推論預設。

[實測數據和限制](../../results/rq3-small-defect/)

## 在固定前景下移除不可能被用到的向量

對每一個啟用的格子，保留它的 3×3 搜尋範圍內所有向量。取這些範圍的聯集，兩塊螺絲拼圖各自計算，刪掉聯集之外的向量。對任意輸入，每個啟用格的最大餘弦相似度仍在相同的候選集合上取得，其他格的距離一律歸零。因此這一步保留使用同一前景表的輸出。假如取景改變，必須重新驗證前景表能否涵蓋產品。

在 Pi 跑完前景評分後執行以下指令。腳本會把完整庫和 512 筆自適應庫分別縮小，逐張檢查分數和 16×16 距離圖完全相同。在 `predict` 的參考檔路徑以 `compact` 取代 `foreground` 即可試用。檔名沿用裁切前的策略，實際數量見輸出的 `vectors`。

```bash
python -m experiments.rq3.compact --cache "$W/cache" --foreground "$W/foreground" --out "$W/compact"
```

[前後數量與逐組核對結果](../../results/rq3-small-defect/compact.csv)可由 `$W/compact/verified.csv` 重建。另可在專案根目錄執行 `python -m unittest discover -s tests -p test_rq3.py` 測試配置預算、搜尋正確性、拼圖邊界、校準與重抽樣。
