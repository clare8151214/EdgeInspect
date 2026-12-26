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

## 延伸實驗 · 門檻校準與 1／2／4-shot

[完整比較、逐張結果與限制](../../results/rq3-shots/)

**容量分配和門檻校準可以分開選。** 容量分配會改變熱圖。門檻校準保留熱圖，只改判定。依各張影像的殘差調整門檻時，影像之間的異常排序也可能改變。

### 容量怎麼對齊

原版 `cell` 逐格分配至少 1 筆。1-shot 沒有多餘向量可分配，2-shot 若保留一半也只夠每格 1 筆。因此另做 `tile`，將 16×16 特徵圖劃為 64 個不重疊的 2×2 區域。區域不跨螺絲拼圖的接縫。每區至少留 1 筆，故每一格在 3×3 搜尋範圍內一定有可比對的向量。保留向量仍使用原座標。

- 每區有 `4 × shot` 筆候選。依前述代表點和最遠點規則選取。均勻組在 50% 或 75% 預算各區保留 `2 × shot` 或 `3 × shot` 筆。自適應組從每區 1 筆開始，按最大未覆蓋距離分配剩餘額度。1-shot 只能利用同一張圖內的空間差異。
- 兩種策略的正規化、搜尋、前景表、後處理都相同。每個 shot 使用同一 seed 的前 1、2 或 4 張建庫圖計算特徵和前景表。區分全畫面與前景評分。另跑原 4-shot 的兩個逐格 512 筆配置和完整庫，逐張對照上一輪分數與判定。
- 建庫圖沒有兼作校準圖。校準另用 8 或 64 張正常圖。將所有 seed 用於建庫和校準的影像排除後，餘下的正常圖只用來驗證誤報。測試集保持原樣。每組的正常圖名可見前次 [screw](../../results/rq3-small-defect/foreground/screw/metadata.json) 和 [capsule](../../results/rq3-small-defect/foreground/capsule/metadata.json) 的 `splits`。

### 門檻怎麼算

令原熱圖分數為 `y`。在有效格取未平滑餘弦殘差的第 90 百分位數，再取平方根得到 `s`，分位數下限為 1e−12。自適應門檻使用 `z = y / s` 校準。推論時只有 `y > 校準上限 × s` 判異常。CLI 顯示的是換回原分數單位後的當張門檻。廣泛的真異常若也提高 `s`，可能被抵銷。固定門檻組直接用 `y`。

| `--rule` | 額外正常圖 | 校準分數 | 單側上限 |
|---|---:|---|---|
| legacy8 | 8 | y | 最大值 |
| log8 | 8 | y | 對數預測上限 |
| adaptive8 | 8 | z | 對數預測上限 |
| legacy64 | 64 | y | 由小至大第 61 筆 |
| conformal64 | 64 | y | 第 62 筆 |
| adaptive64 | 64 | z | 第 62 筆 |

- 對數預測上限使用 `exp(mean(log z) + t(0.95,7) × sqrt(1+1/8) × std(log z, ddof=1))`，固定組將 z 換成 y。它依賴對數分數近似獨立同分布常態的假設。在連續且可交換的資料中，以 8 張最大值為門檻，新一張超過門檻的機率為 1/9。
- 有限樣本修正的次序是 `ceil((n+1) × 0.95)`。8 張需要第 9 筆，無法據此給出有限門檻。64 張需要第 62 筆。可交換且事先固定評分函數時，後者的邊際誤報上限為 3/65。這不保證單次建庫的實測誤報，換相機、光照或料號要重驗。本研究曾用校準池比較尺度，不能把理論上限當成獨立的實證保證。
- `develop` 僅對原 4-shot 前景自適應 512 筆的校準池做尺度探索。將 64 張隨機分成 8 張擬合和 56 張驗證，重複 1,000 次。比較不縮放、80／90／95 分位數搭配 0.5 或 1 次方。以兩產品三組 seed 平均的誤報率對 5% 的絕對偏差選擇尺度。獨立正常驗證集和測試標註均未參與此步驟。

### 只用自己的正常圖建庫

在上述 Pi 環境操作。下例重現螺絲 seed 11，使用 1 張建庫與另外 8 張校準。可按順序傳入自己的正常照片，建庫和校準的檔案內容不可重複。固定料號與取景，先另外保留正常圖和已知瑕疵圖驗證。若產品未對齊或背景不符合條件，避免直接套用前景版。

```bash
G="$AD/screw/train/good"
python -m experiments.rq3.fit --category screw --foreground \
  --fit "$G/224.png" --normals "$G"/{112,230,032,159,082,281,280,030}.png \
  --out "$W/one-shot-8.npz"
python -m experiments.rq3.predict --category screw --rule adaptive8 \
  --reference "$W/one-shot-8.npz" \
  --image "$AD"/screw/test/{good,scratch_head}/000.png
```

`--fit` 接受 1、2 或 4 張，`--normals` 接受 8 或 64 張。預設 `--layout tile --policy adaptive --percent 50`。也支援 `uniform` 和 75%，完整庫用 `--policy full --percent 100`。重建原 4-shot 半容量配置用 `--layout cell`。舊參考檔仍搭配 `--calibration`。新參考檔必須指定 `--rule`，只有 8 張校準的檔案不能套用 64 張規則。

單張推論指定 `--rule adaptive8` 或 `--rule adaptive64` 時，可加 `--review-disagreement`。它同時查詢相同校準張數的舊門檻，若兩者判斷不同就回傳 `review=true`、`anomaly=null` 以及兩個門檻，等待人工複檢。兩者同判正常仍有漏檢風險。以下為 Pi 上重播的膠囊案例。

```bash
python -m experiments.rq3.predict --category capsule --rule adaptive8 --review-disagreement \
  --reference "$W/runs/capsule/foreground/11-1shot-tile-adaptive-50.npz" \
  --image "$AD"/capsule/test/crack/{000,001,007}.png
```

### 重跑跨 shot 比較

用前述 `cache`、`foreground` 及同一模型環境。新的 Pi 測試可直接從 `cache` 跑，`develop` 另需要原版 `foreground` 以重現尺度探索。

```bash
# Pi 4B，只評估品質，多行程結果不作延遲比較
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.rq3.holdout --data "$AD" --cache "$W/cache" --out "$W/holdout"
python -m experiments.rq3.shots --data "$AD" --cache "$W/cache" \
  --holdout "$W/holdout" --out "$W/runs" --workers 3

# 資料主機，從 Pi 複製 cache、holdout、runs，配置相應的 W 與 AD
OUT="$W/shot-report"
python -m experiments.rq3.develop --cache "$W/cache" --foreground "$W/foreground" \
  --out "$OUT/development.csv"
python -m experiments.rq3.evaluate_shots --data "$AD" --cache "$W/cache" \
  --holdout "$W/holdout" --runs "$W/runs" --out "$OUT"
python -m experiments.rq3.plot_shots "$OUT"
```

新參考檔位於 `$W/runs/<產品>/<all 或 foreground>/<seed>-<shot>shot-<tile 或 cell>-<策略>-<百分比>.npz`。本次 Pi 已部署的參考檔可從 `~/EdgeInspect/results/local/pi-robustness` 以 `rq3-shots/screw/foreground/11-2shot-tile-adaptive-50.npz` 等路徑載入。
