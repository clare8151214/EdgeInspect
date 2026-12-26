# Raspberry Pi 4B 影像對齊與產品檢查

[實機測量與限制](../../results/pi-registration/) · [六層模型環境](../../deployment/README.md#在-pi-上選用六層-subspacead) · [上一輪 Pi 參考檔](../pi_robustness/)

這套命令列工具獨立於看板。請依料號選擇檢查方式。白底俯視瓶身、白底螺絲和黑底正視果汁瓶各自使用不同的輪廓、正常樣本和門檻。

## 使用已部署的 Pi 參考檔

在本次量測的 Pi 上執行。參考檔放在 `registration/`，支援 seed 11、22、33。下列範例使用 Pi 已有的 MVTec AD 圖片。

```bash
cd ~/EdgeInspect/results/local/pi-robustness
export EDGEAD_DINO_MODEL_DIR="$PWD/models"
export OPENBLAS_NUM_THREADS=2
PY="$HOME/EdgeInspect/.venv/bin/python"
AD="$HOME/EdgeInspect/data/mvtec-ad"
"$PY" -m experiments.pi_registration.predict --profiles registration \
  --mode bottle --seed 11 --image "$AD/bottle/test/good/000.png"
"$PY" -m experiments.pi_registration.predict --profiles registration \
  --mode screw-local --seed 11 --image "$AD/screw/test/scratch_head/000.png"
```

果汁瓶請將 `LOCO` 設為含有 `juice_bottle/` 的資料目錄。這個版本需要 16 張正常範例與 64 張獨立校準圖建立參考檔。已建立參考檔後只需要待測圖。

```bash
OPENBLAS_NUM_THREADS=1 "$PY" -m experiments.pi_registration.predict --profiles registration \
  --mode juice --seed 11 --juice-shots 16 --juice-calibration 64 \
  --image "$LOCO/juice_bottle/test/logical_anomalies/000.png"
```

| `--mode` | 處理方式與輸入限制 |
|---|---|
| `bottle` | 224×224 RGB 估計瓶身中心，用整數平移校正後交給六層 DINOv2 Small 與原有 PCA。僅適用白底、近圓形且尺度固定的瓶身。 |
| `screw-pca` | 從原始解析度對齊並取出兩塊螺絲局部，再拼回 224×224。用此版面擬合的 PCA 評分。 |
| `screw-local` | 使用相同拼圖，比對正常樣本中位置相近的特徵。請保留原始解析度。 |
| `juice` | 比對液體顏色、頸部液位、圖案和文字的搭配，跳過 DINOv2 推論。 |
| `juice-combined` | 取搭配分數與 4-shot PCA 分數各自除以門檻後的最大值。兩種果汁瓶模式的預設值都是 4 張範例與 8 張校準圖。 |

每行輸出一個 JSON。可在 `--image` 後放多個檔名，讓模型只載入一次。`score > threshold` 時 `anomaly` 為真。白底瓶身的 `dx`、`dy` 是相對中心的位置，向右、向下為正，實際校正位移與此相反。瓶身輪廓檢查失敗、任一軸超過 8 px 或螺絲姿態無法估計時，回傳 `review=true`、`anomaly=null`，需重拍或複檢。果汁瓶依賴固定取景，請先檢查畫面是否適用。分數不可跨模式直接比較。

## 重現三組實驗

從專案根目錄執行。沿用[五類 Pi 測試](../pi_robustness/#重現五類實驗)的輸入檔、快取、校準檔和逐圖結果。以下假設 `BASE` 是上輪的工作目錄，在主機與 Pi 都設好 `AD`、`LOCO`、`EDGEAD_DINO_MODEL_DIR` 並啟用對應的 Python 環境。若分開執行，請依各步驟把中間檔複製到對應機器的同名目錄。本輪使用主機 Pillow 11.3.0 打包 RGB，Pi Pillow 13.0.0 讀取原圖。欲逐分重現，請保留相同版本及輸入檔。

```bash
export OPENBLAS_NUM_THREADS=2
BASE=results/local/pi-robustness-run
WORK=results/local/pi-registration-run
OUT="$WORK/report"
mkdir -p "$WORK/inputs" "$OUT/juice"

# 資料主機準備輸入，複製 WORK/inputs 到 Pi
cp "$BASE"/inputs/{bottle,screw,juice_bottle}.npz "$WORK/inputs/"
cp "$BASE"/features/screw.{json,npy} "$WORK/inputs/"
python -m experiments.pi_registration.pack_juice --input "$WORK/inputs/juice_bottle.npz" \
  --loco "$LOCO" --out "$WORK/inputs/juice.npz"

# Pi 執行。第二次額外測試亮度和模糊，結果會寫入 bottle/stress
for option in '' --stress; do
  python -m experiments.pi_registration.bottle --input "$WORK/inputs/bottle.npz" \
    --refs "$BASE/calibrated" --out "$WORK/bottle" $option
done
python -m experiments.pi_registration.inspect_screw --inputs "$WORK/inputs" \
  --data "$AD" --out "$WORK/screw"
OPENBLAS_NUM_THREADS=1 python -m experiments.pi_registration.inspect_juice \
  --input "$WORK/inputs/juice.npz" --prior "$BASE/report/juice_bottle" --out "$WORK/juice"

# 將 Pi 的 bottle、screw、juice 複製回資料主機。用真實標註評估並準備額外校準資料
python -m experiments.pi_registration.evaluate bottle --stress --data "$AD" \
  --prior "$BASE/report" --work "$WORK" --out "$OUT"
python -m experiments.pi_registration.evaluate screw --data "$AD" \
  --prior "$BASE/report" --work "$WORK" --out "$OUT"
python -m experiments.pi_registration.calibrate_juice --results "$WORK/juice" \
  --input "$WORK/inputs/cal64.npz" --loco "$LOCO"

# 將 cal64.npz 複製到 Pi 的 WORK/inputs，於 Pi 上校準及整理參考檔
export OPENBLAS_NUM_THREADS=1
python -m experiments.pi_registration.calibrate_juice --results "$WORK/juice" \
  --input "$WORK/inputs/cal64.npz"
python -m experiments.pi_registration.bundle --work "$WORK" --calibrated "$BASE/calibrated" \
  --references "$BASE/scores/references" --out "$WORK/registration"
# Pi 擁有 LOCO 原圖時，可核對原圖與主機縮圖的前處理差異
python -m experiments.pi_registration.audit_resize --input "$WORK/inputs/juice_bottle.npz" \
  --profiles "$WORK/registration" --loco "$LOCO" --results "$WORK/juice"

# 將 juice 的 CSV 和 splits.json 取回資料主機，依邏輯異常類別統計
cp "$WORK"/juice/*.csv "$WORK/juice/splits.json" "$OUT/juice/"
python -m experiments.pi_registration.logic_types --root "$LOCO/juice_bottle" --report "$OUT/juice"
```

評估會驗證舊模型與輸入雜湊、原始分數、門檻及測試圖配對，並把熱圖反投影回拍攝座標。實驗結果不含原始資料集或權重。若需要移機，請同時帶上相符的六層權重、實驗程式與 `registration/`，並使用與校準時相同的縮圖方式。
