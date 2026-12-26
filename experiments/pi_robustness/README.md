# 在 Raspberry Pi 4B 換用產品專屬的 PCA 與門檻

這是六層 DINOv2 Small 的獨立命令列工具。輸入尺寸為 224×224，使用 FP32、rank 64。每個產品只需保留一個選定的參考檔，推論時對每張圖做一次骨幹運算。參考檔的 PCA 平均與基底合計 99,840 bytes，另有門檻與識別資訊。不同產品各自提供正常照，選用已知產品的參考檔。工具不會從照片自動辨識產品。

[五類品質量測](../../results/pi-robustness/) · [六層權重匯出與環境](../../deployment/README.md#在-pi-上選用六層-subspacead)

## 單一產品

使用安裝了模型依賴的 Python，從專案根目錄執行。設定 `EDGEAD_DINO_MODEL_DIR`，其下應有 `dinov2-with-registers-small-6block/`。每個產品的正常圖放在 `$DATA/<產品>/train/good/`，至少 12 張。用 seed 抽出互不重複的 4 張擬合、8 張校準。不需瑕疵圖或測試集即可建立參考檔。

```bash
export OPENBLAS_NUM_THREADS=2
DATA=data/mvtec-ad
REF=results/local/product-refs/bottle-11-augment.npz
python -m experiments.pi_robustness.fit_product \
  --data "$DATA" --category bottle --recipe augment --seed 11 --out "$REF"
python -m experiments.pi_robustness.predict \
  --reference "$REF" --category bottle \
  --image "$DATA/bottle/test/good/000.png" "$DATA/bottle/test/broken_small/000.png"
```

`predict` 對每張圖輸出 JSON。當 `score > threshold` 時 `anomaly` 為真。輸入的類別與權重 SHA-256 必須和檔案相符，但腳本無法發現操作員把照片與參考檔一起標成錯誤類別。實際部署可由工單或料號選取參考檔。每次重新擬合請另存新檔，以保留可供比較的舊版本。

| `--recipe` | 擬合用的每張正常圖 | 每個 patch 特徵 |
|---|---|---|
| `baseline` | 原圖 | 原值 |
| `augment` | 原圖、調暗、調亮、模糊 | 原值 |
| `unit` | 原圖 | L2 正規化 |
| `augment_unit` | 原圖、調暗、調亮、模糊 | L2 正規化 |

增強只作用在縮放至 224×224 的 RGB 陣列。調暗乘 0.85、調亮乘 1.15，模糊使用 σ = 0.9 的高斯濾波，各自從原圖產生，四捨五入並限幅至 0～255。擬合使用 4 張來源正常圖，增強後共 16 個版本。正規化組在擬合、校準及推論時都將每個 384 維向量除以其 L2 長度，分母下限為 1e-12。

預設只用 8 張校準原圖。若加上 `--stress-calibration`，每張校準圖也產生相同的三種變化，取該圖四個版本的最大分數。兩種方式最後均對 8 個分數使用 95% 分位數的 `higher` 規則，即 8 個分數的最大值。這個選項只改門檻，不改 PCA、熱圖或影像排序。它可能增加漏檢，請先在目標產品上獨立驗證。

## 重現五類實驗

先用[配對測試的打包腳本](../transfer_fp32/pack.py)建立輸入檔，將 `inputs` 目錄放到 Pi 的 `$WORK` 下。以下指令的 `AD` 與 `LOCO` 分別指向 MVTec AD 和 MVTec LOCO AD 類別的上層目錄。五類使用固定的訓練切分、測試圖及 seed 11、22、33。

```bash
export OPENBLAS_NUM_THREADS=2
WORK=results/local/pi-robustness-run
# 資料主機
python -m experiments.transfer_fp32.pack --ad "$AD" --loco "$LOCO" --out "$WORK/inputs"
# Pi
python -m experiments.pi_robustness.features --inputs "$WORK/inputs" --out "$WORK/features"
python -m experiments.pi_robustness.score --cache "$WORK/features" --out "$WORK/scores"
for seed in 11 22 33; do
  python -m experiments.pi_robustness.fit_product --data "$AD" --category bottle \
    --recipe augment --seed "$seed" --stress-calibration --out "$WORK/calibrated/bottle-$seed.npz"
done
# 把 scores 與 calibrated 複製回資料主機的工作目錄後，在資料主機執行
python -m experiments.pi_robustness.summarize --ad "$AD" --loco "$LOCO" \
  --scores "$WORK/scores" --out "$WORK/report"
python -m experiments.pi_robustness.check --report "$WORK/report" \
  --references "$WORK/scores/references" --calibrated "$WORK/calibrated"
```

大量實驗暫存 Pi 特徵供四種方法共用。每類別的 `features` 目錄檔案都需使用新路徑或跳過已完成類別，單張推論只需要骨幹和參考檔。彙整時在資料主機重算分數以核對 Pi 結果，再用真實遮罩計算 128×128 Pixel AUROC。位移測試將遮罩同樣往右移 5 像素、往下移 3 像素，邊界鏡射填補。LOCO 多個遮罩取聯集。只有正常圖的驗證集不計算 AUROC。
