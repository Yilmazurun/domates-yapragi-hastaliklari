# Domates Yaprağı Hastalıklarının CNN ile Sınıflandırılması

YZM393 Yapay Sinir Ağları dersi projesi. Bu projede sıfırdan eğitilen bir CNN ile transfer öğrenmeyi (ResNet-18) karşılaştırıyor, kısa yol öğrenmeyi de Grad-CAM ile analiz ediyoruz.
Veri olarak PlantVillage'ın domates alt kümesi kullanılıyor: 10 sınıf ve 18.159 görüntü.

- Rapor taslağı: [RAPOR_TASLAGI.md](RAPOR_TASLAGI.md)
- Bütün tablolar: [results/rapor/tablolar.md](results/rapor/tablolar.md)

## Öne çıkan sonuçlar (test, makro-F1, 3 tohum)

| Model | Renkli test | Arka plansız (segmente) test |
|---|---|---|
| MLP | 0.803 ± 0.006 | 0.019 |
| Sıfırdan CNN | 0.976 ± 0.003 | 0.068 |
| ResNet-18, tüm ağ ince ayarlı | **0.989 ± 0.002** | 0.309 |
| ResNet-18, segmente görüntülerle eğitilmiş | 0.750 ± 0.078 | 0.981 |

Renkli görüntülerle eğitilen modellerin skoru, arka plan kaldırılınca çöküyor. Grad-CAM'e göre ısının yaklaşık yarısı arka plana düşüyor; Mozaik sınıfında ise ısı yaprağa şans düzeyinden fazla düşmüyor. Bu bulgular modellerin bir kısa yola (arka plana) dayandığına işaret ediyor.

## Kurulum

```bash
pip install -r requirements.txt
git clone https://github.com/spMohanty/PlantVillage-Dataset   # proje köküne
```

Windows'ta `OMP: Error #15` hatası alınırsa `KMP_DUPLICATE_LIB_OK=TRUE` ortam değişkeni tanımlanmalıdır. Betikler bu değişkeni kendileri tanımlıyor.

## İş akışı (proje kökünden)

```bash
python src/split.py                  # 1) data/splits.csv: yaprak düzeyinde tabakalı %70/%15/%15 bölme
python src/preprocess.py             # 2) data/cache/*.npy (128x128) + yalnızca eğitim kümesinden mean/std
python src/run_experiments.py        # 3) bütün deneyler (27 eğitim, GTX 1650'de ~9 saat)
python src/evaluate.py               # 4) test kümesinde TEK SEFERLİK değerlendirme
python src/gradcam.py                # 5) Grad-CAM + yaprak maskesi örtüşme oranı
python src/rapor.py                  # 6) rapor figürleri, tablolar, sızıntı kontrolü
```

Tek bir eğitim: `python src/train.py --model cnn|mlp|resnet18 --dondurma fc|layer4|yok --surum color|segmented --tohum 42 [--artirmasiz] [--sinif-agirlikli]`

## Deneyler

| Deney | İçerik | Grup (`run_experiments.py`) |
|---|---|---|
| D1 | MLP / sıfırdan CNN / ResNet-18 | `cnn`, `mlp`, `resnet` |
| D2 | ResNet-18 dondurma: sadece fc / layer4+fc / tüm ağ | `resnet` |
| D3 | CNN, veri artırma yok | `d3` |
| D4 | CNN, sınıf ağırlıklı çapraz entropi | `d4` |
| D5 | Segmente eğitim (CNN, ResNet tüm ağ); her model iki test sürümünde ölçülür | `d5` |

Her deney 42, 123 ve 2026 tohumlarıyla çalıştırılıyor.

## Dosyalar

```
src/split.py           yaprak düzeyinde tabakalı bölme (leaf_grouping) -> data/splits.csv
src/preprocess.py      128x128 .npy önbellek, eğitim kümesi mean/std
src/dataset.py         Dataset, transform'lar (artırma sadece eğitimde), DataLoader
src/models.py          MLP, SimpleCNN (~99K parametre), ResNet-18 + dondurma
src/metrics.py         makro-F1, dengeli doğruluk, sınıf başına P/R/F1, karmaşıklık matrisi
src/train.py           tek eğitim (Adam, ReduceLROnPlateau, val makro-F1 ile model seçimi, TensorBoard)
src/run_experiments.py deney gruplarını sırayla çalıştırır, bitenleri atlar
src/evaluate.py        test değerlendirmesi -> results/test_*.csv, karışıklık matrisleri
src/gradcam.py         Grad-CAM -> results/gradcam/
src/rapor.py           rapor figürleri ve tabloları -> results/rapor/
```

`runs/` klasörü (model ağırlıkları, TensorBoard kayıtları) git'e eklenmedi. Raporda kullanılan her çıktı `results/` altında.

## Veri bölme notları

- Aynı yaprağın bütün fotoğrafları aynı kümeye atanıyor (`leaf_grouping/filtered_leafmaps`). Renkli ve segmente sürümler aynı bölmeyi kullanıyor.
- Görüntülerin %29'unun yaprak kaydı yok; Mozaik sınıfının ise hiç kaydı yok. Kaydı olmayan her görüntü ayrı bir grup sayılıyor. Bunun etkisi `results/rapor/tablolar.md` içindeki T6'da kontrol ediliyor.
- Target Spot dosya adlarındaki `TgS_` öneki düzeltiliyor. Segmente karşılığı olmayan bir Spider mites görüntüsü veri setinden çıkarıldı (18.160 → 18.159).

## Kaynaklar

Hughes & Salathé (2015); Mohanty ve ark. (2016); Noyan (2022); He ve ark. (2016); Selvaraju ve ark. (2017); Geirhos ve ark. (2020).
