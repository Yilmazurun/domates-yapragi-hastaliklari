# Domates Yaprağı Hastalıklarının CNN ile Sınıflandırılması

YZM393 Yapay Sinir Ağları dersi projesi. Bu projede sıfırdan eğitilen CNN ile transfer öğrenmeyi (ResNet-18) karşılaştırıyor, kısa yol öğrenmeyi de Grad-CAM ile inceliyoruz.
Veri olarak PlantVillage'ın domates alt kümesi kullanılıyor: 10 sınıf ve 18.159 görüntü.

## Kurulum

```bash
pip install -r requirements.txt
git clone https://github.com/spMohanty/PlantVillage-Dataset   # proje köküne
```

Windows'ta `OMP: Error #15` hatası alırsanız `KMP_DUPLICATE_LIB_OK=TRUE` ortam değişkenini tanımlayın. `train.py` bu değişkeni kendisi tanımlar.

## İş akışı

```bash
python -m src.make_split        # 1) data/splits.csv: yaprak düzeyinde %70/%15/%15 bölme
python -m src.data --size 128   # 2) data/cache/*.npy + normalizasyon istatistikleri (~2 dk)
python -m src.train --model cnn --seed 42   # 3) eğitim
tensorboard --logdir runs       # eğrileri izlemek için
```

## Veri bölme notları

- Aynı yaprağın bütün fotoğrafları aynı kümeye atanır. Bunun için `leaf_grouping/filtered_leafmaps/<sınıf>.csv` dosyaları kullanılır.
- Leaf-map 12.814 görüntüyü kapsıyor (%71). **Mozaik Virüsü** sınıfının hiç kaydı yok. Late blight, Septoria, YLCV ve healthy sınıflarında ise kapsam kısmi. Kaydı olmayan görüntülerin her biri ayrı bir grup sayılır. Bu durum raporda bir sınırlılık olarak belirtilmelidir.
- Target Spot dosya adları CSV'deki adlarla tutarsız (`com.g_tgs_fl` ↔ `com.g_fl`). Kod bu farkı düzeltiyor.
- Bir Spider mites görüntüsünün segmente karşılığı olmadığı için veri setinden çıkarıldı (18.160 → 18.159).
- Renkli ve segmente versiyonlar aynı bölmeyi kullanır (`splits.csv` içinde aynı satır).

## Deneyler (B9)

Her deney 42, 123 ve 2026 tohumlarıyla `--seed` değiştirilerek çalıştırılır.

| Deney | Komut |
|---|---|
| D1 MLP | `python -m src.train --model mlp` |
| D1 / ana baseline CNN | `python -m src.train --model cnn` |
| D2 ResNet-18 (a/b/c) | `python -m src.train --model resnet18 --freeze head \| layer4 \| all` |
| D3 artırma yok | `python -m src.train --model cnn --no-augment` |
| D4 sınıf ağırlıklı CE | `python -m src.train --model cnn --class-weights` |
| D5 segmente ile eğitim | `python -m src.train --model cnn --variant segmented` (ve resnet18) |

Her çalıştırma `runs/<ad>/` altına `best.pt` (en iyi doğrulama makro-F1'i), `history.json`, `config.json` ve TensorBoard loglarını yazar.
Eğitim betiği test kümesini hiç kullanmaz. Test değerlendirmesi ve Grad-CAM bir sonraki aşamada yapılacak.

## Yapı

```
src/config.py      sabitler, sınıflar, yollar
src/make_split.py  yaprak düzeyinde tabakalı bölme
src/data.py        önbellek, normalizasyon, Dataset/DataLoader, veri artırma
src/models.py      MLP, SimpleCNN (~99K param), ResNet-18 + dondurma stratejileri
src/metrics.py     makro-F1, dengeli doğruluk, sınıf başına metrikler
src/train.py       eğitim döngüsü (Adam, ReduceLROnPlateau, erken durdurma, TensorBoard)
```

## Kaynaklar

Hughes & Salathé (2015); Mohanty ve ark. (2016); Noyan (2022); He ve ark. (2016); Selvaraju ve ark. (2017); Geirhos ve ark. (2020).
