"""Görüntüleri 128x128'e küçültüp .npy önbelleğine yazar ve normalizasyon
istatistiklerini SADECE eğitim kümesinden hesaplar.
Girdi : data/splits.csv
Çıktı : data/cache/color_128.npy, data/cache/segmented_128.npy, data/cache/stats.json
Çalıştırma (proje kökünden):  python src/preprocess.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
RAW = KOK / "PlantVillage-Dataset" / "raw"
SPLITS = KOK / "data" / "splits.csv"
CACHE = KOK / "data" / "cache"
BOYUT = 128


# =============================================================================
# splits_oku  ->  BÖLME DOSYASINI OKUMA (veriye dokunmaz)
#   split.py'nin ürettiği CSV'yi satır listesi olarak döndürür.
#   SATIR SIRASI ÖNEMLİ: .npy dizisindeki i. görüntü = CSV'deki i. satır.
#   Etiket ve küme bilgisini sonra CSV'den, pikselleri .npy'den okuyacağız;
#   ikisini birbirine bağlayan tek şey bu sıra.
#   Çıktı : [{'color_path': ..., 'seg_path': ..., 'label': '0', 'split': 'train', ...}, ...]
# =============================================================================
def splits_oku():
    with open(SPLITS, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# =============================================================================
# goruntuleri_yukle  ->  GÖRÜNTÜLER AÇILIP KÜÇÜLTÜLÜYOR
#   Verilen yollardaki her görüntüyü açar, RGB'ye çevirir, 128x128'e küçültür
#   ve tek bir dizide toplar.
#   Girdi : ['color/Tomato___.../a.JPG', ...]          (N tane yol)
#   Çıktı : uint8 dizi, şekli (N, 128, 128, 3)          -> ~890 MB
# =============================================================================
def goruntuleri_yukle(yollar):
    # Diziyi baştan tam boyutta ayırıyoruz; listeye ekleyip sonra birleştirmek
    # belleği iki kat kullanırdı.
    dizi = np.empty((len(yollar), BOYUT, BOYUT, 3), dtype=np.uint8)
    for i, yol in enumerate(yollar):
        with Image.open(RAW / yol) as img:
            # convert("RGB"): gri ya da 4 kanallı (RGBA) bir dosya gelse bile 3 kanal olsun
            img = img.convert("RGB").resize((BOYUT, BOYUT), Image.Resampling.BILINEAR)
            dizi[i] = np.asarray(img)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(yollar)}")
    return dizi


# =============================================================================
# istatistik_hesapla  ->  NORMALİZASYON DEĞERLERİ (sadece TRAIN görüntüleri)
#   Eğitim görüntülerinin R, G, B kanalları için ayrı ayrı ortalama ve
#   standart sapma hesaplar (0-1 ölçeğinde). Sonra Normalize(mean, std) bunları
#   kullanacak.
#   Bellek dostu olsun diye 1000'erli parçalarla toplar:
#   std = sqrt( E[x^2] - (E[x])^2 )
#   Çıktı : mean=[r, g, b], std=[r, g, b]
# =============================================================================
def istatistik_hesapla(dizi, train_idx, parca=1000):
    toplam = np.zeros(3)
    kare_toplam = np.zeros(3)
    n = 0
    for bas in range(0, len(train_idx), parca):
        x = dizi[train_idx[bas:bas + parca]].astype(np.float64) / 255.0
        toplam += x.sum(axis=(0, 1, 2))          # kanal hariç her ekseni topla
        kare_toplam += (x ** 2).sum(axis=(0, 1, 2))
        n += x.shape[0] * x.shape[1] * x.shape[2]  # kanal başına piksel sayısı
    ort = toplam / n
    std = np.sqrt(kare_toplam / n - ort ** 2)
    return ort, std


# =============================================================================
# main  ->  AKIŞ
#   1) splits.csv'yi oku, train satırlarının sıra numaralarını bul.
#   2) Renkli ve segmente için ayrı ayrı: görüntüleri yükle -> .npy kaydet
#      -> train'den mean/std hesapla.
#   3) İstatistikleri stats.json'a yaz.
# =============================================================================
def main():
    satirlar = splits_oku()
    train_idx = np.array([i for i, s in enumerate(satirlar) if s["split"] == "train"])
    print(f"{len(satirlar)} görüntü, bunların {len(train_idx)} tanesi train")

    CACHE.mkdir(parents=True, exist_ok=True)
    istatistikler = {}
    for surum, sutun in (("color", "color_path"), ("segmented", "seg_path")):
        print(f"\n[{surum}] yükleniyor...")
        dizi = goruntuleri_yukle([s[sutun] for s in satirlar])
        np.save(CACHE / f"{surum}_{BOYUT}.npy", dizi)

        ort, std = istatistik_hesapla(dizi, train_idx)
        istatistikler[surum] = {"mean": ort.round(4).tolist(), "std": std.round(4).tolist()}
        print(f"[{surum}] şekil={dizi.shape}  mean={istatistikler[surum]['mean']}  "
              f"std={istatistikler[surum]['std']}")

    (CACHE / "stats.json").write_text(json.dumps(istatistikler, indent=2))
    print(f"\nİstatistikler -> {CACHE / 'stats.json'}")


if __name__ == "__main__":
    main()