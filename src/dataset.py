"""Önbellekteki görüntüleri PyTorch'a sunan Dataset sınıfı, transform'lar ve DataLoader.
Girdi : data/splits.csv, data/cache/<surum>_128.npy, data/cache/stats.json
Hızlı kontrol (proje kökünden):  python src/dataset.py
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

KOK = Path(__file__).resolve().parents[1]
SPLITS = KOK / "data" / "splits.csv"
CACHE = KOK / "data" / "cache"
BOYUT = 128

# ResNet-18 ImageNet üzerinde bu değerlerle eğitildi; önceden eğitilmiş
# ağırlıklar girdinin bu dağılımda olmasını bekler.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# =============================================================================
# normalizasyon_degerleri  ->  HANGİ mean/std KULLANILACAK? (veriye dokunmaz)
#   Sıfırdan modeller (MLP, CNN): kendi TRAIN kümemizden hesaplanan değerler.
#   ResNet-18 (transfer):         ImageNet değerleri.
#   Çıktı : (mean, std)  -> her biri 3 sayı (R, G, B)
# =============================================================================
def normalizasyon_degerleri(surum, imagenet=False):
    if imagenet:
        return IMAGENET_MEAN, IMAGENET_STD
    istat = json.loads((CACHE / "stats.json").read_text())
    return istat[surum]["mean"], istat[surum]["std"]


# =============================================================================
# transform_olustur  ->  GÖRÜNTÜ -> TENSÖR DÖNÜŞÜM ZİNCİRİ
#   artir=True  (sadece TRAIN): rastgele kırp+büyüt, yatay/dikey çevir,
#                               parlaklık/kontrast oynat, sonra tensör+normalize
#   artir=False (VAL/TEST):     sadece (gerekirse boyutlandır) + tensör + normalize
#   girdi_boyutu: MLP için 64, diğerleri için 128.
# =============================================================================
def transform_olustur(mean, std, girdi_boyutu=BOYUT, artir=False):
    adimlar = []
    if artir:
        adimlar += [
            T.RandomResizedCrop(BOYUT, scale=(0.85, 1.0)),   # yaprağın %85-100'ünü al, 128'e büyüt
            T.RandomHorizontalFlip(),                        # %50 ihtimalle ayna görüntüsü
            T.RandomVerticalFlip(),                          # yaprağın "üstü" yok, dikey çevirme de geçerli
            T.ColorJitter(brightness=0.2, contrast=0.2),     # ışık farkları; RENK TONUNA dokunmuyoruz
        ]
    if girdi_boyutu != BOYUT:
        adimlar.append(T.Resize(girdi_boyutu))
    adimlar += [
        T.ToTensor(),              # (H,W,C) uint8 0-255  ->  (C,H,W) float 0-1
        T.Normalize(mean, std),    # her kanal: (x - mean) / std  -> ~0 ortalama, ~1 std
    ]
    return T.Compose(adimlar)


# =============================================================================
# YaprakVeriSeti  ->  TEK BİR KÜMENİN (train / val / test) ÖRNEKLERİNİ SUNAR
#   __init__   : splits.csv'den bu kümenin satır numaralarını ve etiketlerini bulur.
#                Görüntüleri henüz YÜKLEMEZ.
#   __len__    : kümede kaç örnek var.
#   __getitem__: i. örneği verir -> (transform edilmiş görüntü tensörü, etiket)
#   .npy dosyası "bellek eşlemeli" (mmap) açılır: 890 MB'ın tamamı RAM'e
#   yüklenmez, sadece istenen görüntü diskten okunur.
# =============================================================================
class YaprakVeriSeti(Dataset):
    def __init__(self, surum, kume, transform):
        with open(SPLITS, newline="", encoding="utf-8") as f:
            satirlar = list(csv.DictReader(f))
        # CSV satır numarası = .npy içindeki görüntü numarası (preprocess.py'deki sıra)
        self.indeksler = np.array([i for i, s in enumerate(satirlar) if s["split"] == kume])
        self.etiketler = np.array([int(satirlar[i]["label"]) for i in self.indeksler])
        self.npy_yolu = CACHE / f"{surum}_{BOYUT}.npy"
        self.transform = transform
        self.dizi = None    # tembel açılış: ilk __getitem__ çağrısında açılacak

    def __len__(self):
        return len(self.indeksler)

    def __getitem__(self, i):
        if self.dizi is None:
            self.dizi = np.load(self.npy_yolu, mmap_mode="r")
        piksel = np.array(self.dizi[self.indeksler[i]])     # (128,128,3) uint8, diskten kopya
        x = self.transform(Image.fromarray(piksel))         # torchvision transform'ları PIL görüntü ister
        return x, int(self.etiketler[i])


# =============================================================================
# worker_tohumla  ->  TEKRARLANABİLİRLİK (paralel yükleyiciler için)
#   DataLoader birden fazla "worker" süreci açtığında her birinin rastgele
#   sayı üreteci ayrı ve tohumlu olmalı; yoksa artırmalar tekrarlanamaz.
# =============================================================================
def worker_tohumla(worker_id):
    tohum = torch.initial_seed() % 2**32
    np.random.seed(tohum)
    random.seed(tohum)


# =============================================================================
# loader_olustur  ->  BATCH'LER HALİNDE VERİ AKIŞI
#   Dataset'i sarar; 32'lik batch'ler üretir. karistir=True sadece TRAIN için.
#   generator + tohum: karıştırma sırası her çalıştırmada aynı olsun.
# =============================================================================
def loader_olustur(surum, kume, transform, batch_boyutu=32, karistir=False,
                   num_workers=2, tohum=42):
    veri_seti = YaprakVeriSeti(surum, kume, transform)
    g = torch.Generator()
    g.manual_seed(tohum)
    return DataLoader(
        veri_seti,
        batch_size=batch_boyutu,
        shuffle=karistir,
        num_workers=num_workers,
        worker_init_fn=worker_tohumla,
        generator=g,
        pin_memory=torch.cuda.is_available(),   # CPU->GPU kopyasını hızlandırır
        persistent_workers=num_workers > 0,     # worker'lar her epoch yeniden açılmasın (Windows'ta yavaş)
    )


# =============================================================================
# Hızlı kontrol: dosya doğrudan çalıştırılınca şekilleri ve değerleri yazdırır.
# (Windows'ta num_workers > 0 için bu __main__ koruması ŞART.)
# =============================================================================
if __name__ == "__main__":
    mean, std = normalizasyon_degerleri("color")
    train_loader = loader_olustur("color", "train", transform_olustur(mean, std, artir=True), karistir=True)
    val_loader = loader_olustur("color", "val", transform_olustur(mean, std))

    print(f"train: {len(train_loader.dataset)} örnek, val: {len(val_loader.dataset)} örnek")
    print("train sınıf sayıları:", np.bincount(train_loader.dataset.etiketler))

    x, y = next(iter(train_loader))
    print(f"batch şekli: {tuple(x.shape)}  tip: {x.dtype}")
    print(f"etiketler (karışık olmalı): {y.tolist()}")
    print(f"kanal ortalaması (~0): {x.mean(dim=(0, 2, 3)).tolist()}")
    print(f"kanal std'si    (~1): {x.std(dim=(0, 2, 3)).tolist()}")

    x, y = next(iter(val_loader))
    print(f"val ilk batch etiketleri: {y.tolist()}")