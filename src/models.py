"""Projedeki modeller: MLP, SimpleCNN, ResNet-18 (3 dondurma stratejisi).
Hızlı kontrol (proje kökünden):  python src/models.py
"""
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

SINIF_SAYISI = 10


# =============================================================================
# MLP  ->  EVRİŞİMSİZ TABAN ÇİZGİSİ (baseline)
#   64x64x3 görüntüyü 12.288 sayılık düz bir vektöre açar (Flatten),
#   sonra 512 -> 128 -> 10 tam bağlı katmanlardan geçirir.
#   Pikseller arası komşuluk bilgisini KULLANAMAZ: görüntüyü bir sayı
#   listesi olarak görür. CNN'in neden gerekli olduğunu göstermek için var.
#   Girdi : (B, 3, 64, 64)   Çıktı : (B, 10) logit
# =============================================================================
class MLP(nn.Module):
    def __init__(self, girdi_boyutu=64):
        super().__init__()
        self.ag = nn.Sequential(
            nn.Flatten(),                                  # (B,3,64,64) -> (B,12288)
            nn.Linear(3 * girdi_boyutu * girdi_boyutu, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, SINIF_SAYISI),                  # SON KATMAN: softmax YOK
        )

    def forward(self, x):
        return self.ag(x)


# =============================================================================
# evrisim_blogu  ->  CNN'İN TEKRARLANAN YAPI TAŞI
#   Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2
#   Conv: yerel desenleri (kenar, leke, doku) yakalar; kanal sayısını artırır.
#   BatchNorm: ara çıktıları ölçekler -> eğitim daha hızlı ve kararlı.
#   MaxPool: yükseklik ve genişliği yarıya indirir.
# =============================================================================
def evrisim_blogu(giris_kanal, cikis_kanal):
    return nn.Sequential(
        nn.Conv2d(giris_kanal, cikis_kanal, kernel_size=3, padding=1),   # padding=1: boyut korunur
        nn.BatchNorm2d(cikis_kanal),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


# =============================================================================
# SimpleCNN  ->  SIFIRDAN EĞİTİLEN ANA MODEL (~99K parametre)
#   4 blok, kanallar 16 -> 32 -> 64 -> 128, boyut 128 -> 64 -> 32 -> 16 -> 8
#   GAP (Global Average Pooling): her kanalın 8x8 haritasının ortalaması
#   -> 128 sayı. Sonra Dropout 0.3 ve 10 çıkışlı doğrusal katman.
#   Grad-CAM hedefi: self.bloklar[-1] (son evrişim bloğu).
#   Girdi : (B, 3, 128, 128)   Çıktı : (B, 10) logit
# =============================================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.bloklar = nn.Sequential(
            evrisim_blogu(3, 16),      # -> (B, 16, 64, 64)
            evrisim_blogu(16, 32),     # -> (B, 32, 32, 32)
            evrisim_blogu(32, 64),     # -> (B, 64, 16, 16)
            evrisim_blogu(64, 128),    # -> (B, 128, 8, 8)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)            # -> (B, 128, 1, 1)
        self.siniflandirici = nn.Sequential(
            nn.Flatten(),                             # -> (B, 128)
            nn.Dropout(0.3),
            nn.Linear(128, SINIF_SAYISI),             # -> (B, 10), softmax YOK
        )

    def forward(self, x):
        return self.siniflandirici(self.gap(self.bloklar(x)))


# =============================================================================
# ResNet18  ->  TRANSFER ÖĞRENME (ImageNet ağırlıklarıyla)
#   Son katmanı (fc: 512 -> 1000 ImageNet sınıfı) 512 -> 10 ile değiştirir.
#   dondurma:
#     "fc"     : sadece yeni fc eğitilir; geri kalan her şey donuk
#     "layer4" : layer4 + fc eğitilir
#     "yok"    : bütün ağ eğitilir (ince ayar / fine-tuning)
#   Donuk katmanlarda requires_grad=False -> gradyan hesaplanmaz, güncellenmez.
#   Grad-CAM hedefi: self.ag.layer4.
#   Girdi : (B, 3, 128, 128)   Çıktı : (B, 10) logit
# =============================================================================
class ResNet18(nn.Module):
    def __init__(self, dondurma="yok"):
        super().__init__()
        self.ag = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)   # ilk seferde indirir (~45 MB)
        self.ag.fc = nn.Linear(self.ag.fc.in_features, SINIF_SAYISI)

        if dondurma in ("fc", "layer4"):
            for p in self.ag.parameters():            # 1) her şeyi dondur
                p.requires_grad = False
            for p in self.ag.fc.parameters():         # 2) fc'yi çöz
                p.requires_grad = True
            if dondurma == "layer4":
                for p in self.ag.layer4.parameters(): # 3) gerekirse layer4'ü de çöz
                    p.requires_grad = True
        elif dondurma != "yok":
            raise ValueError(f"Bilinmeyen dondurma modu: {dondurma}")

    def forward(self, x):
        return self.ag(x)

    # -------------------------------------------------------------------------
    # train() üzerine yazma  ->  DONUK BatchNorm KATMANLARINI KORUMA
    #   model.train() normalde bütün BatchNorm katmanlarını eğitim moduna alır;
    #   eğitim modunda BN, ImageNet'ten gelen "ortalama/varyans" istatistiklerini
    #   bizim verimizle GÜNCELLER - ağırlıkları donuk olsa bile.
    #   Donuk bir katmanın istatistikleri değişirse, sonraki katmanlar alışık
    #   olmadıkları girdiler görür. Bu yüzden donuk BN'leri eval modunda tutuyoruz.
    # -------------------------------------------------------------------------
    def train(self, mode=True):
        super().train(mode)
        if mode:
            for m in self.ag.modules():
                if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad:
                    m.eval()
        return self


# =============================================================================
# model_olustur  ->  İSİMDEN MODEL ÜRETEN FABRİKA
#   train.py'de "--model cnn" gibi bir metinden doğru modeli kurmak için.
#   Ayrıca modelin beklediği girdi boyutunu ve ImageNet normalizasyonu
#   gerekip gerekmediğini döndürür (dataset.py bunları kullanacak).
# =============================================================================
def model_olustur(ad, dondurma="yok"):
    if ad == "mlp":
        return MLP(), 64, False
    if ad == "cnn":
        return SimpleCNN(), 128, False
    if ad == "resnet18":
        return ResNet18(dondurma), 128, True
    raise ValueError(f"Bilinmeyen model: {ad}")


def parametre_say(model):
    toplam = sum(p.numel() for p in model.parameters())
    egitilebilir = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return toplam, egitilebilir


# =============================================================================
# Hızlı kontrol: her modele rastgele bir batch verip çıktı şeklini ve
# parametre sayılarını yazdırır.
# =============================================================================
if __name__ == "__main__":
    denemeler = [("mlp", "yok"), ("cnn", "yok"),
                 ("resnet18", "fc"), ("resnet18", "layer4"), ("resnet18", "yok")]
    for ad, dondurma in denemeler:
        model, boyut, _ = model_olustur(ad, dondurma)
        x = torch.randn(4, 3, boyut, boyut)
        cikti = model(x)
        toplam, egit = parametre_say(model)
        print(f"{ad:9s} {dondurma:7s} girdi={tuple(x.shape)} çıktı={tuple(cikti.shape)} "
              f"parametre={toplam:>10,}  eğitilebilir={egit:>10,}")