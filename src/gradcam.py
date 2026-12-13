"""Grad-CAM ile "model NEREYE bakıyor?" sorusunu ölçer -> kısa yol öğrenme (shortcut) analizi.

Ne yapar?
  D5'teki 4 yapılandırmanın (CNN / ResNet-18-yok  x  renkli / segmente eğitim) her tohumu için
  test kümesindeki HER görüntünün Grad-CAM ısı haritasını çıkarır ve şunu ölçer:

      yaprak içi enerji oranı = (maske içindeki ısı toplamı) / (tüm ısı toplamı)

  Yaprak maskesi, aynı görüntünün SEGMENTE sürümünden gelir (siyah olmayan pikseller = yaprak).
  Renkli ve segmente sürüm aynı satırda tutulduğu için (split.py) maske ile görüntü birebir hizalı.

Neden "yaprak alanı" ile kıyaslıyoruz?
  Isı haritası tamamen düzgün (her yere eşit) olsaydı oran = yaprağın kapladığı alan oranı olurdu.
  Bu yüzden ham oranın yanında  "odak katsayısı = enerji oranı / alan oranı"  da raporlanır:
    > 1  -> model yaprağa şans düzeyinden FAZLA bakıyor
    < 1  -> model arka plana şans düzeyinden fazla bakıyor

Her model iki test sürümünde ölçülür (renkli girdi, segmente girdi). Asıl ilgilendiğimiz:
renkli girdide (arka plan VAR iken) model yaprağa mı arka plana mı bakıyor.

Girdi : runs/<ad>/best.pt, data/splits.csv, data/cache/{color,segmented}_128.npy
Çıktı (results/gradcam/ altında):
  gradcam_sonuclari.csv   her çalıştırma x test sürümü: ortalama enerji oranı, alan oranı, odak katsayısı
  gradcam_ozet.csv        yapılandırma bazında 3 tohum ortalama ± std
  gradcam_sinif.csv       sınıf başına ortalama enerji oranı (tohum ortalaması)
Katman: CNN'de son evrişim bloğu; ResNet'te layer4 (ana) ve layer3 (duyarlılık analizi, bkz. hedef_katman).
  ornekler_renkli.png     her sınıftan 1 test görüntüsü x 6 (model, katman) ısı haritası (tohum 42)
  ornekler_segmente.png   aynısı segmente girdiyle
  dogru_yanlis_<model>.png  her sınıftan 5 DOĞRU + 5 YANLIŞ sınıflanan test görüntüsü (renkli girdi, tohum 42)
  karisan_ciftler.png     en çok karışan 3 sınıf çiftinin yanlış örnekleri, iki modelin haritasıyla
Kullanım (proje kökünden):  python src/gradcam.py         (~birkaç dakika, eğitim yok)
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows "OMP: Error #15"; torch'tan ÖNCE

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CACHE, YaprakVeriSeti, transform_olustur
from evaluate import SINIF_KISA, modeli_yukle

KOK = Path(__file__).resolve().parents[1]
RUNS = KOK / "runs"
CIKTI = KOK / "results" / "gradcam"
TOHUMLAR = (42, 123, 2026)

# D5'in 4 yapılandırması: (yapılandırma adı, model türü, eğitim sürümü)
YAPILANDIRMALAR = [
    ("cnn_color", "cnn", "color"),
    ("cnn_segmented", "cnn", "segmented"),
    ("resnet18-yok_color", "resnet18", "color"),
    ("resnet18-yok_segmented", "resnet18", "segmented"),
]
# Ayrıntılı figürler (5 doğru + 5 yanlış, karışan çiftler) için tüm test haritası saklanacak modeller.
# ResNet'te layer3: layer4'ün 4x4 haritası tek tip leke verdiği için görsel incelemede bilgi taşımıyor.
DETAY = ["cnn_color [son_blok]", "resnet18-yok_color [layer3]"]
MASKE_ESIGI = 20   # segmente görüntüde max(R,G,B) > 20 ise yaprak. Tam 0 değil: JPEG gürültüsü ve
                   # 128'e küçültmede kenarlarda oluşan koyu geçiş pikselleri arka plan sayılsın diye.


# =============================================================================
# hedef_katman  ->  GRAD-CAM'İN BAĞLANACAĞI KATMANI SEÇ
#   CNN    : son evrişim bloğu (bloklar[-1]) -> çıkış 128 kanal x 8x8
#   ResNet : layer4                          -> çıkış 512 kanal x 4x4  (girdi 128 olduğu için)
#   Neden son evrişim katmanı?  Hem en "anlamsal" (sınıfa özgü) özellikler orada,
#   hem de hâlâ uzamsal (konum) bilgisi var. Sonrasında GAP konumu siler.
#   EK (duyarlılık analizi): ResNet'te layer3 -> 256 kanal x 8x8.
#     128 piksel girdide layer4 haritası sadece 4x4; 128'e büyütülünce her görüntüde
#     "ortada bulanık leke" çıkıyor ve yaprak/arka plan ayrımı yapamıyor. layer3,
#     CNN'in son bloğuyla AYNI çözünürlükte (8x8) olduğu için ikisi adil kıyaslanır.
#   Girdi: model, "resnet18", "layer3"  ->  Çıktı: model.ag.layer3
# =============================================================================
KATMANLAR = {"cnn": ["son_blok"], "resnet18": ["layer4", "layer3"]}


def hedef_katman(model, tur, katman):
    if tur == "cnn":
        return model.bloklar[-1]
    return getattr(model.ag, katman)    # "layer4" -> model.ag.layer4


# =============================================================================
# GradCAM  ->  BİR KATMANA KANCA (HOOK) TAKIP ISI HARİTASI ÜRETEN SINIF
#   1) forward hook : katmanın çıkışını (aktivasyon A, şekil B x K x h x w) saklar,
#                     ve o tensöre bir gradyan kancası takar.
#   2) backward     : seçilen sınıfın logit'inden geriye yayılım yapılır; kanca
#                     dLogit/dA gradyanını yakalar.
#   3) ağırlık      : her kanal k için  a_k = gradyanın uzamsal ortalaması
#   4) harita       : ReLU( sum_k a_k * A_k )  -> sadece sınıfı ARTIRAN bölgeler kalır
#   5) büyütme      : h x w (8x8 veya 4x4) -> girdi boyutu 128x128 (bilinear)
#   Girdi : x (B,3,H,W) normalize tensör
#   Çıktı : (haritalar (B,128,128) numpy, tahmin edilen sınıflar (B,))
# =============================================================================
class GradCAM:
    def __init__(self, model, katman):
        self.model = model
        self.aktivasyon = None
        self.gradyan = None
        self.kanca = katman.register_forward_hook(self._ileri_kanca)

    def kaldir(self):            # işi bitince kancayı sök: aynı modele ikinci kez takılmasın
        self.kanca.remove()

    def _ileri_kanca(self, modul, girdi, cikti):
        self.aktivasyon = cikti
        cikti.register_hook(self._gradyan_kancasi)   # backward sırasında bu tensörün gradyanı buraya gelir

    def _gradyan_kancasi(self, grad):
        self.gradyan = grad

    def __call__(self, x, cikis_boyutu=128):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():                    # değerlendirme ama gradyan GEREKİYOR (no_grad olmaz)
            logit = self.model(x)
            tahmin = logit.argmax(1)
            # Tahmin edilen sınıfın logit'i: "model kararını neye dayandırdı?" sorusu.
            # Toplamak sorun değil: eval modunda (BN sabit) örnekler birbirini etkilemez,
            # her örneğin gradyanı sadece kendi logit'inden gelir.
            logit.gather(1, tahmin[:, None]).sum().backward()
        agirlik = self.gradyan.mean(dim=(2, 3), keepdim=True)            # (B,K,1,1)
        harita = F.relu((agirlik * self.aktivasyon).sum(dim=1, keepdim=True))  # (B,1,h,w)
        harita = F.interpolate(harita, size=(cikis_boyutu, cikis_boyutu),
                               mode="bilinear", align_corners=False)     # maske ile aynı boyut
        return harita[:, 0].detach().cpu().numpy(), tahmin.cpu().numpy()


# =============================================================================
# maskeleri_yukle  ->  TEST GÖRÜNTÜLERİNİN YAPRAK MASKELERİ
#   segmented_128.npy'den test satırlarını alır; siyah olmayan piksel = yaprak (True).
#   Girdi : test indeksleri (splits.csv satır numaraları)
#   Çıktı : (N,128,128) bool.  Örn. maske.mean() ~ 0.4 -> görüntünün %40'ı yaprak
# =============================================================================
def maskeleri_yukle(indeksler):
    seg = np.load(CACHE / "segmented_128.npy", mmap_mode="r")
    return np.asarray(seg[indeksler]).max(axis=3) > MASKE_ESIGI


# =============================================================================
# model_icin_gradcam  ->  BİR MODELİN TÜM TEST KÜMESİNDEKİ ISI HARİTALARI VE ORANLAR
#   Test görüntüleri modelin EĞİTİLDİĞİ normalizasyonla verilir (evaluate.py ile aynı mantık).
#   Her görüntü için:  enerji oranı = sum(harita * maske) / sum(harita)
#   Harita tamamen sıfırsa (ReLU her şeyi kestiyse) oran tanımsız -> NaN, ortalamaya katılmaz.
#   Çıktı : (oranlar (N,), tahminler (N,), haritalar (N,128,128) float16)
# =============================================================================
def model_icin_gradcam(model, tur, katman, ayarlar, test_surum, maskeler, cihaz, batch=64):
    tf = transform_olustur(ayarlar["mean"], ayarlar["std"], ayarlar["girdi_boyutu"], artir=False)
    veri = YaprakVeriSeti(test_surum, "test", tf)
    loader = DataLoader(veri, batch_size=batch, shuffle=False, num_workers=0)   # sıra = maskelerin sırası
    cam = GradCAM(model, hedef_katman(model, tur, katman))

    haritalar, tahminler = [], []
    for x, _ in loader:
        h, t = cam(x.to(cihaz))
        haritalar.append(h.astype(np.float16))   # bellek: 2700 x 128 x 128 x 2 bayt ~ 90 MB
        tahminler.append(t)
    cam.kaldir()
    haritalar =np.concatenate(haritalar).astype(np.float32)
    toplam = haritalar.sum(axis=(1, 2))
    ic = (haritalar * maskeler).sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        oran = np.where(toplam > 0, ic / toplam, np.nan)
    return oran, np.concatenate(tahminler), haritalar


# =============================================================================
# ornek_sec  ->  ÖRNEK FİGÜR İÇİN HER SINIFTAN 1 TEST GÖRÜNTÜSÜ
#   Rastgele değil, sabit: her sınıfın test kümesindeki ilk görüntüsü -> herkes aynı figürü üretir.
#   Çıktı : 10 elemanlı liste (test kümesi içindeki sıra numaraları)
# =============================================================================
def ornek_sec(etiketler):
    return [int(np.flatnonzero(etiketler == c)[0]) for c in range(10)]


# =============================================================================
# ornek_figuru_ciz  ->  SATIR = SINIF, SÜTUN = GÖRÜNTÜ + HER (MODEL, KATMAN) ISI HARİTASI
#   Isı haritası görüntünün üzerine yarı saydam (jet renk haritası) çizilir;
#   yaprak sınırı beyaz kontur ile gösterilir, başlıkta o görüntünün yaprak içi oranı.
# =============================================================================
def ornek_figuru_ciz(goruntuler, maskeler, haritalar, oranlar, tahminler, etiketler, baslik, yol):
    n, sutunlar = len(goruntuler), list(haritalar)       # sütun anahtarı ör. "cnn_color [son_blok]"
    fig, eksen = plt.subplots(n, 1 + len(sutunlar), figsize=(2.1 * (1 + len(sutunlar)), 2.1 * n))
    for i in range(n):
        eksen[i, 0].imshow(goruntuler[i])
        eksen[i, 0].set_ylabel(SINIF_KISA[etiketler[i]], fontsize=8)
        if i == 0:
            eksen[i, 0].set_title("Girdi", fontsize=9)
        for j, ad in enumerate(sutunlar, 1):
            ax = eksen[i, j]
            ax.imshow(goruntuler[i])
            h = haritalar[ad][i]
            ax.imshow(h / (h.max() + 1e-8), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.contour(maskeler[i], levels=[0.5], colors="white", linewidths=0.6)
            dogru = "✓" if tahminler[ad][i] == etiketler[i] else "✗"
            ust = ad.replace(" [", "\n[") + "\n" if i == 0 else ""
            ax.set_title(f"{ust}yaprak içi {oranlar[ad][i]:.2f} {dogru}", fontsize=7)
        for ax in eksen[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(baslik, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))   # üstte başlığa yer bırak (sütun adlarıyla çakışmasın)
    fig.savefig(yol, dpi=110)
    plt.close(fig)


# =============================================================================
# izgara_ciz  ->  GENEL AMAÇLI ISI HARİTASI IZGARASI
#   hucreler[i][j] = (goruntu, maske, harita, alt_baslik)  veya  None (boş bırak)
#   Örn. 10 satır (sınıf) x 10 sütun (5 doğru + 5 yanlış) figürü bununla çizilir.
# =============================================================================
def izgara_ciz(hucreler, satir_adlari, baslik, yol, sutun_adlari=None):
    n_s, n_k = len(hucreler), max(len(r) for r in hucreler)
    fig, eksen = plt.subplots(n_s, n_k, figsize=(1.7 * n_k, 1.85 * n_s), squeeze=False)
    for i, satir in enumerate(hucreler):
        for j in range(n_k):
            ax = eksen[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            hucre = satir[j] if j < len(satir) else None
            if hucre is None:
                ax.axis("off")
                continue
            goruntu, maske, harita, alt = hucre
            ax.imshow(goruntu)
            ax.imshow(harita / (harita.max() + 1e-8), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.contour(maske, levels=[0.5], colors="white", linewidths=0.5)
            ax.set_title(alt, fontsize=6)
        eksen[i, 0].axis("on"); eksen[i, 0].set_xticks([]); eksen[i, 0].set_yticks([])
        eksen[i, 0].set_ylabel(satir_adlari[i], fontsize=7)
        if sutun_adlari and i == 0:
            for j, ad in enumerate(sutun_adlari):
                eksen[0, j].set_title(f"{ad}\n{eksen[0, j].get_title()}", fontsize=6)
    fig.suptitle(baslik, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(yol, dpi=100)
    plt.close(fig)


# =============================================================================
# detay_figurleri  ->  ÖNERİDEKİ B10 İNCELEMELERİ
#   (a) Her sınıftan ilk 5 DOĞRU ve ilk 5 YANLIŞ sınıflanan test görüntüsü (sabit seçim,
#       rastgele değil). Az hata yapılan sınıflarda 5'ten az yanlış olabilir -> boş hücre.
#   (b) CNN'in (tohum 42) en çok karıştırdığı 3 (gerçek -> tahmin) çifti: her çiftten en fazla
#       4 yanlış örnek; her örnek iki modelin haritasıyla yan yana (CNN | ResNet layer3).
#   Girdi: tam = {anahtar: (haritalar, tahminler, oranlar)}  (renkli test girdisi, tohum 42)
# =============================================================================
def detay_figurleri(tam, etiketler, goruntuler, maskeler):
    for anahtar in DETAY:
        harita, tahmin, oran = tam[anahtar]
        hucreler = []
        for c in range(10):
            sinif = np.flatnonzero(etiketler == c)
            dogru = sinif[tahmin[sinif] == c][:5]
            yanlis = sinif[tahmin[sinif] != c][:5]
            satir = [(goruntuler[k], maskeler[k], harita[k], f"doğru | {oran[k]:.2f}") for k in dogru]
            satir += [None] * (5 - len(satir))
            satir += [(goruntuler[k], maskeler[k], harita[k],
                       f"→{SINIF_KISA[tahmin[k]][:10]} | {oran[k]:.2f}") for k in yanlis]
            hucreler.append(satir)
        dosya = "dogru_yanlis_" + anahtar.split(" ")[0] + ".png"
        izgara_ciz(hucreler, SINIF_KISA,
                   f"{anahtar} — sol 5: doğru, sağ 5: yanlış (→ tahmin) | sayı: yaprak içi oran",
                   CIKTI / dosya)

    # (b) en çok karışan çiftler (CNN'e göre)
    cnn_tahmin = tam[DETAY[0]][1]
    yanlis = etiketler != cnn_tahmin
    ciftler = pd.Series(list(zip(etiketler[yanlis], cnn_tahmin[yanlis]))).value_counts().head(3)
    hucreler, adlar = [], []
    for (g, t), adet in ciftler.items():
        orn = np.flatnonzero((etiketler == g) & (cnn_tahmin == t))[:4]
        satir = []
        for k in orn:
            for anahtar in DETAY:
                h, tah, o = tam[anahtar]
                kisa = "CNN" if anahtar.startswith("cnn") else "ResNet"
                satir.append((goruntuler[k], maskeler[k], h[k],
                              f"{kisa}: →{SINIF_KISA[tah[k]][:10]} | {o[k]:.2f}"))
        hucreler.append(satir)
        adlar.append(f"{SINIF_KISA[g]}\n→ {SINIF_KISA[t]}\n({adet} hata)")
    izgara_ciz(hucreler, adlar, "CNN'in en çok karıştırdığı çiftler (renkli test, tohum 42) — "
               "her örnek: CNN | ResNet-layer3", CIKTI / "karisan_ciftler.png")
    return ciftler


# =============================================================================
# main  ->  4 YAPILANDIRMA x 3 TOHUM x (KATMAN) x 2 TEST SÜRÜMÜ
#   1) Test maskelerini yükle, yaprak alan oranını hesapla (şans düzeyi).
#   2) Her modelde her test sürümü için Grad-CAM -> görüntü başına oran.
#   3) Tablolar: çalıştırma bazında, yapılandırma ortalaması, sınıf bazında.
#   4) Tohum 42 modelleriyle her sınıftan 1 örnek görüntünün figürü.
# =============================================================================
def main():
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    CIKTI.mkdir(parents=True, exist_ok=True)

    test = YaprakVeriSeti("color", "test", None)       # sadece indeks ve etiketler için
    maskeler = maskeleri_yukle(test.indeksler)
    alan = maskeler.mean(axis=(1, 2))                   # görüntü başına yaprak alan oranı
    print(f"Test: {len(test)} görüntü | ortalama yaprak alanı %{100 * alan.mean():.1f} "
          f"(düzgün ısı haritasının alacağı oran = şans düzeyi)")

    ornek = ornek_sec(test.etiketler)
    ornek_harita = {s: {} for s in ("color", "segmented")}
    ornek_oran = {s: {} for s in ("color", "segmented")}
    ornek_tahmin = {s: {} for s in ("color", "segmented")}
    tam = {}   # DETAY modellerinin tüm renkli test haritaları (tohum 42)

    satirlar, sinif_satirlari = [], []
    for ad, tur, egitim_surum in YAPILANDIRMALAR:
        for tohum in TOHUMLAR:
            klasor = RUNS / f"{ad}_s{tohum}"
            model, ayarlar = modeli_yukle(klasor, cihaz)
            for p in model.parameters():     # dondurulmuş katman olsa bile gradyan aksın diye;
                p.requires_grad_(True)       # optimizer yok, ağırlıklar DEĞİŞMEZ
            for katman, test_surum in [(k, s) for k in KATMANLAR[tur] for s in ("color", "segmented")]:
                anahtar = f"{ad} [{katman}]"
                oran, tahmin, harita = model_icin_gradcam(model, tur, katman, ayarlar, test_surum,
                                                          maskeler, cihaz)
                dogru = tahmin == test.etiketler
                satirlar.append({
                    "calistirma": klasor.name, "yapilandirma": ad, "katman": katman,
                    "egitim_surum": egitim_surum,
                    "test_surum": test_surum, "tohum": tohum,
                    "enerji_orani": np.nanmean(oran),
                    "enerji_orani_dogru": np.nanmean(oran[dogru]),      # sadece doğru bilinenlerde
                    "enerji_orani_yanlis": np.nanmean(oran[~dogru]) if (~dogru).any() else np.nan,
                    "alan_orani": alan.mean(),
                    "odak_katsayisi": np.nanmean(oran) / alan.mean(),
                    "dogruluk": dogru.mean(),
                })
                for c in range(10):
                    s = test.etiketler == c
                    sinif_satirlari.append({"yapilandirma": ad, "katman": katman, "test_surum": test_surum,
                                            "tohum": tohum,
                                            "sinif": SINIF_KISA[c], "enerji_orani": np.nanmean(oran[s]),
                                            "alan_orani": alan[s].mean()})
                if tohum == 42:
                    ornek_harita[test_surum][anahtar] = harita[ornek]
                    ornek_oran[test_surum][anahtar] = oran[ornek]
                    ornek_tahmin[test_surum][anahtar] = tahmin[ornek]
                    if test_surum == "color" and anahtar in DETAY:
                        tam[anahtar] = (harita.astype(np.float16), tahmin, oran)
                print(f"  {klasor.name:28s} {katman:8s} test={test_surum:9s} yaprak içi {np.nanmean(oran):.3f} "
                      f"(odak {np.nanmean(oran) / alan.mean():.2f})", flush=True)
            del model
            torch.cuda.empty_cache()

    # --- Tablolar ---
    df = pd.DataFrame(satirlar).round(4)
    df.to_csv(CIKTI / "gradcam_sonuclari.csv", index=False)
    ozet = (df.groupby(["yapilandirma", "katman", "egitim_surum", "test_surum"], sort=False)
              [["enerji_orani", "enerji_orani_dogru", "enerji_orani_yanlis", "odak_katsayisi", "dogruluk"]]
              .agg(["mean", "std"]).round(4))
    ozet.columns = [f"{a}_{b}" for a, b in ozet.columns]
    ozet.reset_index().to_csv(CIKTI / "gradcam_ozet.csv", index=False)
    sinif = (pd.DataFrame(sinif_satirlari).groupby(["yapilandirma", "katman", "test_surum", "sinif"], sort=False)
               [["enerji_orani", "alan_orani"]].mean().round(4))
    sinif.reset_index().to_csv(CIKTI / "gradcam_sinif.csv", index=False)

    print(f"\n=== Yaprak içi Grad-CAM enerji oranı (3 tohum ort. ± std) | şans düzeyi {alan.mean():.3f} ===")
    print(ozet[["enerji_orani_mean", "enerji_orani_std", "odak_katsayisi_mean"]].to_string())

    # --- Örnek figürler ---
    for test_surum, dosya, baslik in (("color", "ornekler_renkli.png", "Renkli girdi"),
                                      ("segmented", "ornekler_segmente.png", "Segmente girdi")):
        npy = np.load(CACHE / f"{test_surum}_128.npy", mmap_mode="r")
        goruntuler = np.asarray(npy[test.indeksler[ornek]])
        ornek_figuru_ciz(goruntuler, maskeler[ornek], ornek_harita[test_surum], ornek_oran[test_surum],
                         ornek_tahmin[test_surum], test.etiketler[ornek],
                         f"Grad-CAM — {baslik} (tohum 42). Beyaz çizgi: yaprak sınırı", CIKTI / dosya)
    renkli = np.asarray(np.load(CACHE / "color_128.npy", mmap_mode="r")[test.indeksler])
    ciftler = detay_figurleri(tam, test.etiketler, renkli, maskeler)
    print("\nCNN'in en çok karıştırdığı çiftler (gerçek, tahmin): adet")
    for (g, t), adet in ciftler.items():
        print(f"  {SINIF_KISA[g]} -> {SINIF_KISA[t]}: {adet}")
    print(f"Kaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
