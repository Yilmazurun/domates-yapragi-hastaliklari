"""Eğitilmiş modelleri TEST kümesinde değerlendirir -> raporun nihai sayıları.

Test kümesine projede SADECE bu dosya dokunur. Model seçimi (en iyi epoch) ve bütün
ayarlar eğitim sırasında val kümesiyle yapıldı; burada hiçbir şey seçilmez, sadece ölçülür.

Her model İKİ test kümesinde ölçülür: renkli (color) ve segmente (segmented).
  -> D5'in 2x2 tablosu (eğitim sürümü x test sürümü) buradan kendiliğinden çıkar.

Kullanım (proje kökünden):
  python src/evaluate.py                                      # bitmiş bütün çalıştırmalar, TEST
  python src/evaluate.py --kume val --sadece cnn_color_s42    # kod denemesi: teste bakmadan, val ile
Çıktılar (results/ altında, <kume> = test veya val):
  <kume>_sonuclari.csv      her çalıştırma x test sürümü = bir satır
  <kume>_ozet.csv           aynı yapılandırmanın 3 tohumu üzerinden ortalama ve std
  <kume>_sinif_f1.csv       her yapılandırmanın sınıf başına F1'i (tohum ortalaması)
  karisiklik_<kume>/*.png   karmaşıklık matrisleri (tohum 42, kendi sürümünde)
  runs/<ad>/<kume>_<surum>.json  her ölçümün ayrıntısı (P/R/F1, matris)
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows "OMP: Error #15"; torch'tan ÖNCE

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import YaprakVeriSeti, transform_olustur
from metrics import metrikleri_hesapla
from models import model_olustur

KOK = Path(__file__).resolve().parents[1]
RUNS = KOK / "runs"
SONUCLAR = KOK / "results"

# Grafik ve tablolarda okunabilir sınıf adları (sıra = etiket numarası 0-9)
SINIF_KISA = ["Bakteriyel leke", "Erken yanıklık", "Geç yanıklık", "Yaprak küfü",
              "Septoria", "Örümcek akarı", "Hedef leke", "YLCV", "Mozaik", "Sağlıklı"]


# =============================================================================
# argumanlari_al  ->  HANGİ KÜME, HANGİ ÇALIŞTIRMALAR
#   --kume val    : kodu denerken kullan (test kümesine erken bakmamak için)
#   --sadece XYZ  : sadece adında XYZ geçen çalıştırmalar (ör. "cnn_color")
# =============================================================================
def argumanlari_al():
    p = argparse.ArgumentParser()
    p.add_argument("--kume", choices=["val", "test"], default="test")
    p.add_argument("--sadece", default="", help="adında bu metin geçen çalıştırmalar")
    p.add_argument("--batch", type=int, default=64)
    return p.parse_args()


# =============================================================================
# bitmis_calistirmalar  ->  DEĞERLENDİRİLECEK KLASÖRLERİ BUL
#   Şart: gecmis.csv var (train.py onu EN SONDA yazar -> eğitim bitmiş demek)
#   ve best.pt var. "_hizli" deneme çalıştırmaları hariç.
#   Böylece arka planda hâlâ eğitilen bir model yanlışlıkla ölçülmez.
# =============================================================================
def bitmis_calistirmalar(sadece):
    return sorted(
        k for k in RUNS.iterdir()
        if k.is_dir() and (k / "gecmis.csv").exists() and (k / "best.pt").exists()
        and not k.name.endswith("_hizli") and sadece in k.name
    )


# =============================================================================
# modeli_yukle  ->  best.pt'DEN MODELİ VE AYARLARINI GERİ KUR
#   Önce aynı mimari boş olarak kurulur (model_olustur), sonra kaydedilen
#   ağırlıklar üzerine yüklenir. ResNet önce ImageNet ağırlıklarıyla kurulur,
#   hemen ardından bizim eğittiğimiz ağırlıklar onların yerine geçer.
#   eval(): Dropout kapalı, BatchNorm sabit istatistiklerle -> ölçüm deterministik.
# =============================================================================
def modeli_yukle(klasor, cihaz):
    kayit = torch.load(klasor / "best.pt", map_location=cihaz, weights_only=True)
    ayarlar = kayit["ayarlar"]
    model, _, _ = model_olustur(ayarlar["model"], ayarlar["dondurma"])
    model.load_state_dict(kayit["model"])
    return model.to(cihaz).eval(), ayarlar


# =============================================================================
# tahmin_et  ->  BİR MODEL, BİR KÜME, BİR SÜRÜM: BÜTÜN TAHMİNLER
#   Normalizasyon: modelin EĞİTİLDİĞİ değerler (ayarlar["mean"/"std"]) kullanılır,
#   test sürümünün kendi değerleri DEĞİL. Model girdinin o ölçekte gelmesini
#   öğrendi; segmente test ederken bile aynı dönüşüm uygulanmalı.
#   Artırma YOK. num_workers=0: veri .npy'den hızlı okunuyor; Windows'ta her
#   çalıştırma için worker açmak (~25 sn) ölçümün kendisinden uzun sürerdi.
#   Çıktı : (gerçek etiketler, tahmin edilen etiketler) -> iki numpy dizisi
# =============================================================================
@torch.no_grad()                       # gradyan hesaplanmaz: hız + bellek
def tahmin_et(model, surum, kume, ayarlar, cihaz, batch):
    tf = transform_olustur(ayarlar["mean"], ayarlar["std"], ayarlar["girdi_boyutu"], artir=False)
    veri = YaprakVeriSeti(surum, kume, tf)
    loader = DataLoader(veri, batch_size=batch, shuffle=False, num_workers=0)
    tahminler = [model(x.to(cihaz)).argmax(dim=1).cpu() for x, _ in loader]
    return veri.etiketler, torch.cat(tahminler).numpy()


# =============================================================================
# cogunluk_sinifi  ->  EN BASİT TABAN ÇİZGİSİ (baseline)
#   Görüntüye hiç bakmadan HER ŞEYE eğitimdeki en kalabalık sınıfı (YLCV) der.
#   Doğruluğu ~%29 çıkar ama makro-F1'i ~0.04: "doğruluk neden yanıltıcı"nın kanıtı.
# =============================================================================
def cogunluk_sinifi(kume):
    egitim = YaprakVeriSeti("color", "train", transform=None).etiketler
    cogunluk = int(np.bincount(egitim).argmax())
    gercek = YaprakVeriSeti("color", kume, transform=None).etiketler
    m = metrikleri_hesapla(gercek, np.full_like(gercek, cogunluk))
    return {"ad": "cogunluk", "yapilandirma": "cogunluk", "model": "cogunluk", "dondurma": "-",
            "egitim_surum": "color", "test_surum": "color", "artirma": "-",
            "sinif_agirlikli": "-", "tohum": "-", **m}


# =============================================================================
# karisiklik_ciz  ->  KARMAŞIKLIK MATRİSİ GRAFİĞİ
#   Satır = gerçek sınıf, sütun = tahmin. Renk: satır içi oran (recall),
#   hücre yazısı: adet. Köşegen dışı koyu hücre = model o iki sınıfı karıştırıyor.
# =============================================================================
def karisiklik_ciz(matris, baslik, yol):
    m = np.array(matris)
    oran = m / m.sum(axis=1, keepdims=True)          # her satırı kendi toplamına böl
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(m)):
        for j in range(len(m)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=8,
                        color="white" if oran[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(m)), SINIF_KISA, rotation=45, ha="right")
    ax.set_yticks(range(len(m)), SINIF_KISA)
    ax.set_xlabel("Tahmin edilen")
    ax.set_ylabel("Gerçek")
    ax.set_title(baslik)
    fig.tight_layout()
    fig.savefig(yol, dpi=130)
    plt.close(fig)


# =============================================================================
# main  ->  AKIŞ
#   1) Bitmiş her çalıştırma için: modeli yükle -> renkli ve segmente kümede ölç
#      -> ayrıntıyı json'a yaz, satırı tabloya ekle, (tohum 42 ise) matrisi çiz.
#   2) Çoğunluk sınıfı satırını ekle.
#   3) Tablolar: tüm satırlar, tohum ortalamaları, sınıf başına F1.
#   4) Ekrana: ana tablo (kendi sürümünde test) + D5 2x2 tabloları.
# =============================================================================
def main():
    a = argumanlari_al()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    klasorler = bitmis_calistirmalar(a.sadece)
    print(f"{len(klasorler)} çalıştırma, küme = {a.kume.upper()}\n")

    matris_klasoru = SONUCLAR / f"karisiklik_{a.kume}"
    matris_klasoru.mkdir(parents=True, exist_ok=True)
    satirlar, sinif_f1 = [], []

    # ---- 1) Her çalıştırma x her test sürümü
    for klasor in klasorler:
        model, ay = modeli_yukle(klasor, cihaz)
        yapilandirma = klasor.name.removesuffix(f"_s{ay['tohum']}")   # tohumsuz ad: "cnn_color"
        for test_surum in ("color", "segmented"):
            gercek, tahmin = tahmin_et(model, test_surum, a.kume, ay, cihaz, a.batch)
            m = metrikleri_hesapla(gercek, tahmin, sinif_bazinda=True)
            (klasor / f"{a.kume}_{test_surum}.json").write_text(json.dumps(m, indent=2))

            satirlar.append({
                "ad": klasor.name, "yapilandirma": yapilandirma, "model": ay["model"],
                "dondurma": ay["dondurma"] if ay["model"] == "resnet18" else "-",
                "egitim_surum": ay["surum"], "test_surum": test_surum,
                "artirma": not ay["artirmasiz"], "sinif_agirlikli": ay["sinif_agirlikli"],
                "tohum": ay["tohum"], "macro_f1": m["macro_f1"],
                "balanced_acc": m["balanced_acc"], "accuracy": m["accuracy"],
            })
            kendi_surumu = test_surum == ay["surum"]
            if kendi_surumu:
                sinif_f1.append({"yapilandirma": yapilandirma, "tohum": ay["tohum"],
                                 **dict(zip(SINIF_KISA, m["f1"]))})
                if ay["tohum"] == 42:
                    karisiklik_ciz(m["karisiklik_matrisi"], f"{yapilandirma} ({a.kume})",
                                   matris_klasoru / f"{yapilandirma}.png")
            isaret = "" if kendi_surumu else "   <- çapraz (D5)"
            print(f"{klasor.name:34s} test={test_surum:9s} makro-F1 {m['macro_f1']:.4f}  "
                  f"dengeli {m['balanced_acc']:.4f}{isaret}")
        del model
        torch.cuda.empty_cache()           # bir sonraki model için GPU belleğini boşalt

    # ---- 2) Çoğunluk sınıfı
    satirlar.append(cogunluk_sinifi(a.kume))

    # ---- 3) Tablolar
    df = pd.DataFrame(satirlar)
    df.to_csv(SONUCLAR / f"{a.kume}_sonuclari.csv", index=False)

    metrikler = ["macro_f1", "balanced_acc", "accuracy"]
    ozet = df.groupby(["yapilandirma", "egitim_surum", "test_surum"])[metrikler].agg(["mean", "std"])
    ozet.columns = [f"{m}_{istatistik}" for m, istatistik in ozet.columns]   # ("macro_f1","mean") -> "macro_f1_mean"
    ozet["n_tohum"] = df.groupby(["yapilandirma", "egitim_surum", "test_surum"]).size()
    ozet = ozet.round(4).reset_index()
    ozet.to_csv(SONUCLAR / f"{a.kume}_ozet.csv", index=False)

    if sinif_f1:
        (pd.DataFrame(sinif_f1).drop(columns="tohum").groupby("yapilandirma").mean()
         .round(4).to_csv(SONUCLAR / f"{a.kume}_sinif_f1.csv"))

    # ---- 4) Ekrana özet
    ana = ozet[ozet.egitim_surum == ozet.test_surum].sort_values("macro_f1_mean")
    print(f"\n=== Ana tablo ({a.kume}, kendi sürümünde) — makro-F1 ortalama ± std ===")
    for _, s in ana.iterrows():
        std = f"± {s.macro_f1_std:.4f}" if s.n_tohum > 1 else ""
        print(f"  {s.yapilandirma:28s} {s.macro_f1_mean:.4f} {std:10s} (n={s.n_tohum})")

    for temel in ("cnn", "resnet18-yok"):
        alt = df[df.yapilandirma.isin([f"{temel}_color", f"{temel}_segmented"])]
        if alt.empty:
            continue
        tablo = alt.pivot_table(index="egitim_surum", columns="test_surum",
                                values="macro_f1", aggfunc="mean").round(4)
        print(f"\n=== D5 {temel}: satır = EĞİTİM sürümü, sütun = TEST sürümü (makro-F1) ===")
        print(tablo.to_string())

    print(f"\nKaydedildi: {SONUCLAR}")


if __name__ == "__main__":
    main()
