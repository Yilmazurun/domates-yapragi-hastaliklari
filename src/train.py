"""Tek bir deneyi eğitir. Test kümesine DOKUNMAZ (sadece train + val).
Örnekler (proje kökünden):
  python src/train.py --model cnn --tohum 42
  python src/train.py --model resnet18 --dondurma layer4 --tohum 42
  python src/train.py --model cnn --hizli        # 1 dakikalık uçtan uca deneme
Canlı grafikler:  tensorboard --logdir runs   ->  tarayıcıda http://localhost:6006
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows'taki "OMP: Error #15" için; torch'tan ÖNCE

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                  # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import loader_olustur, normalizasyon_degerleri, transform_olustur
from metrics import metrikleri_hesapla
from models import SINIF_SAYISI, model_olustur, parametre_say

KOK = Path(__file__).resolve().parents[1]
RUNS = KOK / "runs"
SONUCLAR = KOK / "results"


# =============================================================================
# argumanlari_al  ->  KOMUT SATIRI AYARLARI
#   Hangi model, hangi sürüm, hangi tohum, artırma/ağırlık açık mı vb.
#   D1-D5 deneyleri sadece bu ayarlar değiştirilerek çalıştırılır.
#   argv: None ise komut satırından okur; liste verilirse onu okur
#         (run_experiments.py klasör adını hesaplamak için böyle çağırır).
# =============================================================================
def argumanlari_al(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp", "cnn", "resnet18"], required=True)
    p.add_argument("--dondurma", choices=["fc", "layer4", "yok"], default="yok")
    p.add_argument("--surum", choices=["color", "segmented"], default="color")
    p.add_argument("--tohum", type=int, default=42)
    p.add_argument("--epoch", type=int, default=60, help="üst sınır; erken durdurma var")
    # Erken durdurma şimdilik KAPALI (0): eğitim hızlı, bütün epoch'lar çalışsın.
    # Kapalıyken de best.pt en iyi val makro-F1'deki modeli tutar; fazladan epoch
    # sonucu bozmaz, sadece süre ekler. Açmak için ör. --sabir 8
    p.add_argument("--sabir", type=int, default=0,
                   help="kaç epoch iyileşmezse dursun (0 = erken durdurma kapalı)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="boş bırakılırsa modele göre seçilir")
    p.add_argument("--artirmasiz", action="store_true", help="D3: veri artırmayı kapat")
    p.add_argument("--sinif-agirlikli", action="store_true", help="D4: sınıf ağırlıklı kayıp")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--hizli", action="store_true", help="2 epoch x 5 batch: sadece kod testi")
    return p.parse_args(argv)


# =============================================================================
# tohum_ayarla  ->  TEKRARLANABİLİRLİK
#   Python, NumPy, PyTorch (CPU+GPU) rastgele üreteçlerini aynı tohumla başlatır.
#   cudnn.deterministic: GPU'nun her seferinde aynı algoritmayı seçmesini sağlar.
# =============================================================================
def tohum_ayarla(tohum):
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# =============================================================================
# calistirma_adi  ->  KLASÖR ADI   ör. "cnn_color_s42", "resnet18-layer4_color_s123"
# =============================================================================
def calistirma_adi(a):
    ad = a.model + (f"-{a.dondurma}" if a.model == "resnet18" else "")
    ad += f"_{a.surum}"
    ad += "_artirmasiz" if a.artirmasiz else ""
    ad += "_agirlikli" if a.sinif_agirlikli else ""
    ad += f"_s{a.tohum}"
    ad += "_hizli" if a.hizli else ""
    return ad


# =============================================================================
# sinif_agirliklari  ->  D4 İÇİN: AZ ÖRNEKLİ SINIFA BÜYÜK AĞIRLIK
#   w_c = N / (K * n_c)   (N: toplam örnek, K: sınıf sayısı, n_c: o sınıfın örneği)
#   Mozaik (262) ~4.9, YLCV (3751) ~0.34. Mozaik'te hata yapmak ~14 kat "pahalı".
# =============================================================================
def sinif_agirliklari(etiketler):
    sayim = np.bincount(etiketler, minlength=SINIF_SAYISI)
    w = len(etiketler) / (SINIF_SAYISI * sayim)
    return torch.tensor(w, dtype=torch.float32)


# =============================================================================
# bir_epoch  ->  VERİNİN ÜZERİNDEN BİR KEZ GEÇ
#   optimizer verilirse EĞİTİM: model.train(), gradyan hesapla, ağırlıkları güncelle.
#   optimizer None ise DEĞERLENDİRME: model.eval(), gradyan YOK, güncelleme YOK.
#   Dönüş: {"kayip", "macro_f1", "balanced_acc", "accuracy"}
# =============================================================================
def bir_epoch(model, loader, kriter, cihaz, optimizer=None, max_batch=None, aciklama=""):
    egitim = optimizer is not None
    model.train(egitim)              # False -> eval modu: Dropout kapalı, BN sabit istatistik
    toplam_kayip, n = 0.0, 0
    gercek, tahmin = [], []

    with torch.set_grad_enabled(egitim):     # değerlendirmede no_grad ile aynı şey
        cubuk = tqdm(loader, desc=aciklama, leave=False, ncols=100)
        for i, (x, y) in enumerate(cubuk):
            if max_batch and i >= max_batch:
                break
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            logit = model(x)
            kayip = kriter(logit, y)

            if egitim:
                optimizer.zero_grad()    # önceki batch'in gradyanlarını sil
                kayip.backward()         # geri yayılım: her parametrenin gradyanı
                optimizer.step()         # ağırlıkları güncelle

            toplam_kayip += kayip.item() * len(y)
            n += len(y)
            gercek.append(y.cpu())
            tahmin.append(logit.argmax(dim=1).cpu())   # en yüksek logit = tahmin edilen sınıf
            cubuk.set_postfix(kayip=f"{toplam_kayip / n:.3f}")

    sonuc = metrikleri_hesapla(torch.cat(gercek).numpy(), torch.cat(tahmin).numpy())
    sonuc["kayip"] = toplam_kayip / n
    return sonuc


# =============================================================================
# egrileri_ciz  ->  RAPOR İÇİN GRAFİK: kayıp ve makro-F1, train vs val
# =============================================================================
def egrileri_ciz(gecmis, yol, baslik):
    ep = [g["epoch"] for g in gecmis]
    fig, eksenler = plt.subplots(1, 2, figsize=(11, 4))
    for ax, anahtar, ad in ((eksenler[0], "kayip", "Kayıp"), (eksenler[1], "macro_f1", "Makro-F1")):
        ax.plot(ep, [g[f"train_{anahtar}"] for g in gecmis], label="train")
        ax.plot(ep, [g[f"val_{anahtar}"] for g in gecmis], label="val")
        ax.set_title(ad)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(baslik)
    fig.tight_layout()
    fig.savefig(yol, dpi=120)
    plt.close(fig)


# =============================================================================
# ozete_ekle  ->  results/egitim_ozeti.csv'ye BU ÇALIŞTIRMANIN SATIRINI EKLE
#   Bütün deneyler tek tabloda birikir; rapor tablosu buradan çıkar.
# =============================================================================
def ozete_ekle(satir):
    SONUCLAR.mkdir(exist_ok=True)
    yol = SONUCLAR / "egitim_ozeti.csv"
    yeni = not yol.exists()
    with open(yol, "a", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satir.keys()))
        if yeni:
            yazici.writeheader()
        yazici.writerow(satir)


# =============================================================================
# main  ->  BİR DENEYİN TAMAMI
#   1) Ayarlar, tohum, klasör     2) Model     3) Veri (transform + loader)
#   4) Kayıp, optimizer, lr planlayıcı         5) Akıl sağlığı kontrolü (ilk kayıp)
#   6) Epoch döngüsü: eğit -> doğrula -> kaydet -> erken durdurma kontrolü
#   7) Sonuç dosyaları: gecmis.csv, egriler.png, egitim_ozeti.csv
# =============================================================================
def main():
    # ---- 1) Ayarlar
    a = argumanlari_al()
    tohum_ayarla(a.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ad = calistirma_adi(a)
    klasor = RUNS / ad
    klasor.mkdir(parents=True, exist_ok=True)

    # ---- 2) Model
    model, girdi_boyutu, imagenet = model_olustur(a.model, a.dondurma)
    model = model.to(cihaz)
    toplam, egitilebilir = parametre_say(model)
    # Önceden eğitilmiş katmanları eğitirken küçük lr: ImageNet bilgisini bozmamak için
    lr = a.lr or (1e-4 if a.model == "resnet18" and a.dondurma != "fc" else 1e-3)

    # ---- 3) Veri  (artırma SADECE train'de)
    mean, std = normalizasyon_degerleri(a.surum, imagenet)
    train_tf = transform_olustur(mean, std, girdi_boyutu, artir=not a.artirmasiz)
    val_tf = transform_olustur(mean, std, girdi_boyutu, artir=False)
    train_loader = loader_olustur(a.surum, "train", train_tf, a.batch, karistir=True,
                                  num_workers=a.workers, tohum=a.tohum)
    val_loader = loader_olustur(a.surum, "val", val_tf, a.batch, karistir=False,
                                num_workers=a.workers, tohum=a.tohum)

    # ---- 4) Kayıp, optimizer, lr planlayıcı
    agirlik = sinif_agirliklari(train_loader.dataset.etiketler).to(cihaz) if a.sinif_agirlikli else None
    kriter = nn.CrossEntropyLoss(weight=agirlik)
    # Optimizere SADECE eğitilecek parametreler veriliyor (donuk katmanlar dışarıda)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=lr, weight_decay=1e-4)
    # val makro-F1 3 epoch iyileşmezse lr'yi yarıya indir
    planlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                            factor=0.5, patience=3)

    ayarlar = {**vars(a), "ad": ad, "lr": lr, "girdi_boyutu": girdi_boyutu,
               "mean": list(mean), "std": list(std),
               "parametre": toplam, "egitilebilir": egitilebilir,
               "cihaz": torch.cuda.get_device_name(0) if cihaz.type == "cuda" else "cpu"}
    (klasor / "ayarlar.json").write_text(json.dumps(ayarlar, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(f"\n=== {ad} ===")
    print(f"cihaz: {ayarlar['cihaz']} | parametre: {toplam:,} (eğitilebilir {egitilebilir:,}) | "
          f"lr: {lr} | train: {len(train_loader.dataset)} val: {len(val_loader.dataset)}")

    # ---- 5) Akıl sağlığı: eğitilmemiş model rastgele tahmin eder -> kayıp ≈ log(10) ≈ 2.30
    model.eval()
    with torch.no_grad():
        x, y = next(iter(train_loader))
        ilk_kayip = nn.functional.cross_entropy(model(x.to(cihaz)), y.to(cihaz)).item()
    print(f"Başlangıç kaybı: {ilk_kayip:.3f}  (beklenen ≈ {math.log(SINIF_SAYISI):.2f})\n")

    # ---- 6) Epoch döngüsü
    yazici = SummaryWriter(klasor / "tb")
    max_batch = 5 if a.hizli else None
    epoch_sayisi = 2 if a.hizli else a.epoch
    gecmis = []
    en_iyi_f1, en_iyi_epoch, en_iyi_val, kotu = -1.0, 0, None, 0
    baslangic = time.time()

    for epoch in range(1, epoch_sayisi + 1):
        t0 = time.time()
        tr = bir_epoch(model, train_loader, kriter, cihaz, optimizer, max_batch, f"ep {epoch} train")
        va = bir_epoch(model, val_loader, kriter, cihaz, None, max_batch, f"ep {epoch} val  ")

        if not math.isfinite(tr["kayip"]):
            print("Kayıp NaN/sonsuz oldu -> eğitim durduruldu (lr çok yüksek olabilir).")
            break

        planlayici.step(va["macro_f1"])
        lr_simdi = optimizer.param_groups[0]["lr"]

        # kayıt: geçmiş + TensorBoard
        satir = {"epoch": epoch, "lr": lr_simdi, "sure_sn": round(time.time() - t0, 1)}
        satir.update({f"train_{k}": round(v, 5) for k, v in tr.items()})
        satir.update({f"val_{k}": round(v, 5) for k, v in va.items()})
        gecmis.append(satir)
        for k in ("kayip", "macro_f1", "balanced_acc", "accuracy"):
            yazici.add_scalars(k, {"train": tr[k], "val": va[k]}, epoch)
        yazici.add_scalar("lr", lr_simdi, epoch)

        # en iyi model: val makro-F1'e göre (doğruluğa göre DEĞİL)
        iyilesti = va["macro_f1"] > en_iyi_f1
        if iyilesti:
            en_iyi_f1, en_iyi_epoch, en_iyi_val, kotu = va["macro_f1"], epoch, va, 0
            torch.save({"model": model.state_dict(), "ayarlar": ayarlar,
                        "epoch": epoch, "val": va}, klasor / "best.pt")
        else:
            kotu += 1

        sinir = f"/{a.sabir}" if a.sabir else ""
        durum = "★ en iyi" if iyilesti else f"iyileşme yok {kotu}{sinir}"
        print(f"ep {epoch:2d}/{epoch_sayisi} | train kayıp {tr['kayip']:.3f} F1 {tr['macro_f1']:.3f} | "
              f"val kayıp {va['kayip']:.3f} F1 {va['macro_f1']:.3f} dengeli {va['balanced_acc']:.3f} | "
              f"lr {lr_simdi:.0e} | {satir['sure_sn']:.0f}s | {durum}")

        if a.sabir and kotu >= a.sabir:          # sabir=0 ise bu kontrol atlanır
            print(f"\nErken durdurma: val makro-F1 {a.sabir} epoch boyunca iyileşmedi.")
            break

        # "Model hiç öğrenmiyor" kontrolü: 10 sınıfta rastgele tahminin makro-F1'i ~0.10.
        # Çalışan bir model 1. epoch'ta bile 0.5'i geçer. 5 epoch sonra hâlâ 0.20'nin
        # altındaysa bu yavaş öğrenme değil bir HATADIR (yanlış etiket, çok yüksek lr vb.).
        # Yukarıdaki sabır kuralı bunu yakalamaz: F1 her epoch 0.001 artsa bile
        # "iyileşti" sayılır ve 60 epoch boşa döner.
        if not a.hizli and epoch >= 5 and en_iyi_f1 < 0.20:
            print(f"\nModel öğrenmiyor: 5 epoch sonra en iyi val F1 {en_iyi_f1:.3f} -> "
                  f"durduruldu. lr'yi ya da veriyi kontrol et.")
            break

    yazici.close()

    # ---- 7) Sonuç dosyaları
    with open(klasor / "gecmis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gecmis[0].keys()))
        w.writeheader()
        w.writerows(gecmis)
    egrileri_ciz(gecmis, klasor / "egriler.png", ad)

    sure_dk = (time.time() - baslangic) / 60
    print(f"\nEn iyi val makro-F1: {en_iyi_f1:.4f} (epoch {en_iyi_epoch}) | süre {sure_dk:.1f} dk")
    print(f"Kaydedildi: {klasor}")

    if not a.hizli:      # deneme çalıştırmaları rapor tablosunu kirletmesin
        ozete_ekle({
            "ad": ad, "model": a.model,
            "dondurma": a.dondurma if a.model == "resnet18" else "-",
            "surum": a.surum, "artirma": not a.artirmasiz,
            "sinif_agirlikli": a.sinif_agirlikli, "tohum": a.tohum,
            "en_iyi_epoch": en_iyi_epoch, "toplam_epoch": len(gecmis),
            "val_macro_f1": round(en_iyi_val["macro_f1"], 4),
            "val_balanced_acc": round(en_iyi_val["balanced_acc"], 4),
            "val_accuracy": round(en_iyi_val["accuracy"], 4),
            "sure_dk": round(sure_dk, 1),
        })


if __name__ == "__main__":
    main()