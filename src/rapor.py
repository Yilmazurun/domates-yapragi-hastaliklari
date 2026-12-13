"""Rapora girecek figürleri, tabloları ve ek kontrolleri TEK yerden üretir.

Neden ayrı bir dosya?
  evaluate.py ve gradcam.py ölçümleri yapıp CSV'ye yazar. Bu dosya o CSV'leri (ve her
  çalıştırmanın gecmis.csv eğrisini) okuyup raporda doğrudan kullanılacak hale getirir.
  runs/ klasörü git'e girmediği için rapor figürlerinin results/rapor/ altında olması gerekir.
  Yeni bir eğitim YAPMAZ; sadece sızıntı kontrolü için kayıtlı modellerle tahmin alır.

Girdi : results/test_*.csv, results/gradcam/*.csv, runs/<ad>/gecmis.csv, runs/<ad>/best.pt
Çıktı (results/rapor/ altında):
  tablolar.md                 raporun bütün tabloları (Markdown, Word'e kopyalanabilir)
  egriler_d1d2.png            val makro-F1 - epoch (D1/D2 yapılandırmaları, tohum 42)
  d3_artirma_egrileri.png     artırmalı / artırmasız CNN: eğitim ve doğrulama eğrileri
  model_karsilastirma.png     test makro-F1 (ortalama ± std) çubuk grafiği
  d5_capraz_test.png          D5 2x2 tablosunun ısı haritası (CNN ve ResNet)
  gradcam_oran.png            yaprak içi Grad-CAM enerji oranı, şans düzeyi çizgisiyle
  sizinti_kontrolu.csv        yaprak kaydı OLAN / OLMAYAN test görüntülerinde doğruluk
  ortam.txt                   kütüphane sürümleri ve donanım (öneride taahhüt edildi)
Kullanım (proje kökünden):  python src/rapor.py      (~1-2 dk)
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows "OMP: Error #15"; torch'tan ÖNCE

import csv
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision

from evaluate import SINIF_KISA, modeli_yukle, tahmin_et

KOK = Path(__file__).resolve().parents[1]
RUNS = KOK / "runs"
SONUC = KOK / "results"
CIKTI = SONUC / "rapor"
TOHUMLAR = (42, 123, 2026)

# Renkler: sabit sırayla atanan kategorik palet (renk körlüğü için doğrulanmış sıra).
# Aynı yapılandırma her figürde aynı rengi taşır.
RENK = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
YAZI, IKINCIL, IZGARA = "#222222", "#666666", "#e5e5e5"

# Rapordaki okunur adlar (yapılandırma kodu -> Türkçe ad)
AD = {
    "cogunluk": "Çoğunluk sınıfı",
    "mlp_color": "MLP",
    "cnn_color": "Sıfırdan CNN",
    "resnet18-fc_color": "ResNet-18 (sadece fc)",
    "resnet18-layer4_color": "ResNet-18 (layer4 + fc)",
    "resnet18-yok_color": "ResNet-18 (tüm ağ)",
    "cnn_color_artirmasiz": "CNN, artırmasız (D3)",
    "cnn_color_agirlikli": "CNN, sınıf ağırlıklı (D4)",
    "cnn_segmented": "CNN, segmente eğitim (D5)",
    "resnet18-yok_segmented": "ResNet-18 tüm ağ, segmente eğitim (D5)",
}
D1D2 = ["mlp_color", "cnn_color", "resnet18-fc_color", "resnet18-layer4_color", "resnet18-yok_color"]


# =============================================================================
# eksen_sade  ->  BÜTÜN GRAFİKLERDE AYNI SADE GÖRÜNÜM
#   Üst/sağ çerçeve yok, ızgara açık gri ve verinin arkasında, yazılar koyu gri.
# =============================================================================
def eksen_sade(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(IKINCIL)
    ax.tick_params(colors=IKINCIL, labelsize=8)
    ax.grid(color=IZGARA, linewidth=0.8)
    ax.set_axisbelow(True)


# =============================================================================
# md_tablo  ->  DataFrame'i MARKDOWN TABLOSUNA ÇEVİR (ek kütüphane gerekmesin diye elle)
#   Girdi : DataFrame  ->  Çıktı : "| a | b |\n|---|---|\n| 1 | 2 |"
# =============================================================================
def md_tablo(df):
    satirlar = ["| " + " | ".join(map(str, df.columns)) + " |",
                "|" + "---|" * len(df.columns)]
    satirlar += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(satirlar)


def ort_std(m, s):
    """0.97551, 0.0029 -> '0.976 ± 0.003' ; std yoksa sadece ortalama."""
    return f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}"


# =============================================================================
# gecmis_oku  ->  BİR ÇALIŞTIRMANIN EPOCH EPOCH EĞRİSİ (runs/<ad>/gecmis.csv)
# =============================================================================
def gecmis_oku(ad):
    return pd.read_csv(RUNS / ad / "gecmis.csv")


# =============================================================================
# egriler_d1d2  ->  VAL MAKRO-F1 / EPOCH, 5 YAPILANDIRMA (tohum 42)
#   Ne gösterir: hangi model ne kadar hızlı ve nereye kadar öğreniyor; LR düşüşlerinden
#   sonraki sıçramalar; fc-only ResNet'in erken tavan yapması.
#   Not: cnn_color_s42 erken durdurma kapatılmadan ÖNCE eğitildi (47. epoch'ta durdu).
# =============================================================================
def egriler_d1d2():
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, yap in enumerate(D1D2):
        g = gecmis_oku(f"{yap}_s42")
        ax.plot(g.epoch, g.val_macro_f1, color=RENK[i], linewidth=2, label=AD[yap])
    ax.set_xlim(0, 61)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Epoch", color=YAZI)
    ax.set_ylabel("Doğrulama makro-F1", color=YAZI)
    ax.set_title("D1/D2 — doğrulama eğrileri (tohum 42)", color=YAZI, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    eksen_sade(ax)
    fig.tight_layout()
    fig.savefig(CIKTI / "egriler_d1d2.png", dpi=150)
    plt.close(fig)


# =============================================================================
# d3_artirma_egrileri  ->  ARTIRMALI vs ARTIRMASIZ CNN: EĞİTİM ve DOĞRULAMA EĞRİLERİ
#   İki küçük grafik (aynı y ekseni). Eğitim-doğrulama arasındaki açıklık = aşırı öğrenme.
#   Artırmasızda eğitim eğrisi ~1.0'a yapışır; artırmalıda eğitim F1'i doğrulamanın ALTINDA
#   kalır (artırılmış görüntüler daha zor + dropout sadece eğitimde açık).
# =============================================================================
def d3_artirma_egrileri():
    fig, eksenler = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, (ad, baslik) in zip(eksenler, [("cnn_color_s42", "Artırmalı (varsayılan)"),
                                            ("cnn_color_artirmasiz_s42", "Artırmasız (D3)")]):
        g = gecmis_oku(ad)
        ax.plot(g.epoch, g.train_macro_f1, color=RENK[0], linewidth=2, label="Eğitim")
        ax.plot(g.epoch, g.val_macro_f1, color=RENK[1], linewidth=2, label="Doğrulama")
        ax.set_title(baslik, color=YAZI, fontsize=9, loc="left")
        ax.set_xlabel("Epoch", color=YAZI)
        ax.set_ylim(0.5, 1.005)
        eksen_sade(ax)
    eksenler[0].set_ylabel("Makro-F1", color=YAZI)
    eksenler[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("D3 — veri artırmanın eğitim/doğrulama eğrilerine etkisi (CNN, tohum 42)",
                 color=YAZI, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CIKTI / "d3_artirma_egrileri.png", dpi=150)
    plt.close(fig)


# =============================================================================
# model_karsilastirma  ->  TEST MAKRO-F1, ORTALAMA ± STD (yatay çubuk)
#   Tek ölçü, tek renk: renk burada kimlik taşımıyor, sıralama ve uzunluk konuşuyor.
#   Hata çubuğu = 3 tohum standart sapması.
# =============================================================================
def model_karsilastirma(ozet):
    sira = ["cogunluk"] + D1D2 + ["cnn_color_artirmasiz", "cnn_color_agirlikli"]
    d = ozet[(ozet.test_surum == ozet.egitim_surum)].set_index("yapilandirma").loc[sira]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.macro_f1_mean, xerr=d.macro_f1_std.fillna(0), color=RENK[0], height=0.6,
            error_kw={"ecolor": YAZI, "elinewidth": 1, "capsize": 2})
    for yi, m in zip(y, d.macro_f1_mean):
        ax.text(m + 0.01, yi, f"{m:.3f}", va="center", fontsize=8, color=YAZI)
    ax.set_yticks(y, [AD[k] for k in d.index], fontsize=8, color=YAZI)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Test makro-F1 (3 tohum ortalaması ± std)", color=YAZI)
    ax.set_title("Modellerin renkli test kümesinde karşılaştırması", color=YAZI, fontsize=10, loc="left")
    eksen_sade(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(CIKTI / "model_karsilastirma.png", dpi=150)
    plt.close(fig)


# =============================================================================
# d5_capraz_test  ->  2x2 TABLONUN ISI HARİTASI (satır: eğitim, sütun: test)
#   Tek tonlu (mavi) sıralı renk: değer büyüdükçe koyulaşır. Her hücrede sayı yazılı,
#   yani renk tek başına bilgi taşımıyor.
# =============================================================================
def d5_capraz_test(ozet):
    fig, eksenler = plt.subplots(1, 2, figsize=(7.5, 3.3))
    etiket = {"color": "Renkli", "segmented": "Segmente"}
    for ax, (onek, baslik) in zip(eksenler, [("cnn", "Sıfırdan CNN"), ("resnet18-yok", "ResNet-18 (tüm ağ)")]):
        m = np.zeros((2, 2)); s = np.zeros((2, 2))
        for i, e in enumerate(("color", "segmented")):
            for j, t in enumerate(("color", "segmented")):
                r = ozet[(ozet.yapilandirma == f"{onek}_{e}") & (ozet.test_surum == t)].iloc[0]
                m[i, j], s[i, j] = r.macro_f1_mean, r.macro_f1_std
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:.3f}\n± {s[i, j]:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > 0.6 else YAZI)
        ax.set_xticks([0, 1], [f"Test: {etiket[k]}" for k in ("color", "segmented")], fontsize=8)
        ax.set_yticks([0, 1], [f"Eğitim:\n{etiket[k]}" for k in ("color", "segmented")], fontsize=8)
        ax.set_title(baslik, color=YAZI, fontsize=9)
        for k in ax.spines.values():
            k.set_visible(False)
    fig.suptitle("D5 — arka plan deneyi: test makro-F1 (3 tohum)", color=YAZI, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CIKTI / "d5_capraz_test.png", dpi=150)
    plt.close(fig)


# =============================================================================
# gradcam_oran  ->  YAPRAK İÇİ ENERJİ ORANI (iki seri: renkli girdi / segmente girdi)
#   Kesikli çizgi = şans düzeyi (yaprağın ortalama alan oranı). Çizginin üstü: yaprağa
#   şanstan fazla bakıyor; altı: arka plana şanstan fazla bakıyor.
# =============================================================================
def gradcam_oran():
    g = pd.read_csv(SONUC / "gradcam" / "gradcam_ozet.csv")
    alan = pd.read_csv(SONUC / "gradcam" / "gradcam_sonuclari.csv").alan_orani.iloc[0]
    g["etiket"] = g.yapilandirma.map({"cnn_color": "CNN\nrenkli eğitim", "cnn_segmented": "CNN\nsegmente eğitim",
                                      "resnet18-yok_color": "ResNet\nrenkli eğitim",
                                      "resnet18-yok_segmented": "ResNet\nsegmente eğitim"}) \
        + "\n[" + g.katman + "]"
    etiketler = list(dict.fromkeys(g.etiket))
    x = np.arange(len(etiketler)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for k, (surum, ad) in enumerate((("color", "Renkli test girdisi"), ("segmented", "Segmente test girdisi"))):
        d = g[g.test_surum == surum].set_index("etiket").loc[etiketler]
        ax.bar(x + (k - 0.5) * (w + 0.02), d.enerji_orani_mean, w, yerr=d.enerji_orani_std,
               color=RENK[k], label=ad, error_kw={"ecolor": YAZI, "elinewidth": 1, "capsize": 2})
    ax.axhline(alan, color=YAZI, linestyle="--", linewidth=1,
               label=f"Şans düzeyi = ortalama yaprak alanı ({alan:.2f})")
    ax.set_xticks(x, etiketler, fontsize=7.5, color=YAZI)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Yaprak içi Grad-CAM oranı", color=YAZI)
    ax.set_title("Grad-CAM ısısının yaprak maskesi içinde kalan oranı (test, 3 tohum ort. ± std)",
                 color=YAZI, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    eksen_sade(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(CIKTI / "gradcam_oran.png", dpi=150)
    plt.close(fig)


# =============================================================================
# sizinti_kontrolu  ->  YAPRAK KAYDI OLMAYAN GÖRÜNTÜLER SIZINTI YARATIYOR MU?
#   Sorun: leaf-map'te kaydı olmayan görüntülerin (~%29) her biri ayrı grup sayıldı.
#   Eğer bunların arasında aynı yaprağın fotoğrafları varsa, eğitim ve testte aynı yaprak
#   bulunabilir (sızıntı) -> bu görüntülerde doğruluk YAPAY OLARAK yüksek çıkar.
#   Kontrol: kaydı olan ve olmayan test görüntülerinin doğruluğunu, İKİSİNİ DE içeren
#   sınıflarda ayrı ayrı karşılaştır. Kaydı olmayanlarda belirgin yüksek doğruluk =
#   sızıntı şüphesi; benzer doğruluk = sızıntı etkisi ölçülebilir düzeyde değil.
#   (Mozaik tamamen kayıtsız olduğu için karşılaştırmaya giremez.)
# =============================================================================
def sizinti_kontrolu(cihaz):
    with open(KOK / "data" / "splits.csv", newline="", encoding="utf-8") as f:
        test = [r for r in csv.DictReader(f) if r["split"] == "test"]
    kayitsiz = np.array(["::img::" in r["group"] for r in test])
    etiket = np.array([int(r["label"]) for r in test])
    karma = [c for c in range(10) if kayitsiz[etiket == c].any() and (~kayitsiz[etiket == c]).any()]

    satirlar = []
    for yap in ("cnn_color", "resnet18-yok_color"):
        for tohum in TOHUMLAR:
            model, ayarlar = modeli_yukle(RUNS / f"{yap}_s{tohum}", cihaz)
            y, t = tahmin_et(model, "color", "test", ayarlar, cihaz, 64)
            assert (y == etiket).all()   # splits.csv sırası = Dataset sırası
            dogru = y == t
            for c in karma + ["toplam"]:
                s = np.isin(etiket, karma) if c == "toplam" else etiket == c
                satirlar.append({"yapilandirma": yap, "tohum": tohum,
                                 "sinif": "Karma sınıflar toplamı" if c == "toplam" else SINIF_KISA[c],
                                 "n_kayitli": int((s & ~kayitsiz).sum()), "n_kayitsiz": int((s & kayitsiz).sum()),
                                 "dogruluk_kayitli": dogru[s & ~kayitsiz].mean(),
                                 "dogruluk_kayitsiz": dogru[s & kayitsiz].mean()})
            del model
    df = (pd.DataFrame(satirlar).groupby(["yapilandirma", "sinif"], sort=False)
            .agg(n_kayitli=("n_kayitli", "first"), n_kayitsiz=("n_kayitsiz", "first"),
                 dogruluk_kayitli=("dogruluk_kayitli", "mean"), dogruluk_kayitsiz=("dogruluk_kayitsiz", "mean"))
            .round(4).reset_index())
    df["fark"] = (df.dogruluk_kayitsiz - df.dogruluk_kayitli).round(4)
    df.to_csv(CIKTI / "sizinti_kontrolu.csv", index=False)
    return df, kayitsiz.mean()


# =============================================================================
# ortam_bilgisi  ->  KÜTÜPHANE SÜRÜMLERİ VE DONANIM (tekrarlanabilirlik için)
# =============================================================================
def ortam_bilgisi():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "yok"
    metin = (f"Python {platform.python_version()} | {platform.system()} {platform.release()}\n"
             f"torch {torch.__version__} (CUDA {torch.version.cuda}) | torchvision {torchvision.__version__}\n"
             f"scikit-learn {sklearn.__version__} | numpy {np.__version__} | pandas {pd.__version__}\n"
             f"GPU: {gpu}\n")
    (CIKTI / "ortam.txt").write_text(metin, encoding="utf-8")
    return metin


# =============================================================================
# tablolar_md  ->  RAPORUN BÜTÜN TABLOLARI TEK MARKDOWN DOSYASINDA
#   T1 ana karşılaştırma, T2 D3/D4 (Mozaik F1 dahil), T3 D5 2x2, T4 sınıf başına F1,
#   T5 Grad-CAM, T6 sızıntı kontrolü, T7 başarı ölçütleri, ortam bilgisi.
# =============================================================================
def tablolar_md(ozet, sinif_f1, test_n, sizinti, kayitsiz_oran, ortam):
    kendi = ozet[ozet.test_surum == ozet.egitim_surum].set_index("yapilandirma")
    bolum = ["# Rapor tabloları (otomatik üretildi: `python src/rapor.py`)\n",
             "Bütün değerler TEST kümesinden; 3 tohumun (42, 123, 2026) ortalaması ± standart sapma.\n"]

    # T1
    sira = ["cogunluk"] + D1D2
    t1 = pd.DataFrame([{"Model": AD[k], "Makro-F1": ort_std(kendi.loc[k, "macro_f1_mean"], kendi.loc[k, "macro_f1_std"]),
                        "Dengeli doğruluk": ort_std(kendi.loc[k, "balanced_acc_mean"], kendi.loc[k, "balanced_acc_std"]),
                        "Doğruluk": ort_std(kendi.loc[k, "accuracy_mean"], kendi.loc[k, "accuracy_std"])}
                       for k in sira])
    bolum += ["## T1. D1/D2 — model karşılaştırması (renkli eğitim, renkli test)\n", md_tablo(t1), ""]

    # T2: D3 / D4 -> makro-F1, en zayıf sınıf, Mozaik F1, eğitim-doğrulama farkı (en iyi epoch)
    def tv_fark(yap):
        farklar = []
        for t in TOHUMLAR:
            g = gecmis_oku(f"{yap}_s{t}")
            en = g.loc[g.val_macro_f1.idxmax()]
            farklar.append(en.train_macro_f1 - en.val_macro_f1)
        return np.mean(farklar)
    t2 = []
    for yap in ("cnn_color", "cnn_color_artirmasiz", "cnn_color_agirlikli"):
        f1 = sinif_f1.set_index("yapilandirma").loc[yap]
        t2.append({"Yapılandırma": AD[yap],
                   "Makro-F1": ort_std(kendi.loc[yap, "macro_f1_mean"], kendi.loc[yap, "macro_f1_std"]),
                   "Mozaik F1": f"{f1['Mozaik']:.3f}",
                   "En zayıf sınıf": f"{f1.idxmin()} ({f1.min():.3f})",
                   "Eğitim − doğrulama F1 (en iyi epoch)": f"{tv_fark(yap):+.3f}"})
    bolum += ["## T2. D3 (veri artırma) ve D4 (sınıf ağırlığı) — sıfırdan CNN\n", md_tablo(pd.DataFrame(t2)),
              "\nEğitim − doğrulama farkı negatifse eğitim F1'i doğrulamanın altında demektir "
              "(artırma + dropout eğitimi zorlaştırır).", ""]

    # T3: D5
    t3 = []
    for onek, ad in (("cnn", "Sıfırdan CNN"), ("resnet18-yok", "ResNet-18 (tüm ağ)")):
        for e in ("color", "segmented"):
            r = {t: ozet[(ozet.yapilandirma == f"{onek}_{e}") & (ozet.test_surum == t)].iloc[0] for t in ("color", "segmented")}
            t3.append({"Model": ad, "Eğitim": "Renkli" if e == "color" else "Segmente",
                       "Test: renkli": ort_std(r["color"].macro_f1_mean, r["color"].macro_f1_std),
                       "Test: segmente": ort_std(r["segmented"].macro_f1_mean, r["segmented"].macro_f1_std)})
    bolum += ["## T3. D5 — arka plan deneyi (2×2), makro-F1\n", md_tablo(pd.DataFrame(t3)), ""]

    # T3b: tüm renkli-eğitimli modellerin segmente testteki düşüşü
    t3b = []
    for yap in D1D2 + ["cnn_color_artirmasiz", "cnn_color_agirlikli"]:
        a = ozet[(ozet.yapilandirma == yap) & (ozet.test_surum == "color")].macro_f1_mean.iloc[0]
        b = ozet[(ozet.yapilandirma == yap) & (ozet.test_surum == "segmented")].macro_f1_mean.iloc[0]
        t3b.append({"Model (renkli eğitim)": AD[yap], "Renkli test": f"{a:.3f}", "Segmente test": f"{b:.3f}",
                    "Düşüş": f"{a - b:.3f}"})
    bolum += ["## T3b. Renkliyle eğitilen bütün modellerin arka plansız testteki düşüşü\n",
              md_tablo(pd.DataFrame(t3b)), ""]

    # T4: sınıf başına F1
    t4 = sinif_f1.set_index("yapilandirma").loc[["mlp_color", "cnn_color", "resnet18-yok_color",
                                                  "cnn_segmented", "resnet18-yok_segmented"]].T
    t4.columns = [AD[k] for k in t4.columns]
    t4 = t4.round(3).reset_index().rename(columns={"index": "Sınıf"})
    t4.insert(1, "Test n", test_n)
    bolum += ["## T4. Sınıf başına F1 (test, kendi sürümünde, 3 tohum ort.)\n", md_tablo(t4), ""]

    # T5: Grad-CAM
    g = pd.read_csv(SONUC / "gradcam" / "gradcam_ozet.csv")
    alan = pd.read_csv(SONUC / "gradcam" / "gradcam_sonuclari.csv").alan_orani.iloc[0]
    t5 = pd.DataFrame([{"Model": AD[r.yapilandirma], "Katman": r.katman,
                        "Test girdisi": "Renkli" if r.test_surum == "color" else "Segmente",
                        "Yaprak içi oran": ort_std(r.enerji_orani_mean, r.enerji_orani_std),
                        "Odak katsayısı": f"{r.odak_katsayisi_mean:.2f}",
                        "Oran (doğru tahmin)": f"{r.enerji_orani_dogru_mean:.3f}",
                        "Oran (yanlış tahmin)": f"{r.enerji_orani_yanlis_mean:.3f}"} for r in g.itertuples()])
    bolum += [f"## T5. Grad-CAM — ısının yaprak maskesi içinde kalan oranı (şans düzeyi = {alan:.3f})\n",
              md_tablo(t5),
              "\nOdak katsayısı = oran / yaprak alanı; 1'den büyükse model yaprağa şanstan fazla bakıyor. "
              "ResNet layer4 haritası 128 piksel girdide 4×4 olduğundan ayırt edici değil; layer3 (8×8) "
              "duyarlılık analizi olarak eklendi.", ""]

    # T6: sızıntı
    t6 = sizinti.copy()
    t6["yapilandirma"] = t6.yapilandirma.map(AD)
    t6.columns = ["Model", "Sınıf", "n kayıtlı", "n kayıtsız", "Doğruluk (kayıtlı)", "Doğruluk (kayıtsız)", "Fark"]
    bolum += [f"## T6. Sızıntı kontrolü — yaprak kaydı olan / olmayan test görüntüleri (renkli)\n",
              f"Test görüntülerinin %{100 * kayitsiz_oran:.1f}'inin yaprak kaydı yok (her biri ayrı grup). "
              "Kayıtsızlarda doğruluk belirgin yüksek olsaydı aynı yaprağın fotoğraflarının kümeler arasında "
              "dağılmış olabileceğinden (sızıntı) şüphelenilirdi.\n", md_tablo(t6), ""]

    # T7: başarı ölçütleri
    r_res = kendi.loc["resnet18-yok_color", "macro_f1_mean"]; r_cnn = kendi.loc["cnn_color", "macro_f1_mean"]
    dusus = (ozet[(ozet.yapilandirma == "cnn_color") & (ozet.test_surum == "color")].macro_f1_mean.iloc[0]
             - ozet[(ozet.yapilandirma == "cnn_color") & (ozet.test_surum == "segmented")].macro_f1_mean.iloc[0])
    t7 = pd.DataFrame([
        {"Ölçüt (öneri B8)": "İnce ayarlı ResNet-18 makro-F1 ≥ 0.95", "Sonuç": f"{r_res:.3f}", "Durum": "sağlandı" if r_res >= .95 else "sağlanmadı"},
        {"Ölçüt (öneri B8)": "Sıfırdan CNN makro-F1 ≥ 0.90", "Sonuç": f"{r_cnn:.3f}", "Durum": "sağlandı" if r_cnn >= .90 else "sağlanmadı"},
        {"Ölçüt (öneri B8)": "Renkli→segmente düşüş > 0.05 ise arka plana dayanma işareti",
         "Sonuç": f"{dusus:.3f}", "Durum": "işaret var" if dusus > .05 else "işaret yok"},
    ])
    bolum += ["## T7. Öneride belirlenen başarı ölçütleri\n", md_tablo(t7), "",
              "## Ortam\n", "```", ortam.strip(), "```", ""]
    (CIKTI / "tablolar.md").write_text("\n".join(bolum), encoding="utf-8")


# =============================================================================
# main
# =============================================================================
def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ozet = pd.read_csv(SONUC / "test_ozet.csv")
    sinif_f1 = pd.read_csv(SONUC / "test_sinif_f1.csv")
    with open(KOK / "data" / "splits.csv", newline="", encoding="utf-8") as f:
        test_n = np.bincount([int(r["label"]) for r in csv.DictReader(f) if r["split"] == "test"], minlength=10)

    egriler_d1d2(); d3_artirma_egrileri(); model_karsilastirma(ozet); d5_capraz_test(ozet); gradcam_oran()
    print("Figürler tamam.")
    sizinti, kayitsiz_oran = sizinti_kontrolu(cihaz)
    print("\n=== Sızıntı kontrolü ===")
    print(sizinti.to_string(index=False))
    ortam = ortam_bilgisi()
    print("\n" + ortam)
    tablolar_md(ozet, sinif_f1, test_n, sizinti, kayitsiz_oran, ortam)
    print(f"Kaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
