"""Yaprak düzeyinde, sınıf bazında tabakalı %70/%15/%15 bölme -> data/splits.csv
Çalıştırma (proje kökünden):  python src/split.py
"""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "PlantVillage-Dataset"
RENKLI = VERI / "raw" / "color"
SEGMENTE = VERI / "raw" / "segmented"
LEAFMAP = VERI / "leaf_grouping" / "filtered_leafmaps"
CIKTI = KOK / "data" / "splits.csv"

TOHUM = 42
ORANLAR = (0.70, 0.15, 0.15)   # train, val, test

# =============================================================================
# kisa_ad  ->  İSİM DÜZELTME (veriye dokunmaz, sadece bir metni dönüştürür)
#   Klasördeki dosya adını, leaf-map CSV'sindeki biçime çevirir ki ikisini
#   karşılaştırabilelim. "uuid___" önekini atar; Target Spot'taki "TgS_"
#   farkını düzeltir.
#   Girdi : '38f4...___GCREC_Bact.Sp 2946.JPG'
#   Çıktı : 'GCREC_Bact.Sp 2946.JPG'
# =============================================================================
def kisa_ad(dosya_adi):
    """'uuid___Com.G_TgS_FL 0004.JPG' -> 'Com.G_FL 0004.JPG' (CSV'deki biçim)"""
    kisa = dosya_adi.split("___", 1)[-1]
    return kisa.replace("Com.G_TgS_FL", "Com.G_FL")   # Target Spot ad uyuşmazlığı


# =============================================================================
# leafmap_oku  ->  YAPRAK BİLGİSİNİ OKUMA (henüz gruplama/bölme yok)
#   Bir sınıfın leaf-map CSV'sini açar ve "hangi fotoğraf hangi yaprağa ait"
#   bilgisini sözlük olarak döndürür. CSV yoksa (Mozaik) boş sözlük döner;
#   o sınıfın bütün fotoğrafları sonra tek görüntülük grup olur.
#   Girdi : 'Tomato___Bacterial_spot'
#   Çıktı : {'GCREC_Bact.Sp 2946.JPG': '1.0', 'GCREC_Bact.Sp 2947.JPG': '1.0', ...}
# =============================================================================
def leafmap_oku(sinif):
    """{CSV'deki ad: yaprak no} sözlüğü döndürür. CSV yoksa boş sözlük."""
    yol = LEAFMAP / f"{sinif}.csv"
    if not yol.exists():          # Mozaik
        return {}
    with open(yol, newline="", encoding="utf-8") as f:
        return {s["File Name"]: s["Leaf #"] for s in csv.DictReader(f)}

# =============================================================================
# gruplari_bol  ->  BÖLME BURADA OLUYOR (tek bir sınıfın grupları için)
#   Fotoğrafları değil GRUPLARI (yaprakları) train/val/test'e dağıtır.
#   Grupları karıştırır, sırayla train'e atar; atanan fotoğraf sayısı toplamın
#   %70'ine ulaşınca val'e, %85'e ulaşınca test'e geçer.
#   Aynı yaprağın fotoğrafları asla ayrı kümelere düşmez -> sızıntı yok.
#   Girdi : {'...::leaf1.0': 2, '...::leaf42.0': 3, ...}   (grup: fotoğraf sayısı)
#   Çıktı : {'...::leaf1.0': 'train', '...::leaf42.0': 'val', ...}
# =============================================================================
def gruplari_bol(grup_boyutlari, rng):
    """grup_boyutlari: {grup: görüntü sayısı}
    Dönüş: {grup: 'train' | 'val' | 'test'}"""
    gruplar = sorted(grup_boyutlari)      # önce sırala ...
    rng.shuffle(gruplar)                  # ... sonra karıştır
    toplam = sum(grup_boyutlari.values())
    sinir_train = ORANLAR[0] * toplam
    sinir_val = (ORANLAR[0] + ORANLAR[1]) * toplam

    atama, birikmis = {}, 0
    for g in gruplar:
        if birikmis < sinir_train:   #ilk başta belirlediğim oran sayısına gelene kadar train'e atıyor
            atama[g] = "train"
        elif birikmis < sinir_val:   #train oranına ulaştıktan sonra validation oranına gelene kadar devam ediyor. 
            atama[g] = "val"         #yani %70 bitti üstüne %15 ekledik %85 olana kadar. yukardaki sinir_val bundan dolayı böyle yazıldı
        else:
            atama[g] = "test"
        birikmis += grup_boyutlari[g]
    return atama

# =============================================================================
# main  ->  BÜTÜN AKIŞI YÖNETİR
#   Her sınıf için:
#     A) Her renkli fotoğrafa bir kayıt oluşturur: yollar, etiket (0-9), GRUP.
#        Segmente karşılığı olmayan fotoğrafı atlar.
#        Yaprağı biliniyorsa grup = 'sınıf::leafN', bilinmiyorsa
#        grup = 'sınıf::img::dosyaadı' (tek görüntülük grup).
#     B) Grupları sayar, gruplari_bol ile kümelere dağıtır, her kayda
#        kendi grubunun kümesini ('split') yazar.  -> tabakalı bölme
#   Sonra:
#     C) Bütün kayıtları data/splits.csv'ye yazar ve iki kontrol basar:
#        sızan grup sayısı (0 olmalı) ve sınıf başına train/val/test oranları.
# =============================================================================
def main():
    rng = random.Random(TOHUM)    # projenin geri kalanını etkilemeyen ayrı bir üreteç
    siniflar = sorted(p.name for p in RENKLI.iterdir()   #iterdir() ile klasörleri geziyor. sorted ile alfabetik sıraya sokuyor. p.name ile klasör adını alıyor. p.is_dir() ile klasör olup olmadığını kontrol ediyor. p.name.startswith("Tomato") ile klasör adının "Tomato" ile başlayıp başlamadığını kontrol ediyor.
                      if p.is_dir() and p.name.startswith("Tomato")) 

    satirlar = []
    for etiket, sinif in enumerate(siniflar):   #enumerate hem sırayı (0, 1, 2…) hem de elemanı verir. İlk turda etiket = 0 ve sinif = "Tomato___Bacterial_spot" olur.
        leafmap = leafmap_oku(sinif)
        seg_adlari = {p.stem: p.name for p in (SEGMENTE / sinif).iterdir()} 

        kayitlar = []
        for p in sorted((RENKLI / sinif).iterdir()):
            seg_adi = seg_adlari.get(p.stem + "_final_masked")  #stem -> dosya adının uzantısız kısmı. _final_masked ekleyerek segment dosyasını buluyor. get ile bulamazsa None döner.
            if seg_adi is None:                       # karar 4: segmentesi yoksa çıkar
                print(f"  atlandı (segmente yok): {p.name}")
                continue

            yaprak = leafmap.get(kisa_ad(p.name))
            if yaprak is not None:                    # yaprağı biliniyor
                grup = f"{sinif}::leaf{yaprak}"
            else:                                     # karar 3: tek görüntülük grup
                grup = f"{sinif}::img::{p.name}"

            kayitlar.append({
                "color_path": f"color/{sinif}/{p.name}",
                "seg_path": f"segmented/{sinif}/{seg_adi}",
                "label": etiket,
                "class_name": sinif,
                "group": grup,
            })

        # tabakalama: bölme her sınıf için ayrı yapılıyor
        boyutlar = Counter(k["group"] for k in kayitlar)
        atama = gruplari_bol(boyutlar, rng)
        for k in kayitlar:
            k["split"] = atama[k["group"]]
        satirlar.extend(kayitlar)

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    with open(CIKTI, "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yazici.writeheader()
        yazici.writerows(satirlar)
    print(f"\n{len(satirlar)} görüntü -> {CIKTI}")

    # Kontrol 1: hiçbir grup iki farklı kümeye düşmemeli (sızıntı yok)
    grup_kumeleri = defaultdict(set)
    for s in satirlar:
        grup_kumeleri[s["group"]].add(s["split"])
    sizan = [g for g, k in grup_kumeleri.items() if len(k) > 1]
    print(f"Birden fazla kümeye düşen grup: {len(sizan)} (0 olmalı)")

    # Kontrol 2: sınıf başına küme oranları (~%70/15/15 olmalı)
    sayim = Counter((s["class_name"], s["split"]) for s in satirlar)
    print(f"\n{'sınıf':46s}{'train':>7s}{'val':>6s}{'test':>6s}{'train%':>8s}")
    for sinif in siniflar:
        tr, va, te = (sayim[(sinif, k)] for k in ("train", "val", "test"))
        print(f"{sinif:46s}{tr:7d}{va:6d}{te:6d}{100 * tr / (tr + va + te):7.1f}%")


if __name__ == "__main__":
    main()
