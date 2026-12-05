"""Keşif betiği: leaf-map CSV'leri ile görüntü klasörleri ne kadar eşleşiyor?

Kalıcı proje kodu değil; split.py'yi yazmadan önce veriyi tanımak için.
Çalıştırma (proje kökünden):  python notebooks/explore_leafmap.py
"""
import csv
from pathlib import Path

# ---------------------------------------------------------------- 1) Yollar
# __file__ = bu dosyanın yolu. resolve() onu tam yola çevirir.
# parents[0] = notebooks/, parents[1] = proje kökü.
KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "PlantVillage-Dataset"
RENKLI = VERI / "raw" / "color"
SEGMENTE = VERI / "raw" / "segmented"
LEAFMAP = VERI / "leaf_grouping" / "filtered_leafmaps"

for yol in (RENKLI, SEGMENTE, LEAFMAP):
    print(f"{str(yol):70s} var mı: {yol.exists()}")

# ---------------------------------------------------------------- 2) Sınıflar
# sorted: sıra her makinede aynı olsun -> etiket numaraları (0..9) sabit kalır.
siniflar = sorted(
    p.name for p in RENKLI.iterdir()
    if p.is_dir() and p.name.startswith("Tomato")
)
print(f"\n{len(siniflar)} sınıf bulundu\n")

# Tablo başlığı. Sütunlar:
#   klasör   : klasördeki renkli görüntü sayısı
#   csv      : CSV'deki kayıt sayısı (başlık hariç)
#   tekrar   : CSV'de iki kez geçen ad sayısı
#   eşleşen  : hem klasörde hem CSV'de olan  -> yaprak numarası BİLİNEN
#   csv-fazla: CSV'de olup klasörde olmayan  -> yok sayılacak
#   kayıtsız : klasörde olup CSV'de olmayan  -> tek görüntülük grup olacak
#   seg-yok  : segmente karşılığı olmayan renkli görüntü
print(f"{'sınıf':46s}{'klasör':>7s}{'csv':>6s}{'tekrar':>7s}"
      f"{'eşleşen':>8s}{'csv-fazla':>10s}{'kayıtsız':>9s}{'seg-yok':>8s}")

for sinif in siniflar:
    # ------------------------------------------------ 3) Renkli dosya adları
    renkli_dosyalar = sorted((RENKLI / sinif).iterdir()) 
    # "uuid___GCREC_Bact.Sp 2946.JPG" -> "GCREC_Bact.Sp 2946.JPG"
    # split("___", 1): en fazla 1 kez böl. [-1]: ayraç yoksa adın tamamını al
    # ([1] yazsaydık ayraçsız bir dosyada IndexError ile çökerdi).
    kisa_adlar = {p.name.split("___", 1)[-1].replace("Com.G_TgS_FL", "Com.G_FL") #isim kayması var o yüzden yazdık bunu 
               for p in renkli_dosyalar}

    # ------------------------------------------------ 4) CSV'yi oku
    csv_yolu = LEAFMAP / f"{sinif}.csv"
    csv_adlari = []                       # liste: tekrarları da tutar
    if csv_yolu.exists():                 # Mozaik'in CSV'si yok -> boş kalır
        with open(csv_yolu, newline="", encoding="utf-8") as f:
            for satir in csv.DictReader(f):   # başlık satırını kendisi atlar
                csv_adlari.append(satir["File Name"])
    csv_kumesi = set(csv_adlari)          # küme: tekrarları atar
    tekrar = len(csv_adlari) - len(csv_kumesi)

    # ------------------------------------------------ 5) Karşılaştır
    eslesen = kisa_adlar & csv_kumesi     # kesişim
    csv_fazla = csv_kumesi - kisa_adlar   # fark
    kayitsiz = kisa_adlar - csv_kumesi

    # ------------------------------------------------ 6) Segmente karşılığı
    # stem = uzantısız ad. .JPG / .jpg farkı böylece önemsizleşir.
    seg_stemler = {p.stem for p in (SEGMENTE / sinif).iterdir()}
    seg_yok = [p.name for p in renkli_dosyalar
               if p.stem + "_final_masked" not in seg_stemler]

    # ------------------------------------------------ 7) Satırı yazdır
    print(f"{sinif:46s}{len(renkli_dosyalar):7d}{len(csv_adlari):6d}{tekrar:7d}"
          f"{len(eslesen):8d}{len(csv_fazla):10d}{len(kayitsiz):9d}{len(seg_yok):8d}")

    # Teşhis: CSV var ama eşleşme yarıdan azsa ad formatı uyuşmuyor olabilir.
    # Birer örnek yazdır ki farkı gözle görebilesin.
    if csv_kumesi and len(eslesen) < len(csv_kumesi) / 2:
        print(f"    ! düşük eşleşme. klasör örneği: {sorted(kisa_adlar)[0]!r}")
        print(f"    !                CSV örneği   : {sorted(csv_kumesi)[0]!r}")
    if csv_fazla and len(csv_fazla) <= 3:
        print(f"    CSV'de olup klasörde olmayan: {sorted(csv_fazla)}")
    if seg_yok:
        print(f"    segmentesi olmayan: {seg_yok}")
