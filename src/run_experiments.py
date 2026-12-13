"""Deney gruplarını SIRAYLA çalıştırır; her deney için src/train.py'yi ayrı bir süreç olarak başlatır.

Neden ayrı süreç?  Her eğitim temiz bir Python başlatır: GPU belleği bir önceki
deneyden kalmaz, bir deney çökerse diğerleri etkilenmez.

Kaldığı yerden devam: results/egitim_ozeti.csv'de adı zaten bulunan deney atlanır.
Yani betik yarıda kesilirse aynı komutla tekrar başlatmak yeterli.

Kullanım (proje kökünden):
  python src/run_experiments.py cnn mlp          # sadece CNN ve MLP grupları
  python src/run_experiments.py resnet           # ResNet-18'in 3 dondurma modu
  python src/run_experiments.py d3 d4 d5         # artırmasız, sınıf ağırlıklı, segmente eğitim
  python src/run_experiments.py --liste          # hangi deneyler var, hangileri bitti
"""
import csv
import subprocess
import sys
import time
from pathlib import Path

from train import argumanlari_al, calistirma_adi   # klasör adını train.py ile AYNI kuralla üretmek için

KOK = Path(__file__).resolve().parents[1]
OZET = KOK / "results" / "egitim_ozeti.csv"
TRAIN = KOK / "src" / "train.py"
TOHUMLAR = (42, 123, 2026)


# =============================================================================
# GRUPLAR  ->  HANGİ DENEY HANGİ AYARLARLA ÇALIŞACAK
#   Her eleman train.py'ye verilecek komut satırı argümanlarının listesi.
#   Yeni bir deney grubu (D3, D4, D5) eklemek = buraya bir satır eklemek.
# =============================================================================
GRUPLAR = {
    # D1: model karşılaştırması
    "cnn": [["--model", "cnn", "--tohum", str(t)] for t in TOHUMLAR],
    "mlp": [["--model", "mlp", "--tohum", str(t)] for t in TOHUMLAR],
    # D2: ResNet-18 dondurma stratejileri
    "resnet": [["--model", "resnet18", "--dondurma", d, "--tohum", str(t)]
               for d in ("fc", "layer4", "yok") for t in TOHUMLAR],
    # D3: veri artırmanın etkisi -> CNN artırmasız (karşılaştırma: D1'deki "cnn")
    "d3": [["--model", "cnn", "--artirmasiz", "--tohum", str(t)] for t in TOHUMLAR],
    # D4: sınıf dengesizliği -> CNN, sınıf ağırlıklı kayıp (karşılaştırma: D1'deki "cnn")
    "d4": [["--model", "cnn", "--sinif-agirlikli", "--tohum", str(t)] for t in TOHUMLAR],
    # D5: arka plan -> SEGMENTE (arka plansız) görüntülerle eğitim.
    #     Renkliyle eğitilmiş modeller D1/D2'de zaten var; 2x2 tablonun "test" yarısı
    #     evaluate.py'de (her modeli hem renkli hem segmente test kümesinde ölçerek).
    #     ResNet için en iyi mod olan "yok" (tüm ağ) kullanılıyor.
    "d5": [["--model", "cnn", "--surum", "segmented", "--tohum", str(t)] for t in TOHUMLAR]
          + [["--model", "resnet18", "--dondurma", "yok", "--surum", "segmented", "--tohum", str(t)]
             for t in TOHUMLAR],
}


# =============================================================================
# tamamlananlar  ->  ÖZET TABLOSUNDA ZATEN OLAN DENEYLERİN ADLARI
#   Çıktı : {"cnn_color_s42", ...}
# =============================================================================
def tamamlananlar():
    if not OZET.exists():
        return set()
    with open(OZET, newline="", encoding="utf-8") as f:
        return {satir["ad"] for satir in csv.DictReader(f)}


# =============================================================================
# main  ->  İSTENEN GRUPLARDAKİ DENEYLERİ SIRAYLA ÇALIŞTIR
#   1) Komut satırından grup adlarını al (cnn, mlp, resnet).
#   2) Her deneyin klasör adını hesapla; bitmişse atla.
#   3) Bitmemişse train.py'yi çalıştır ve bitmesini bekle.
#   4) Sonunda kısa bir rapor yaz: kaç deney çalıştı, kaçı atlandı, kaçı hata verdi.
# =============================================================================
def main():
    istenen = [a for a in sys.argv[1:] if not a.startswith("--")]
    sadece_liste = "--liste" in sys.argv
    if not istenen:
        istenen = list(GRUPLAR)
    for g in istenen:
        if g not in GRUPLAR:
            sys.exit(f"Bilinmeyen grup: {g}. Seçenekler: {', '.join(GRUPLAR)}")

    biten = tamamlananlar()
    sira = [(g, arglar) for g in istenen for arglar in GRUPLAR[g]]

    print(f"{len(sira)} deney:")
    for g, arglar in sira:
        ad = calistirma_adi(argumanlari_al(arglar))
        print(f"  [{'bitti ' if ad in biten else 'bekliyor'}] {ad}")
    if sadece_liste:
        return

    calisan, atlanan, hatali = 0, 0, []
    baslangic = time.time()
    for i, (g, arglar) in enumerate(sira, 1):
        ad = calistirma_adi(argumanlari_al(arglar))
        if ad in biten:
            atlanan += 1
            continue

        print(f"\n######## [{i}/{len(sira)}] {ad}  "
              f"(geçen süre {(time.time() - baslangic) / 60:.0f} dk) ########", flush=True)
        # sys.executable: bu betiği çalıştıran Python'un aynısı (doğru ortam, doğru torch)
        sonuc = subprocess.run([sys.executable, str(TRAIN), *arglar], cwd=KOK)
        if sonuc.returncode == 0:
            calisan += 1
        else:
            hatali.append(ad)     # bir deney hata verirse diğerlerine devam et
            print(f"!!! {ad} hata ile bitti (kod {sonuc.returncode}); sıradakine geçiliyor.")

    print(f"\nBitti: {calisan} çalıştı, {atlanan} atlandı (zaten vardı), {len(hatali)} hatalı "
          f"| toplam {(time.time() - baslangic) / 60:.0f} dk")
    if hatali:
        print("Hatalı deneyler:", ", ".join(hatali))


if __name__ == "__main__":
    main()
