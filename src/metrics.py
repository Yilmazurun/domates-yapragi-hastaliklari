"""Değerlendirme metrikleri. Ana metrik: makro-F1."""
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)

SINIF_SAYISI = 10


# =============================================================================
# metrikleri_hesapla  ->  GERÇEK ETİKETLER vs TAHMİNLER -> SKORLAR
#   macro_f1     : her sınıfın F1'i ayrı hesaplanır, sonra DÜZ ortalama alınır.
#                  Mozaik (262) ile YLCV (3751) eşit söz hakkına sahip.
#   balanced_acc : her sınıfın duyarlılığının (recall) ortalaması.
#   accuracy     : doğru tahmin / toplam. Dengesiz veride yanıltıcı, sadece bilgi için.
#   sinif_bazinda=True -> sınıf başına P/R/F1 + karmaşıklık matrisi (evaluate.py'de lazım)
# =============================================================================
def metrikleri_hesapla(y_gercek, y_tahmin, sinif_bazinda=False):
    sonuc = {
        "macro_f1": float(f1_score(y_gercek, y_tahmin, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_gercek, y_tahmin)),
        "accuracy": float(accuracy_score(y_gercek, y_tahmin)),
    }
    if sinif_bazinda:
        etiketler = list(range(SINIF_SAYISI))
        p, r, f, destek = precision_recall_fscore_support(
            y_gercek, y_tahmin, labels=etiketler, zero_division=0)
        sonuc["precision"] = p.tolist()
        sonuc["recall"] = r.tolist()
        sonuc["f1"] = f.tolist()
        sonuc["destek"] = destek.tolist()          # her sınıftan kaç örnek var
        sonuc["karisiklik_matrisi"] = confusion_matrix(
            y_gercek, y_tahmin, labels=etiketler).tolist()
    return sonuc