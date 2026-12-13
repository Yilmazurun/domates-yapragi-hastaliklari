# Rapor tabloları (otomatik üretildi: `python src/rapor.py`)

Bütün değerler TEST kümesinden; 3 tohumun (42, 123, 2026) ortalaması ± standart sapma.

## T1. D1/D2 — model karşılaştırması (renkli eğitim, renkli test)

| Model | Makro-F1 | Dengeli doğruluk | Doğruluk |
|---|---|---|---|
| Çoğunluk sınıfı | 0.046 | 0.100 | 0.297 |
| MLP | 0.803 ± 0.006 | 0.806 ± 0.007 | 0.844 ± 0.005 |
| Sıfırdan CNN | 0.976 ± 0.003 | 0.978 ± 0.003 | 0.982 ± 0.003 |
| ResNet-18 (sadece fc) | 0.858 ± 0.004 | 0.856 ± 0.007 | 0.888 ± 0.003 |
| ResNet-18 (layer4 + fc) | 0.980 ± 0.001 | 0.981 ± 0.001 | 0.983 ± 0.001 |
| ResNet-18 (tüm ağ) | 0.989 ± 0.002 | 0.989 ± 0.002 | 0.992 ± 0.001 |

## T2. D3 (veri artırma) ve D4 (sınıf ağırlığı) — sıfırdan CNN

| Yapılandırma | Makro-F1 | Mozaik F1 | En zayıf sınıf | Eğitim − doğrulama F1 (en iyi epoch) |
|---|---|---|---|---|
| Sıfırdan CNN | 0.976 ± 0.003 | 0.962 | Erken yanıklık (0.959) | +0.002 |
| CNN, artırmasız (D3) | 0.982 ± 0.001 | 0.968 | Erken yanıklık (0.964) | +0.012 |
| CNN, sınıf ağırlıklı (D4) | 0.968 ± 0.001 | 0.959 | Hedef leke (0.941) | -0.003 |

Eğitim − doğrulama farkı negatifse eğitim F1'i doğrulamanın altında demektir (artırma + dropout eğitimi zorlaştırır).

## T3. D5 — arka plan deneyi (2×2), makro-F1

| Model | Eğitim | Test: renkli | Test: segmente |
|---|---|---|---|
| Sıfırdan CNN | Renkli | 0.976 ± 0.003 | 0.068 ± 0.012 |
| Sıfırdan CNN | Segmente | 0.287 ± 0.086 | 0.953 ± 0.007 |
| ResNet-18 (tüm ağ) | Renkli | 0.989 ± 0.002 | 0.309 ± 0.069 |
| ResNet-18 (tüm ağ) | Segmente | 0.750 ± 0.078 | 0.981 ± 0.002 |

## T3b. Renkliyle eğitilen bütün modellerin arka plansız testteki düşüşü

| Model (renkli eğitim) | Renkli test | Segmente test | Düşüş |
|---|---|---|---|
| MLP | 0.803 | 0.019 | 0.784 |
| Sıfırdan CNN | 0.976 | 0.068 | 0.907 |
| ResNet-18 (sadece fc) | 0.858 | 0.085 | 0.772 |
| ResNet-18 (layer4 + fc) | 0.980 | 0.228 | 0.752 |
| ResNet-18 (tüm ağ) | 0.989 | 0.309 | 0.680 |
| CNN, artırmasız (D3) | 0.982 | 0.052 | 0.930 |
| CNN, sınıf ağırlıklı (D4) | 0.968 | 0.059 | 0.909 |

## T4. Sınıf başına F1 (test, kendi sürümünde, 3 tohum ort.)

| Sınıf | Test n | MLP | Sıfırdan CNN | ResNet-18 (tüm ağ) | CNN, segmente eğitim (D5) | ResNet-18 tüm ağ, segmente eğitim (D5) |
|---|---|---|---|---|---|---|
| Bakteriyel leke | 316 | 0.816 | 0.994 | 0.998 | 0.962 | 0.99 |
| Erken yanıklık | 149 | 0.565 | 0.959 | 0.974 | 0.9 | 0.936 |
| Geç yanıklık | 283 | 0.786 | 0.974 | 0.991 | 0.947 | 0.976 |
| Yaprak küfü | 140 | 0.77 | 0.972 | 0.993 | 0.963 | 0.988 |
| Septoria | 265 | 0.829 | 0.968 | 0.984 | 0.934 | 0.978 |
| Örümcek akarı | 248 | 0.85 | 0.969 | 0.989 | 0.974 | 0.992 |
| Hedef leke | 208 | 0.754 | 0.966 | 0.974 | 0.906 | 0.96 |
| YLCV | 803 | 0.934 | 0.998 | 1.0 | 0.993 | 0.999 |
| Mozaik | 55 | 0.816 | 0.962 | 0.985 | 0.962 | 0.991 |
| Sağlıklı | 235 | 0.915 | 0.993 | 1.0 | 0.985 | 0.996 |

## T5. Grad-CAM — ısının yaprak maskesi içinde kalan oranı (şans düzeyi = 0.398)

| Model | Katman | Test girdisi | Yaprak içi oran | Odak katsayısı | Oran (doğru tahmin) | Oran (yanlış tahmin) |
|---|---|---|---|---|---|---|
| Sıfırdan CNN | son_blok | Renkli | 0.546 ± 0.011 | 1.37 | 0.548 | 0.419 |
| Sıfırdan CNN | son_blok | Segmente | 0.226 ± 0.036 | 0.57 | 0.446 | 0.185 |
| CNN, segmente eğitim (D5) | son_blok | Renkli | 0.395 ± 0.093 | 0.99 | 0.552 | 0.265 |
| CNN, segmente eğitim (D5) | son_blok | Segmente | 0.730 ± 0.011 | 1.83 | 0.731 | 0.698 |
| ResNet-18 (tüm ağ) | layer4 | Renkli | 0.474 ± 0.002 | 1.19 | 0.474 | 0.516 |
| ResNet-18 (tüm ağ) | layer4 | Segmente | 0.472 ± 0.005 | 1.19 | 0.495 | 0.458 |
| ResNet-18 (tüm ağ) | layer3 | Renkli | 0.543 ± 0.025 | 1.37 | 0.544 | 0.543 |
| ResNet-18 (tüm ağ) | layer3 | Segmente | 0.413 ± 0.051 | 1.04 | 0.753 | 0.202 |
| ResNet-18 tüm ağ, segmente eğitim (D5) | layer4 | Renkli | 0.488 ± 0.004 | 1.23 | 0.494 | 0.467 |
| ResNet-18 tüm ağ, segmente eğitim (D5) | layer4 | Segmente | 0.487 ± 0.001 | 1.22 | 0.486 | 0.542 |
| ResNet-18 tüm ağ, segmente eğitim (D5) | layer3 | Renkli | 0.607 ± 0.048 | 1.52 | 0.684 | 0.318 |
| ResNet-18 tüm ağ, segmente eğitim (D5) | layer3 | Segmente | 0.682 ± 0.035 | 1.71 | 0.683 | 0.626 |

Odak katsayısı = oran / yaprak alanı; 1'den büyükse model yaprağa şanstan fazla bakıyor. ResNet layer4 haritası 128 piksel girdide 4×4 olduğundan ayırt edici değil; layer3 (8×8) duyarlılık analizi olarak eklendi.

## T6. Sızıntı kontrolü — yaprak kaydı olan / olmayan test görüntüleri (renkli)

Test görüntülerinin %30.1'inin yaprak kaydı yok (her biri ayrı grup). Kayıtsızlarda doğruluk belirgin yüksek olsaydı aynı yaprağın fotoğraflarının kümeler arasında dağılmış olabileceğinden (sızıntı) şüphelenilirdi.

| Model | Sınıf | n kayıtlı | n kayıtsız | Doğruluk (kayıtlı) | Doğruluk (kayıtsız) | Fark |
|---|---|---|---|---|---|---|
| Sıfırdan CNN | Erken yanıklık | 148 | 1 | 0.9595 | 1.0 | 0.0405 |
| Sıfırdan CNN | Geç yanıklık | 136 | 147 | 0.9387 | 0.9728 | 0.0341 |
| Sıfırdan CNN | Septoria | 144 | 121 | 0.9861 | 1.0 | 0.0139 |
| Sıfırdan CNN | YLCV | 396 | 407 | 0.9958 | 0.9943 | -0.0015 |
| Sıfırdan CNN | Sağlıklı | 152 | 83 | 1.0 | 1.0 | 0.0 |
| Sıfırdan CNN | Karma sınıflar toplamı | 976 | 759 | 0.9816 | 0.9917 | 0.0101 |
| ResNet-18 (tüm ağ) | Erken yanıklık | 148 | 1 | 0.9595 | 1.0 | 0.0405 |
| ResNet-18 (tüm ağ) | Geç yanıklık | 136 | 147 | 0.9779 | 1.0 | 0.0221 |
| ResNet-18 (tüm ağ) | Septoria | 144 | 121 | 0.9977 | 1.0 | 0.0023 |
| ResNet-18 (tüm ağ) | YLCV | 396 | 407 | 1.0 | 1.0 | 0.0 |
| ResNet-18 (tüm ağ) | Sağlıklı | 152 | 83 | 1.0 | 1.0 | 0.0 |
| ResNet-18 (tüm ağ) | Karma sınıflar toplamı | 976 | 759 | 0.9904 | 1.0 | 0.0096 |

## T7. Öneride belirlenen başarı ölçütleri

| Ölçüt (öneri B8) | Sonuç | Durum |
|---|---|---|
| İnce ayarlı ResNet-18 makro-F1 ≥ 0.95 | 0.989 | sağlandı |
| Sıfırdan CNN makro-F1 ≥ 0.90 | 0.976 | sağlandı |
| Renkli→segmente düşüş > 0.05 ise arka plana dayanma işareti | 0.907 | işaret var |

## Ortam

```
Python 3.13.9 | Windows 10
torch 2.11.0+cu130 (CUDA 13.0) | torchvision 0.26.0+cu130
scikit-learn 1.7.2 | numpy 2.3.5 | pandas 2.3.3
GPU: NVIDIA GeForce GTX 1650
```
