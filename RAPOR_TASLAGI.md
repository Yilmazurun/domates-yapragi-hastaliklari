# Domates Yaprağı Hastalıklarının CNN ile Sınıflandırılması: Sıfırdan Eğitim ile Transfer Öğrenmenin Karşılaştırılması ve Grad-CAM ile Kısa Yol Öğrenme Analizi

**YZM393 Yapay Sinir Ağları — Dönem Projesi Raporu (TASLAK)**
Yılmaz Berat Ürün · Kod: https://github.com/Yilmazurun/domates-yapragi-hastaliklari

> Taslak notu: Bütün sayılar `python src/rapor.py` ile üretilen [results/rapor/tablolar.md](results/rapor/tablolar.md) dosyasından alındı. Figürler `results/` altında.

---

## Özet

PlantVillage veri setinin domates alt kümesinde (10 sınıf, 18.159 görüntü) bir MLP, sıfırdan eğitilen bir CNN (~99 bin parametre) ve üç farklı dondurma stratejisiyle ince ayarlanmış bir ResNet-18 karşılaştırıldı. Bölme yaprak düzeyinde yapıldı ve her deney 3 tohumla tekrarlandı.

Renkli test kümesinde en iyi sonucu tüm ağı ince ayarlanan ResNet-18 verdi: makro-F1 **0.989 ± 0.002**. Sıfırdan eğitilen CNN 0.976 ± 0.003'e ulaştı. Öneride konulan başarı ölçütlerinin (≥ 0.95 ve ≥ 0.90) ikisi de sağlandı.

Ancak arka planı kaldırılmış (segmente) test görüntülerinde renkli görüntülerle eğitilen CNN'in skoru **0.068**'e, ResNet-18'inki **0.309**'a düştü. Segmente görüntülerle eğitilen ResNet-18 ise renkli testte 0.750'yi korudu.

Grad-CAM ısı haritalarının yaprak maskesiyle örtüşmesi de ölçüldü. Renkli görüntülerle eğitilen CNN'in ısısı yaprağa şans düzeyinden fazla düşüyor (oran 0.55; şans düzeyi 0.40) ama ısının yaklaşık yarısı yine de arka plana gidiyor. Mozaik sınıfında doğru bilinen örneklerde bile ısı arka planda yoğunlaşıyor.

Sonuçlar, PlantVillage'da raporlanan yüksek doğruluğun bir kısmının hastalık belirtisinden değil çekim koşullarından (arka plandan) öğrenildiğini gösteriyor. Bu, Noyan (2022) ve Geirhos ve ark. (2020) ile tutarlı.

## 1. Giriş

Domates yaprak hastalıkları verimi ciddi biçimde düşürür. Erken teşhis ise her üreticinin erişemediği uzman bilgisi gerektirir. Mohanty ve ark. (2016), PlantVillage üzerinde CNN'lerle yaklaşık %99 doğruluk raporlamış, ancak farklı kaynaklardan gelen görüntülerde başarının düştüğünü de belirtmiştir. Görüntüler laboratuvarda, tek tip bir arka plan önünde çekilmiştir. Bu yüzden bir model hastalık yerine arka plandan da öğrenebilir; buna kısa yol öğrenme (*shortcut learning*) denir.

Bu çalışmanın iki amacı var:
1. Sıfırdan eğitim ile transfer öğrenmeyi aynı koşullarda karşılaştırmak (D1–D4).
2. Yüksek skorların gerçekten hastalık belirtilerine dayanıp dayanmadığını arka plansız görüntülerle (D5) ve Grad-CAM ile sınamak.

## 2. Veri seti ve ön işleme

**Veri.** PlantVillage domates alt kümesi kullanıldı: 9 hastalık ve 1 sağlıklı sınıf. Veri setinin renkli ve segmente (arka planı siyaha boyanmış) sürümleri aynı görüntülerden oluşur. Segmente karşılığı bulunmayan bir Örümcek akarı görüntüsü çıkarıldı; toplam 18.159 görüntü kaldı.

| Sınıf | Eğitim | Doğrulama | Test | Toplam |
|---|---|---|---|---|
| Bakteriyel leke | 1491 | 320 | 316 | 2127 |
| Erken yanıklık | 703 | 148 | 149 | 1000 |
| Geç yanıklık | 1340 | 286 | 283 | 1909 |
| Yaprak küfü | 668 | 144 | 140 | 952 |
| Septoria | 1240 | 266 | 265 | 1771 |
| Örümcek akarı | 1175 | 252 | 248 | 1675 |
| Hedef leke | 984 | 212 | 208 | 1404 |
| YLCV | 3751 | 803 | 803 | 5357 |
| Mozaik | 262 | 56 | 55 | 373 |
| Sağlıklı | 1117 | 239 | 235 | 1591 |
| **Toplam** | **12731** | **2726** | **2702** | **18159** |

En büyük sınıf (YLCV) ile en küçük sınıf (Mozaik) arasında yaklaşık 14:1 dengesizlik var.

**Yaprak düzeyinde bölme.** Veri setinde aynı yaprağın birden fazla fotoğrafı bulunuyor. Bu fotoğraflar farklı kümelere düşerse test skoru yapay olarak yükselir (veri sızıntısı). Bunu önlemek için depodaki `leaf_grouping` kayıtları kullanıldı ve aynı yaprağın bütün fotoğrafları tek bir kümeye atandı.

Bölme her sınıf içinde ayrı yapıldı (tabakalı, 70/15/15) ve split tohumu 42'ye sabitlendi. Kümeler arasında ortak yaprak grubu sayısı 0. Renkli ve segmente sürümler aynı bölmeyi kullanıyor.

Kayıtlarla ilgili üç durum vardı:
- Target Spot sınıfında dosya adları kayıtlarla tutarsızdı (`TgS_` öneki). Bu düzeltildi.
- Görüntülerin %29.4'ünün yaprak kaydı yok; Mozaik sınıfının hiç kaydı yok. Bu görüntülerin her biri ayrı bir grup sayıldı (bkz. Bölüm 7).

**Ön işleme.** Görüntüler 128×128'e küçültüldü. Normalizasyon için ortalama ve std değerleri **yalnızca eğitim kümesinden** hesaplandı:
- Renkli: ortalama (0.450, 0.466, 0.401), std (0.174, 0.152, 0.191)
- Segmente: ayrı olarak hesaplandı
- ResNet-18: ImageNet ortalama/std değerleri

MLP'nin girdisi 64×64.

**Veri artırma** yalnızca eğitim kümesine uygulandı:
- RandomResizedCrop (ölçek 0.85–1)
- Yatay ve dikey çevirme
- Parlaklık/kontrast değişimi (±0.2)

Hastalık belirtileri renkle ilişkili olduğu için renk tonuna (hue) dokunulmadı. Doğrulama ve test kümelerinde yalnızca ToTensor ve Normalize uygulandı.

## 3. Yöntem

### 3.1 Modeller

| Model | Mimari | Parametre |
|---|---|---|
| Çoğunluk sınıfı | Her görüntüye eğitimdeki en sık sınıfı (YLCV) atar | 0 |
| MLP | Flatten(3·64·64) → 512 → 128 → 10, ReLU, Dropout 0.3 | 6.36 M |
| Sıfırdan CNN | 4 × [Conv3×3 → BN → ReLU → MaxPool2], kanallar 16-32-64-128 → GAP → Dropout 0.3 → Linear(128,10) | 99 K |
| ResNet-18 (a) sadece fc | ImageNet-1K ağırlıkları, yeni fc (512→10) | eğitilen: 5 K |
| ResNet-18 (b) layer4 + fc | | eğitilen: 8.4 M |
| ResNet-18 (c) tüm ağ | | eğitilen: 11.2 M |

Hiçbir modelin sonunda softmax yok, çünkü `nn.CrossEntropyLoss` ham skorları (logit) bekler. Eğitimin ilk kaybının log(10) ≈ 2.30 civarında olduğu her eğitimde kontrol edildi.

Dondurulan katmanlarda `requires_grad=False` yapıldı ve optimizere yalnızca eğitilen parametreler verildi. Dondurulmuş BatchNorm katmanları eğitim sırasında da `eval` modunda tutuldu; aksi halde ImageNet'ten gelen çalışma istatistikleri (running mean/var) değişirdi.

### 3.2 Eğitim

- Optimizer: Adam, weight decay 1e-4, batch 32.
- Öğrenme oranı: 1e-3 (MLP, CNN, ResNet-sadece fc); 1e-4 (ResNet layer4 ve tüm ağ, ön eğitimli ağırlıkları bozmamak için).
- Öğrenme oranı planlayıcı: ReduceLROnPlateau. Doğrulama makro-F1'i 3 epoch iyileşmezse öğrenme oranı yarıya iniyor.
- Süre: her eğitim 60 epoch.
- Model seçimi: doğrulama makro-F1'i en yüksek olan epoch'un ağırlıkları kullanıldı.
- Test kümesi yalnızca bütün eğitimler bittikten sonra, tek seferde kullanıldı.
- Tekrarlanabilirlik: random, numpy, torch ve CUDA tohumları ile DataLoader worker tohumları sabitlendi; cuDNN deterministik modda çalıştı. Tohumlar 42, 123 ve 2026.
- Toplam: 27 eğitim, NVIDIA GTX 1650 (4 GB) üzerinde yaklaşık 9 saat.

**Ortam:** Python 3.13.9, torch 2.11.0 (CUDA 13.0), torchvision 0.26.0, scikit-learn 1.7.2, numpy 2.3.5, Windows 10.

### 3.3 Metrikler

Ana metrik **makro-F1**. Sınıflar dengesiz olduğu için doğruluk tek başına yanıltıcıdır: her şeye "YLCV" diyen model %29.7 doğruluk alır ama makro-F1'i 0.046'dır. Ayrıca dengeli doğruluk, sınıf başına P/R/F1 ve karmaşıklık matrisi raporlandı.

### 3.4 Grad-CAM ve yaprak maskesi örtüşmesi

Grad-CAM (Selvaraju ve ark., 2017) iki katmana uygulandı: CNN'de son evrişim bloğuna (8×8), ResNet-18'de layer4'e (4×4). Hedef sınıf olarak modelin **tahmin ettiği** sınıf alındı, çünkü amaç modelin kararını neye dayandırdığını görmek. Isı haritası bilinear olarak 128×128'e büyütüldü.

Yaprak maskesi aynı görüntünün segmente sürümünden çıkarıldı: max(R,G,B) > 20 olan pikseller yaprak sayıldı. Her görüntü için şu oran hesaplandı:

  **yaprak içi oran = Σ(ısı · maske) / Σ(ısı)**

Isı haritası düzgün dağılmış olsaydı bu oran yaprağın kapladığı alana eşit olurdu. Test kümesinde bu alan ortalama 0.398; bu değer şans düzeyi kabul edildi. Bu yüzden ayrıca **odak katsayısı = oran / alan** raporlandı. Odak katsayısı 1'den büyükse model yaprağa şanstan fazla bakıyor demektir.

128 piksellik girdide ResNet layer4 haritası yalnızca 4×4 boyutunda. Büyütülünce her görüntüde ortada bulanık bir leke çıkıyor ve ayırt edici olmuyor (Bölüm 5.6). Bu nedenle ResNet'te layer3 (8×8) de **duyarlılık analizi** olarak raporlandı.

## 4. Deneyler

| Deney | Soru | Yapılandırma |
|---|---|---|
| D1 | Uzamsal yapı ve ön eğitim ne kadar katkı sağlıyor? | Çoğunluk / MLP / CNN / ResNet-18 |
| D2 | ImageNet özelliklerinin ne kadarı aktarılabiliyor? | ResNet-18: sadece fc / layer4 + fc / tüm ağ |
| D3 | Veri artırmanın etkisi nedir? | CNN, artırma var / yok |
| D4 | Sınıf ağırlığı küçük sınıfa yarıyor mu? | CNN, normal / sınıf ağırlıklı CE (ağırlık = N / (K·n_c)) |
| D5 | Model belirtiyi mi, arka planı mı öğreniyor? | Eğitim renkli / segmente × test renkli / segmente; CNN ve ResNet-18 (tüm ağ) |

## 5. Sonuçlar

### 5.1 D1/D2 — Model karşılaştırması

| Model | Makro-F1 | Dengeli doğruluk | Doğruluk |
|---|---|---|---|
| Çoğunluk sınıfı | 0.046 | 0.100 | 0.297 |
| MLP | 0.803 ± 0.006 | 0.806 ± 0.007 | 0.844 ± 0.005 |
| Sıfırdan CNN | 0.976 ± 0.003 | 0.978 ± 0.003 | 0.982 ± 0.003 |
| ResNet-18 (sadece fc) | 0.858 ± 0.004 | 0.856 ± 0.007 | 0.888 ± 0.003 |
| ResNet-18 (layer4 + fc) | 0.980 ± 0.001 | 0.981 ± 0.001 | 0.983 ± 0.001 |
| **ResNet-18 (tüm ağ)** | **0.989 ± 0.002** | **0.989 ± 0.002** | **0.992 ± 0.001** |

Figürler: `results/rapor/model_karsilastirma.png`, `results/rapor/egriler_d1d2.png`

- **Uzamsal yapının katkısı.** CNN, MLP'den 64 kat az parametreyle 17 puan daha yüksek makro-F1 alıyor. Ağırlık paylaşımı ve yerel alıcı alanlar sayesinde CNN, lekenin görüntüdeki yerinden bağımsız özellikler öğrenebiliyor. MLP her pikseli ayrı bir girdi olarak gördüğü için bunu yapamıyor ve eksik öğreniyor (underfitting).
- **Dondurma stratejisi.** Yalnızca fc eğitildiğinde ResNet-18 (0.858) sıfırdan CNN'in bile gerisinde kalıyor. Bunun iki nedeni var: layer4 özellikleri ImageNet nesnelerine özgü, ve girdi 224 yerine 128 piksel olduğu için özellik haritaları ön eğitimdekinden küçük. layer4'ün çözülmesi skoru 0.980'e çıkarıyor; tüm ağın ince ayarı 0.989'a. Genel özellikler (kenar, doku) aktarılabiliyor, sınıfa özgü üst katmanların ise uyarlanması gerekiyor.
- **Transfer öğrenmenin katkısı.** Sıfırdan CNN'e göre fark +0.013. Küçük ama tohumlar arası std'nin (0.002–0.003) birkaç katı. Bu dağılım içi (in-distribution) bir kazanç; D5'te ön eğitimin dayanıklılığa katkısının çok daha belirgin olduğu görülüyor.

### 5.2 D3 — Veri artırma

| Yapılandırma | Makro-F1 | Mozaik F1 | Eğitim − doğrulama F1 (en iyi epoch) |
|---|---|---|---|
| CNN (artırmalı) | 0.976 ± 0.003 | 0.962 | +0.002 |
| CNN, artırmasız | **0.982 ± 0.001** | 0.968 | +0.012 |

Figür: `results/rapor/d3_artirma_egrileri.png`

Beklenenin aksine, artırmasız model testte biraz daha iyi sonuç verdi. Eğrilerde artırmasız modelin eğitim F1'i ~0.99'a yapışıyor ve doğrulamayla arasında hafif bir açıklık var; bu küçük bir aşırı öğrenme. Artırmalı modelde ise iki eğri üst üste.

Bu durumun olası açıklaması şu: PlantVillage görüntüleri çok homojen. Test kümesi eğitimle aynı çekim koşullarından geldiği için artırmanın kazandırdığı dayanıklılık burada ölçülemiyor. Artırmalı modelin bir tohumda en iyi epoch'u 60. Bu, sabit 60 epoch'un artırmalı model için yetmemiş olabileceğine işaret ediyor.

Artırma, arka plan değişikliğine karşı da dayanıklılık kazandırmadı: segmente testte artırmalı 0.068, artırmasız 0.052 (T3b). Kullanılan dönüşümlerin hiçbiri arka planı değiştirmediği için bu sonuç beklenen bir sonuç.

### 5.3 D4 — Sınıf ağırlığı

Sınıf ağırlıklı kayıp makro-F1'i iyileştirmedi (0.968 ± 0.001, normal kayıpla 0.976). En küçük sınıf olan Mozaik'in F1'i de değişmedi (0.959, normal kayıpla 0.962).

14:1 dengesizliğe rağmen Mozaik zaten yüksek F1 alıyor. Bu yüzden ağırlıklandırmanın düzeltebileceği bir sorun yok. Grad-CAM sonuçları (5.6), Mozaik'in bu kolay ayırt edilmesinin bir kısmının arka plandan kaynaklandığını düşündürüyor.

### 5.4 D5 — Arka plan (kısa yol) deneyi

| Model | Eğitim | Test: renkli | Test: segmente |
|---|---|---|---|
| Sıfırdan CNN | Renkli | **0.976** ± 0.003 | 0.068 ± 0.012 |
| Sıfırdan CNN | Segmente | 0.287 ± 0.086 | **0.953** ± 0.007 |
| ResNet-18 (tüm ağ) | Renkli | **0.989** ± 0.002 | 0.309 ± 0.069 |
| ResNet-18 (tüm ağ) | Segmente | 0.750 ± 0.078 | **0.981** ± 0.002 |

Figür: `results/rapor/d5_capraz_test.png`

- Renkliyle eğitilen bütün modellerin arka plansız testteki düşüşü 0.68 ile 0.93 arasında (T3b). Öneride belirlenen 0.05 eşiğinin çok üzerinde.
- Arka planı silinmiş görüntülerle eğitmenin maliyeti var: kendi sürümünde test edildiğinde CNN 0.976 → 0.953, ResNet 0.989 → 0.981 düşüyor. Bu fark, arka planın sınıfla ilgili ek (ve hastalıkla ilgisiz) bilgi taşıdığını düşündürüyor. Segmentasyon maskelerinin yaprağın bir kısmını da silmiş olması da payı olabilecek ikinci bir neden.
- **Asimetri en önemli bulgu.** Segmenteyle eğitilen ResNet, arka plan eklenince 0.750'yi koruyor. Renkliyle eğitilen ResNet ise arka plan silinince 0.309'a düşüyor. Yaprağı tek bilgi kaynağı olarak öğrenen model başka bir dağılıma kısmen taşınabiliyor; arka planla birlikte öğrenen model taşınamıyor.
- **Ön eğitim dayanıklılık katıyor.** Çapraz testte ResNet (0.309 ve 0.750), CNN'den (0.068 ve 0.287) çok daha iyi. ImageNet'te çok çeşitli arka planlar görmüş özellikler daha genellenebilir.

**Dikkat edilmesi gereken bir nokta.** Renkli → segmente çöküşü tek başına "model arka plana bakıyor" anlamına gelmez. Model hiç simsiyah bir arka plan görmediği için bu girdi onun için dağılım dışı (*out-of-distribution*). Bu yüzden Grad-CAM ile ayrıca model nereye bakıyor diye ölçüldü.

### 5.5 Sınıf başına sonuçlar ve hatalar

| Sınıf | Test n | MLP | CNN | ResNet (tüm ağ) |
|---|---|---|---|---|
| Bakteriyel leke | 316 | 0.816 | 0.994 | 0.998 |
| Erken yanıklık | 149 | 0.565 | 0.959 | 0.974 |
| Geç yanıklık | 283 | 0.786 | 0.974 | 0.991 |
| Yaprak küfü | 140 | 0.770 | 0.972 | 0.993 |
| Septoria | 265 | 0.829 | 0.968 | 0.984 |
| Örümcek akarı | 248 | 0.850 | 0.969 | 0.989 |
| Hedef leke | 208 | 0.754 | 0.966 | 0.974 |
| YLCV | 803 | 0.934 | 0.998 | 1.000 |
| Mozaik | 55 | 0.816 | 0.962 | 0.985 |
| Sağlıklı | 235 | 0.915 | 0.993 | 1.000 |

Karmaşıklık matrisleri: `results/karisiklik_test/`

En zayıf sınıflar Erken yanıklık ve Hedef leke. CNN'in (tohum 42) en çok karıştırdığı çiftler şunlar:

| Gerçek sınıf → Tahmin | Hata sayısı |
|---|---|
| Yaprak küfü → Septoria | 9 |
| Geç yanıklık → Erken yanıklık | 7 |
| Geç yanıklık → Septoria | 5 |

Bu karışıklıklar görsel olarak benzer belirtiler veren hastalıklar arasında: kahverengi nekrotik lekeler ve sararmış bölgeler. Örnekler `results/gradcam/karisan_ciftler.png` dosyasında.

### 5.6 Grad-CAM analizi

| Model | Katman | Test girdisi | Yaprak içi oran | Odak katsayısı | Oran (doğru) | Oran (yanlış) |
|---|---|---|---|---|---|---|
| CNN, renkli eğitim | son blok | Renkli | 0.546 ± 0.011 | 1.37 | 0.548 | 0.419 |
| CNN, renkli eğitim | son blok | Segmente | 0.226 ± 0.036 | 0.57 | 0.446 | 0.185 |
| CNN, segmente eğitim | son blok | Renkli | 0.395 ± 0.093 | 0.99 | 0.552 | 0.265 |
| CNN, segmente eğitim | son blok | Segmente | 0.730 ± 0.011 | 1.83 | 0.731 | 0.698 |
| ResNet, renkli eğitim | layer3 | Renkli | 0.543 ± 0.025 | 1.37 | 0.544 | 0.543 |
| ResNet, renkli eğitim | layer3 | Segmente | 0.413 ± 0.051 | 1.04 | 0.753 | 0.202 |
| ResNet, segmente eğitim | layer3 | Renkli | 0.607 ± 0.048 | 1.52 | 0.684 | 0.318 |
| ResNet, segmente eğitim | layer3 | Segmente | 0.682 ± 0.035 | 1.71 | 0.683 | 0.626 |
| ResNet (her iki eğitim, her iki girdi) | layer4 | — | 0.47–0.49 | 1.19–1.23 | — | — |

Şans düzeyi 0.398. Figürler:
- `results/rapor/gradcam_oran.png`
- `results/gradcam/ornekler_renkli.png`
- `results/gradcam/dogru_yanlis_cnn_color.png`
- `results/gradcam/dogru_yanlis_resnet18-yok_color.png`

Bulgular:
1. **Renkliyle eğitilen modeller yaprağa bakıyor ama yalnızca yaprağa değil.** Odak katsayısı 1.37, yani yaprağa şanstan belirgin biçimde fazla bakılıyor. Buna rağmen ısının ~%45'i arka plana düşüyor. Segmenteyle eğitilen modellerde kendi girdisindeki oran 0.68–0.73'e çıkıyor.
2. **Isı arka plana kayınca model yanılıyor.** Bütün yapılandırmalarda yanlış tahminlerde yaprak içi oran, doğru tahminlerdekinden düşük. Örnekler: renkli CNN + segmente girdi 0.446 → 0.185; segmente ResNet + renkli girdi 0.684 → 0.318. Model dağılım dışı bir girdide arka plana yöneldiğinde karar bozuluyor.
3. **Mozaik sınıfında kısa yol açıkça görülüyor.** Renkli CNN'in Mozaik görüntülerindeki yaprak içi oranı 0.28. Bu sınıfta yaprağın ortalama alanı 0.27, yani odak katsayısı ≈ 1: model yaprağa şanstan fazla bakmıyor. Örnek figürde Mozaik'in **doğru** bilinen beş görüntüsünde bile ısı arka planda (oranlar 0.19–0.33). Mozaik görüntülerinin ayrı bir çekim oturumunda (farklı arka plan tonu ve ışık) çekilmiş olması mümkün; ayrıca bu sınıfın hiç yaprak kaydı yok. Bu ikisi birlikte düşünülünce, yüksek Mozaik F1'inin (0.96) önemli bir kısmının arka plandan geldiği düşünülebilir.
4. **ResNet layer4 ölçümü ayırt edici değil.** 4×4'lük harita büyütülünce her görüntüde ortada bir leke oluşuyor. Yaprak da genellikle ortada olduğu için oran, model ve girdiden bağımsız olarak 0.47–0.49'da kalıyor. Öneride layer4 planlanmıştı; bu sonuç bir yöntem sınırlılığı olarak raporlandı ve layer3 eklendi.

## 6. Tartışma

Renkli PlantVillage test kümesinde elde edilen 0.976–0.989 makro-F1, Mohanty ve ark. (2016)'nın %99.35 doğruluğuyla uyumlu. Ancak D5 ve Grad-CAM sonuçları bu skorun **dağılım içi** bir başarı olduğunu gösteriyor.

Kanıtlar aynı yönü gösteriyor:
- Arka plan değiştiğinde performans çöküyor.
- Arka planla eğitilmiş modeller ısılarının yaklaşık yarısını arka plana veriyor.
- En az bir sınıfta (Mozaik) karar büyük ölçüde arka plana dayanıyor.

Bu bulgu Noyan (2022)'nin yalnızca arka plan pikselleriyle şans üstü sınıflandırma yapılabildiği sonucunu destekliyor. Ayrıca kısa yol öğrenmenin (Geirhos ve ark., 2020) standart bir benchmark'ta somut bir örneğini oluşturuyor.

Pratik bir sonuç da var. Arka plansız görüntülerle eğitilen model kendi dağılımında 1–2 puan kaybediyor ama arka plan eklendiğinde çok daha dayanıklı (ResNet: 0.750 ve 0.309). Bu yüzden saha koşullarında kullanılacak bir uygulama için, laboratuvar skoru daha düşük olsa bile segmente eğitim ya da arka planı çeşitlendiren bir artırma daha güvenilir bir seçim olur.

D3'teki artırmalar arka planı değiştirmediği için bu dayanıklılığı sağlamadı.

## 7. Sınırlılıklar

1. **Yaprak kaydı olmayan görüntüler.** Görüntülerin %29.4'ünün kaydı yok ve bunların her biri ayrı grup sayıldı (Mohanty ve ark. 2016'da bu konuda bilgi verilmiyor). Bu görüntülerde aynı yaprağın birden fazla fotoğrafı varsa, bu fotoğraflar farklı kümelere düşmüş olabilir.

   Bunu sınamak için kaydı olan ve olmayan test görüntülerinin doğruluğu karşılaştırıldı (T6). Kayıtsızlarda doğruluk yaklaşık 1 puan daha yüksek (CNN 0.992 / 0.982; ResNet 1.000 / 0.990). Fark en çok Geç yanıklıkta görülüyor (+2–3 puan). Fark küçük, ancak sınırlı bir sızıntı ihtimali dışlanamıyor. Fark kayıtsız görüntülerin daha kolay örnekler olmasından da kaynaklanabilir.

   Mozaik sınıfının hiç kaydı olmadığı için bu kontrol Mozaik'e uygulanamadı.
2. **Segmentasyon maskeleri** veri setinin kendi otomatik segmentasyonundan geliyor ve kusursuz değil: bazı görüntülerde gölge yaprağa dahil edilmiş, bazılarında yaprak kenarı kesilmiş. Maske eşiği (20) sezgisel olarak seçildi.
3. **Grad-CAM çözünürlüğü** düşük (8×8 ve 4×4). Lekelerin kendisi değil, yalnızca bölge düzeyinde odak ölçülebiliyor. Yaprak içi oran, lekenin mi yoksa sağlıklı dokunun mu kullanıldığını ayırt etmiyor.
4. **Tek veri kaynağı.** Bütün deneyler PlantVillage'da yapıldı. Gerçek saha fotoğraflarında (ör. PlantDoc) test edilmedi. Segmente test, sahadaki dağılım kaymasının yalnızca bir yaklaşığı.
5. **Çapraz test sonuçlarının değişkenliği yüksek.** Örneğin ResNet segmente → renkli için std 0.078. 3 tohum bu varyansı tam olarak tahmin etmeye yetmiyor.
6. **Eğitim süresi sabit.** Bütün modeller 60 epoch eğitildi; artırmalı CNN için bu süre kısa kalmış olabilir (5.2).

## 8. Öneriden sapmalar

| Öneri | Uygulanan | Gerekçe |
|---|---|---|
| Google Colab (T4) | Yerel GTX 1650 (4 GB) | Oturum süresi sınırı olmadan, 27 eğitimin kesintisiz çalışması için. 128 px ve batch 32 bellek için yeterli oldu. |
| En fazla 30 epoch, erken durdurma (sabır 5) | 60 epoch, erken durdurma kapalı | Eğriler 30 epoch'ta hâlâ yükseliyordu. Model seçimi yine doğrulama makro-F1'ine göre (en iyi epoch) yapıldı, yani erken durdurmanın seçim işlevi korundu. Not: `cnn_color` tohum 42 erken durdurma kapatılmadan önce (sabır 8) eğitildi ve 47. epoch'ta durdu. |
| ReduceLROnPlateau: doğrulama kaybı | ReduceLROnPlateau: doğrulama makro-F1 | Model seçimiyle aynı ölçüt kullanılsın diye. |
| Artırma: ±15° döndürme | Döndürme yok; RandomResizedCrop, çevirmeler, parlaklık/kontrast | Döndürme 128 px'te köşelere siyah dolgu ekler. Bu, D5'te incelenen siyah arka planla karışabilecek yapay bir ipucu olurdu. |
| Grad-CAM: ResNet'te layer4 | layer4 + layer3 (duyarlılık analizi) | layer4 haritası 4×4'te ayırt edici değil (5.6). |
| Her sınıfta 5 doğru + 5 yanlış örnek | Uygulandı; az hata yapılan sınıflarda bütün yanlışlar gösterildi | ResNet bazı sınıflarda hiç hata yapmadı. |
| ~18.160 görüntü | 18.159 | Segmente karşılığı olmayan 1 görüntü çıkarıldı. |

## 9. Sonuç

Sıfırdan eğitilen 99 bin parametreli bir CNN, PlantVillage domates alt kümesinde 0.976 makro-F1'e ulaştı. Tüm ağı ince ayarlanan ResNet-18 bunu 0.989'a çıkardı. Ancak iki model de çekim koşullarına (arka plana) belirgin biçimde dayanıyor:
- Arka plan kaldırıldığında skorlar 0.07–0.31'e düşüyor.
- Grad-CAM ısısının yaklaşık yarısı arka plana gidiyor.
- Mozaik sınıfında karar büyük ölçüde arka plandan veriliyor.

Arka plansız görüntülerle eğitim ve ImageNet ön eğitimi dayanıklılığı belirgin biçimde artırıyor. PlantVillage üzerinde raporlanan yüksek doğrulukların, saha performansının göstergesi olarak değil, dağılım içi bir üst sınır olarak okunması gerekiyor.

## Kaynaklar

[1] D. P. Hughes, M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics", arXiv:1511.08060, 2015.
[2] S. P. Mohanty, D. P. Hughes, M. Salathé, "Using Deep Learning for Image-Based Plant Disease Detection", Frontiers in Plant Science, 7:1419, 2016.
[3] M. A. Noyan, "Uncovering Bias in the PlantVillage Dataset", arXiv, 2022.
[4] K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition", CVPR, 2016.
[5] R. R. Selvaraju ve ark., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV, 2017.
[6] R. Geirhos ve ark., "Shortcut Learning in Deep Neural Networks", Nature Machine Intelligence, 2020.
[7] PlantVillage veri seti deposu: https://github.com/spMohanty/PlantVillage-Dataset
[8] PyTorch ve torchvision: https://pytorch.org
