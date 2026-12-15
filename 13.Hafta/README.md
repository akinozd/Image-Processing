# 13. Hafta – Öznitelik Vektörü Oluşturma ve Benzerlik Ölçütleri Raporu

Bu çalışmada bir görüntü üzerindeki farklı ilgi bölgelerinden (ROI – Region of Interest) renk histogramı, LBP (Local Binary Pattern), HoG (Histogram of Oriented Gradients) ve istatistiksel/şekil tabanlı öznitelik vektörleri çıkarılmış; ardından sıfırdan kodlanan Kosinüs, Öklid, Manhattan ve Ki-Kare ölçütleri ile bölgeler arası yakınlık analizi yapılmıştır.

---

## Görev 1: ROI Renk Histogramı Öznitelik Vektörü (`gorev1_renk_histogram_roi.py`)

* **Çıktı Görselleri:** `cikti_gorev1_roiler.png`, `cikti_gorev1_renk_vektor.png`
* **Yöntem:** Seçilen 3 farklı 90×90 ROI için **BGR** (3 × 32 = 96) ve **HSV** (3 × 32 = 96) kanallarının ayrı ayrı normalize edilmiş histogramları birleştirilerek **192 boyutlu (L2-normalize)** renk öznitelik vektörü oluşturulmuştur.
* **Terminal Çıktıları:**
  * `ROI_1 (Referans)` | Konum: `(80, 45, 90, 90)` | Boyut: `192` | L2 Norm: `1.0000` | İlk 4 değer: `[0.2044, 0.0901, 0.1141, 0.1434]`
  * `ROI_2 (Benzer)` | Konum: `(125, 75, 90, 90)` | Boyut: `192` | L2 Norm: `1.0000` | İlk 4 değer: `[0.1750, 0.0913, 0.0918, 0.1040]`
  * `ROI_3 (Farkli)` | Konum: `(330, 147, 90, 90)` | Boyut: `192` | L2 Norm: `1.0000` | İlk 4 değer: `[0.1066, 0.0713, 0.0811, 0.0828]`

---

## Görev 2: LBP, HoG ve Diğer Öznitelik Vektörleri (`gorev2_lbp_hog_diger_roi.py`)

* **Çıktı Görseli:** `cikti_gorev2_ozellikler.png`
* **Çıkarılan Öznitelik Vektörleri:**
  1. **LBP Histogramı (256-D):** Merkez pikselin 8 komşusu ile ikili (binary) karşılaştırılmasıyla sıfırdan hesaplanan yerel doku histogramı.
  2. **HoG Vektörü (8100-D):** 128×128 pencere üzerinde Sobel gradyan büyüklüğü ve yönelim açıları (0°–180°, 9 kanal), 8×8 hücre ve 2×2 L2-normalize bloklar (15 × 15 × 36 = 8100) ile sıfırdan hesaplanmıştır.
  3. **Diğer Öznitelikler (14-D):** Ölçek/dönme değişmez **7 adet Hu Momenti** + **7 adet istatistiksel/kenar özniteliği** (ortalama, standart sapma, çarpıklık, basıklık, Shannon entropisi, Sobel gradyan ortalaması ve Canny kenar yoğunluğu).
  4. **Birleşik Öznitelik Vektörü (8562-D):** Renk + LBP + HoG + Hu/İstatistik vektörlerinin birleştirilmiş hali.
* **Terminal Çıktıları:**
  * **ROI_1 (Referans):** Renk (192-D) `Min: 0.0000, Max: 0.5437, Ort: 0.04029` | LBP (256-D) `Min: 0.0000, Max: 0.5223, Ort: 0.02899` | HoG (8100-D) `Min: 0.0000, Max: 0.0551, Ort: 0.00778` | Diger/Hu+Ist (14-D) `Min: -0.3069, Max: 0.5105, Ort: 0.20041` | Birlesik (8562-D) `Min: -0.1535, Max: 0.2719, Ort: 0.00473`
  * **ROI_2 (Benzer):** Renk (192-D) `Min: 0.0000, Max: 0.5921, Ort: 0.04113` | LBP (256-D) `Min: 0.0000, Max: 0.5027, Ort: 0.02941` | HoG (8100-D) `Min: 0.0000, Max: 0.0545, Ort: 0.00743` | Diger/Hu+Ist (14-D) `Min: -0.3086, Max: 0.5180, Ort: 0.15336` | Birlesik (8562-D) `Min: -0.1543, Max: 0.2961, Ort: 0.00454`
  * **ROI_3 (Farkli):** Renk (192-D) `Min: 0.0000, Max: 0.6828, Ort: 0.03939` | LBP (256-D) `Min: 0.0000, Max: 0.5449, Ort: 0.02970` | HoG (8100-D) `Min: 0.0000, Max: 0.0572, Ort: 0.00773` | Diger/Hu+Ist (14-D) `Min: -0.3054, Max: 0.5088, Ort: 0.14565` | Birlesik (8562-D) `Min: -0.1527, Max: 0.3414, Ort: 0.00466`

---

## Görev 3: Vektör Benzerlik ve Uzaklık Ölçütleri (`gorev3_benzerlik_olcutleri.py`)

* **Çıktı Görseli:** `cikti_gorev3_benzerlik.png`
* **Gerçeklenen Ölçütler (NumPy ile Sıfırdan):**
  * **Kosinüs Benzerliği:** Vektörler arası açının kosinüsü (`1.0` = özdeş)
  * **Öklid Mesafesi (L2):** İki vektör arasındaki doğrudan Öklid uzaklığı (`0.0` = özdeş)
  * **Manhattan Mesafesi (L1):** Koordinat farklarının mutlak toplamı (`0.0` = özdeş)
  * **Ki-Kare Uzaklığı:** Histogram dağılımları arasındaki ağırlıklı fark ölçütü (`0.0` = özdeş)

### Sayısal Karşılaştırma Tablosu

| Karşılaştırma | Öznitelik Vektörü | Kosinüs | Öklid (L2) | Manhattan (L1) | Ki-Kare |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ROI_1 vs ROI_1 (Özdeş)** | Tüm Vektörler | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| **ROI_1 vs ROI_2 (Benzer)** | Renk (192-D) | 0.9676 | 0.2545 | 1.9342 | 0.1803 |
| **ROI_1 vs ROI_2 (Benzer)** | LBP (256-D) | 0.9898 | 0.1431 | 1.3220 | 0.1177 |
| **ROI_1 vs ROI_2 (Benzer)** | HoG (8100-D) | 0.6121 | 0.8807 | 54.2439 | 16.6389 |
| **ROI_1 vs ROI_2 (Benzer)** | Diger/Hu+Ist (14-D) | 0.8094 | 0.6175 | 0.7464 | 0.0066 |
| **ROI_1 vs ROI_2 (Benzer)** | Birlesik (8562-D) | 0.8447 | 0.5573 | 29.1232 | 8.4718 |
| **ROI_1 vs ROI_3 (Farklı)** | Renk (192-D) | 0.9451 | 0.3314 | 2.4274 | 0.2749 |
| **ROI_1 vs ROI_3 (Farklı)** | LBP (256-D) | 0.9835 | 0.1815 | 1.7337 | 0.1929 |
| **ROI_1 vs ROI_3 (Farklı)** | HoG (8100-D) | 0.6914 | 0.7857 | 48.7555 | 13.9705 |
| **ROI_1 vs ROI_3 (Farklı)** | Diger/Hu+Ist (14-D) | 0.7994 | 0.6334 | 0.8414 | 0.0011 |
| **ROI_1 vs ROI_3 (Farklı)** | Birlesik (8562-D) | 0.8549 | 0.5388 | 26.8790 | 7.2197 |

* **Analiz ve Yorum:**
  * Özdeş bölge karşılaştırmasında (`ROI_1 vs ROI_1`) tüm öznitelik vektörleri için Kosinüs benzerliği `1.0000`, tüm uzaklık metrikleri ise `0.0000` çıkarak fonksiyonların doğruluğunu doğrulamıştır.
  * Konum kaymasından etkilenmeyen **Renk (`0.9676 > 0.9451`)**, **LBP (`0.9898 > 0.9835`)** ve **Hu+İstatistik (`0.8094 > 0.7994`)** vektörleri, dokusal ve renksel olarak referansa yakın olan `ROI_2` bölgesini uzak `ROI_3` bölgesinden daha yüksek benzerlikle eşleştirmiştir.
  * **HoG** ise ızgara (hücre) konumuna duyarlı olduğundan, yatay/dikey derz çizgilerinin kaydığı `ROI_2`'de (`0.6121`) daha düşük, derz hizasının referansa daha yakın düştüğü `ROI_3`'te (`0.6914`) daha yüksek skor üretmiştir.