# 12. Hafta – Template Matching (Şablon Eşleştirme) Raporu

Bu çalışmada OpenCV'nin 6 farklı şablon eşleştirme yöntemi karşılaştırılmış, NMS (Non-Maximum Suppression) ile çoklu parça ve fikstür kalite kontrolü yapılmış, NumPy ile sıfırdan `my_ssd` ve `my_ncc` fonksiyonları kodlanmış ve konveyör bandı videolarında gerçek zamanlı parça sayımı gerçekleştirilmiştir.

---

## Görev 1: Altı Eşleştirme Yönteminin Karşılaştırılması (`gorev1_alti_yontem.py`)

* **Çıktı Görseli:** `gorev1_skor_haritalari.png`
* **Bulgular ve Yorum:**
  * `TM_SQDIFF` ve `TM_SQDIFF_NORMED` yöntemlerinde en iyi eşleşme **minimum** fark karesi (`min_loc`) noktasında oluşurken, korelasyon tabanlı yöntemlerde **maksimum** tepe noktası (`max_loc`) aranır.
  * Normalize edilmemiş `TM_CCORR`, piksel değerlerini doğrudan çarpıp topladığı için görüntünün en parlak bölgelerinde yanıltıcı yüksek skorlar üreterek yanlış konum seçebilmektedir.
  * `TM_CCOEFF_NORMED` ve `TM_SQDIFF_NORMED` ise yerel ortalama ve enerji normalizasyonu yaptığı için en kararlı ve keskin tepe noktasını üretmiştir.

    * **Terminal Çıktısı:**
    ```text
    TM_SQDIFF          -> Konum (sol-ust): (66, 396), Skor: 19141.0000
    TM_SQDIFF_NORMED   -> Konum (sol-ust): (66, 396), Skor: 0.0002
    TM_CCORR           -> Konum (sol-ust): (396, 176), Skor: 84191776.0000
    TM_CCORR_NORMED    -> Konum (sol-ust): (66, 286), Skor: 0.9999
    TM_CCOEFF          -> Konum (sol-ust): (176, 176), Skor: 9637302.0000
    TM_CCOEFF_NORMED   -> Konum (sol-ust): (66, 396), Skor: 0.9991
    ```

---

## Görev 2: Fikstür Kontrolü ve Eşik Analizi (`gorev2_fikstur_kontrol.py`)

* **Çıktı Görselleri:** `sonuc_fikstur_A.png`, `sonuc_fikstur_B_08.png`, `sonuc_fikstur_B_06.png`
* **Detaylı Analiz:** `gorev2_fikstur_kontrol.md`
* **Bulgular ve Yorum:**
  * Eşik üzerindeki komşu piksellerin aynı parça üzerinde oluşturduğu çoklu kutular `cv2.dnn.NMSBoxes(..., nms_threshold=0.3)` ile tekilleştirilmiştir.
  * **`fikstur_A.png` (`esik = 0.80`):** 20 sağlam parça (`+0.999`), 3 boş cep (`+0.074`) ve 1 adet 90° ters parça (`+0.496`) **24 / 24 (%100)** doğrulukla ayrılmıştır.
  * **`fikstur_B.png` (`esik = 0.80` vs `0.60`):**
    * `esik = 0.80` iken **23 / 24** başarı elde edilmiştir; merkez deliği olmayan kusurlu parça `Cep (3,4)` (`+0.683`) ve 35° eğik parça `Cep (2,2)` (`+0.493`) kırmızıyla reddedilmiştir. Yalnızca 6° eğik olan `Cep (0,3)` (`+0.878`) eşik üstünde kalmıştır.
    * `esik = 0.60` yapıldığında ise `+0.683` skorlu merkez deliği eksik kusurlu parça yanlışlıkla `DOGRU` (`False Positive`) olarak onaylanmış ve başarı **22 / 24**'e düşmüştür.

---

## Görev 3: NumPy ile Sıfırdan `my_ssd` ve `my_ncc` (`gorev3_manuel_eslestirme.py`)

* **Terminal Çıktıları:**
  * `OpenCV SSD sure: 0.0255 sn` | `Benim SSD sure: 9.5034 sn` (~372 kat yavaş) | `SSD max fark: 4.0`
  * `OpenCV NCC sure: 0.0379 sn` | `Benim NCC sure: 22.1319 sn` (~584 kat yavaş) | `NCC max fark: 5.03e-05`
  * `Fikstur B SSD buldugu yer: (506, 286)`
  * `Fikstur B NCC buldugu yer: (506, 286), skor: 0.9597`
* **Yorum:**
  * `my_ncc` ile OpenCV `TM_CCOEFF_NORMED` arasındaki maksimum fark `5.03e-05` ile sıfıra yakındır. `SSD` farkının `4.0` görünmesi milyonlar mertebesindeki kare toplamlarında OpenCV'nin `float32` ile NumPy'ın `float64` yuvarlama hassasiyetinden kaynaklanmaktadır.
  * Python iç içe `for` döngüleri C++/SIMD optimizasyonlu OpenCV'ye göre yüzlerce kat yavaş çalışmaktadır.
  * `fikstur_B.png` üzerindeki eğimli ışık ve vinyet nedeniyle `my_ssd` yalnızca orta-sağdaki en aydınlık cebi (`506, 286`) düşük hatayla bulabilirken gölgeli köşelerdeki sağlam parçalarda parlaklık kayması yüzünden hatası büyür; `my_ncc` ise her pencereden ortalamayı çıkarıp normalize ettiği için ışık değişimlerinden etkilenmez.

---

## Görev 4: Konveyör Bandı Videosunda Parça Sayımı (`gorev4_video_sayim.py`)

* **Çıktı Videoları:** `cikti_kolay.mp4`, `cikti_zor.mp4`
* **Terminal Sonuçları (`esik = 0.72`):**
  * **`konveyor_kolay.mp4`:** **19 / 19** hedef parça doğru sayıldı.  
    Geçiş kareleri: `[115, 142, 177, 207, 241, 260, 284, 319, 344, 361, 394, 419, 439, 466, 497, 519, 545, 574, 598]`
  * **`konveyor_zor.mp4`:** **14 / 14** hedef parça doğru sayıldı; araya karışan **7 adet kare pul ve altıgen somunun tamamı elendi (0 yanlış sayım)**.  
    Geçiş kareleri: `[113, 124, 164, 192, 209, 242, 261, 292, 364, 396, 412, 443, 482, 573]`
* **Çift Sayımı Önleme Mantığı:** Ardışık karelerde merkez koordinat takibi yapılarak yalnızca daha önce sayılmamış (`sayildi == False`) ve bir önceki karede `x < 480` iken mevcut karede `x >= 480` konumuna geçen parçalar sayılmıştır.

---

## Görev 5: Eşik Analizi ve Şablonun Sahneye Özgü Olma Nedeni (`gorev5_esik_analizi.py`)

### 1. `konveyor_zor.mp4` Eşik Değerlendirme Tablosu

| Eşik | Toplam Sayım | Yakalanan Hedef (14) | Kaçan Hedef | Yanlış Pul/Somun (7) |
| :---: | :---: | :---: | :---: | :---: |
| **0.50** | 21 | 14 | 0 | 7 |
| **0.55** | 21 | 14 | 0 | 7 |
| **0.60** | 18 | 14 | 0 | 4 |
| **0.65** | 18 | 14 | 0 | 4 |
| **0.70** | 18 | 14 | 0 | 4 |
| **0.75** | 14 | 14 | 0 | 0 |
| **0.80** | 14 | 14 | 0 | 0 |
| **0.85** | 14 | 14 | 0 | 0 |
| **0.90** | 10 | 10 | 4 | 0 |

* **Eşik Yorumu:** `0.70` ve altında dairesel dış hatları benzeyen kare pul ve altıgen somunlar yanlışlıkla sayılmaya başlamakta; `0.90` seviyesinde ise  10 dönme ve gürültü nedeniyle 4 hedef parça kaçmaktadır. **`0.75 – 0.85` aralığı** sıfır hata ile en ideal çalışma bandıdır.

### 2. Fikstür Şablonunun (`sablon_parca.png`) Videoda Test Edilmesi

* **Test Sonucu:** Fikstür şablonunun `konveyor_zor.mp4` üzerindeki en yüksek skoru **`0.745`** çıkmış ve `0.72` eşiğinde 14 hedef parçadan yalnızca **`4`** tanesi yakalanabilmiştir.
* **Şablon Neden Arandığı Sahneden Kırpılmalıdır?**
  1. **Arka Plan Farkı:** Şablon penceresi yalnızca parçayı değil köşelerdeki arka plan piksellerini de içerir; fikstür açık renkli metal zemine sahipken video koyu gri bant zeminine sahiptir.
  2. **Ölçek Farkı:** Fikstür şablonu `68 × 68`, konveyör şablonu `66 × 66` pikseldir; standart şablon eşleştirme ölçek değişimine duyarlıdır.
  3. **Aydınlatma ve Gürültü Farkı:** İki sahnenin kontrast, bulanıklık ve sensör gürültüsü karakteristikleri farklıdır.