# 11. Hafta - Öznitelik Çıkarımı (Feature Extraction)

## Öznitelik Algoritmalarının Avantaj ve Dezavantajları

1. FAST (Features from Accelerated Segment Test)
   - Avantaj:Piksel çevresindeki çemberde parlaklık farkına baktığı için çok hızlıdır; gerçek zamanlı video işlemlerine uygundur.
   - Dezavantaj: Yakınlaştırma ve dönme rotasyon değişimlerine karşı dayanıksız, gürültüden kolay etkilenir.

2. BRIEF (Binary Robust Independent Elementary Features)
   - Avantaj: Anahtar nokta etrafındaki pikselleri ikili (0-1) karşılaştırdığı için çok az bellek kaplar
   - Dezavantaj: Tek başına köşe bulamaz (sadece tanımlayıcıdır); dönme ve ölçek değişimlerinde başarısız olur.

3. ORB (Oriented FAST and Rotated BRIEF)
   - Avantaj: FAST'in hızı ile yön bilgisi eklenmiş BRIEF'i birleştirir. SIFT'e göre çok daha hızlıdır, dönmeye dayanıklıdır ve ücretsizdir. SIFT önceden lisanslı olması sebebiyle makul bir çözüm olarak ortaya çıkmıştır. Ayrıca binary formatında çalışır bu sebepten gerçek zamanlı kameralarda veya robotlarda standarttır. 
   - Dezavantaj: Büyük ölçek (zoom) değişimlerinde SIFT kadar kararlı değildir.

4. HOG (Histogram of Oriented Gradients)
   - Avantaj: Görüntüyü hücrelere bölüp kenar yönelimlerini(yönlerini) saydığı için nesne silüetini ve formunu (özellikle yaya ve araç tespitinde) çok iyi yakalar.
   - Dezavantaj: Nesne döndüğünde veya boyutu çok değiştiğinde performansı düşer; yoğun hesaplama gerektirir.

5. SIFT (Scale-Invariant Feature Transform)
   - Avantaj: Ölçek (zoom), dönme ve kısmi ışık değişimlerine karşı en dayanıklı ve en kararlı öznitelik çıkarıcıdır.
   - Dezavantaj: 128 boyutlu ondalıklı (float) vektör ürettiği için yavaştır ve bellek maliyeti yüksektir. Önceden lisanslıydı. 16x16 bölgeyi 4x4 olacak şekilde 16 parçaya böler. 16 kutunun her birisinden gelen 8 vektörlü sayı ard arda eklenince 128 boyutlu bir vektöre sahip olır.

6. LBP (Local Binary Patterns)
   - **Avantaj: Doku (texture) analizinde çok başarılıdır, hesaplaması basittir ve ortam ışığının genel artış/azalışından etkilenmez. Parlaklık +/-50 de olsa fark yine aynı kalacaktır.
   - Dezavantaj: Nesnenin genel şeklini vermez, gürültüye ve büyük ölçek değişimlerine karşı hassastır.

7. Color Histogram (Renk Histogramı)
   - Avantaj: Dönme, ölçek ve bakış açısı değişimlerinden hiç etkilenmez; uygulanması en basit yöntemdir.
   - Dezavantaj: Renklerin resimdeki konum (uzamsal) bilgisini tamamen kaybeder ve aydınlatma değişimlerinden çok etkilenir.