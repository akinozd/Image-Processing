import cv2
import matplotlib.pyplot as plt

# 1. Goruntuleri gri seviye oku
fikstur = cv2.imread("fikstur_A.png", cv2.IMREAD_GRAYSCALE)
sablon = cv2.imread("sablon_parca.png", cv2.IMREAD_GRAYSCALE)
h, w = sablon.shape

# 2. Alti yontem listesi
yontemler = [
    ("TM_SQDIFF", cv2.TM_SQDIFF),
    ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED),
    ("TM_CCORR", cv2.TM_CCORR),
    ("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED),
    ("TM_CCOEFF", cv2.TM_CCOEFF),
    ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED),
]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.ravel()

for idx, (isim, metod) in enumerate(yontemler):
    # Skor haritasini hesapla (boyut: 463 x 683)
    skor_haritasi = cv2.matchTemplate(fikstur, sablon, metod)
    
    # En dusuk ve en yuksek skorlar ile koordinatlarini bul
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(skor_haritasi)
    
    # SQDIFF ailesinde en kucuk deger, digerlerinde en buyuk deger en iyi eslesmedir
    if metod in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
        en_iyi_konum = min_loc
        en_iyi_skor = min_val
    else:
        en_iyi_konum = max_loc
        en_iyi_skor = max_val
        
    print(f"{isim:18s} -> Konum (sol-ust): {en_iyi_konum}, Skor: {en_iyi_skor:.4f}")
    
    # Skor haritasini gorsellestir ve bulunan en iyi noktayi isaretle
    axes[idx].imshow(skor_haritasi, cmap="jet")
    axes[idx].plot(en_iyi_konum[0], en_iyi_konum[1], "wo", markersize=8, markeredgecolor="black")
    axes[idx].set_title(f"{isim}\nKonum: {en_iyi_konum} | Skor: {en_iyi_skor:.3f}")
    axes[idx].axis("off")

plt.tight_layout()
plt.savefig("gorev1_skor_haritalari.png", dpi=150)
plt.show()


    #TM_SQDIFF          -> Konum (sol-ust): (66, 396), Skor: 19141.0000
    #TM_SQDIFF_NORMED   -> Konum (sol-ust): (66, 396), Skor: 0.0002
    #TM_CCORR           -> Konum (sol-ust): (396, 176), Skor: 84191776.0000
    #TM_CCORR_NORMED    -> Konum (sol-ust): (66, 286), Skor: 0.9999
    #TM_CCOEFF          -> Konum (sol-ust): (176, 176), Skor: 9637302.0000
    #TM_CCOEFF_NORMED   -> Konum (sol-ust): (66, 396), Skor: 0.9991