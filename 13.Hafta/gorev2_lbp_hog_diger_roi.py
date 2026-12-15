import cv2
import numpy as np
import matplotlib.pyplot as plt
from gorev1_renk_histogram_roi import roileri_al, renk_histogram_vektoru


def lbp_vektoru(roi_gri):
    # 8-komsu Local Binary Pattern (LBP) sifirdan hesaplama -> 256-D vektor
    merkez = roi_gri[1:-1, 1:-1]
    komsular = [
        roi_gri[0:-2, 0:-2],  # sol-ust
        roi_gri[0:-2, 1:-1],  # ust
        roi_gri[0:-2, 2:],    # sag-ust
        roi_gri[1:-1, 2:],    # sag
        roi_gri[2:,   2:],    # sag-alt
        roi_gri[2:,   1:-1],  # alt
        roi_gri[2:,   0:-2],  # sol-alt
        roi_gri[1:-1, 0:-2],  # sol
    ]
    lbp_harita = np.zeros_like(merkez, dtype=np.uint8)
    for bit, komsu in enumerate(komsular):
        lbp_harita |= ((komsu >= merkez).astype(np.uint8) << bit)

    hist, _ = np.histogram(lbp_harita.ravel(), bins=256, range=(0, 256))
    vektor = hist.astype(np.float64)
    vektor /= (np.linalg.norm(vektor) + 1e-10)
    return vektor, lbp_harita


def hog_vektoru(roi_gri):
    # Sifirdan HoG: 128x128 pencere, 8x8 hucre, 2x2 blok, 9 yon -> 15x15x36 = 8100-D
    roi_128 = cv2.resize(roi_gri, (128, 128)).astype(np.float64)
    gx = cv2.Sobel(roi_128, cv2.CV_64F, 1, 0, ksize=1)
    gy = cv2.Sobel(roi_128, cv2.CV_64F, 0, 1, ksize=1)

    siddet = np.hypot(gx, gy)
    aci = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    # 16x16 hucrenin her biri icin 9 yonlu agirlikli histogram
    hucre_hist = np.zeros((16, 16, 9), dtype=np.float64)
    for hy in range(16):
        for hx in range(16):
            h_siddet = siddet[hy*8:(hy+1)*8, hx*8:(hx+1)*8]
            h_aci = aci[hy*8:(hy+1)*8, hx*8:(hx+1)*8]
            hist, _ = np.histogram(h_aci, bins=9, range=(0.0, 180.0), weights=h_siddet)
            hucre_hist[hy, hx] = hist

    # 2x2 hucrelik bloklarda L2 normalizasyonu (15x15 blok)
    bloklar = []
    for by in range(15):
        for bx in range(15):
            blok = hucre_hist[by:by+2, bx:bx+2].ravel()
            blok = blok / np.sqrt(np.sum(blok ** 2) + 1e-10)
            bloklar.append(blok)

    vektor = np.concatenate(bloklar)
    vektor /= (np.linalg.norm(vektor) + 1e-10)
    return vektor


def diger_oznitelikler_vektoru(roi_gri):
    # 1) 7 adet Hu Momenti (log donusumlu, olcek/donme degismez sekil oznitelikleri)
    momentler = cv2.moments(roi_gri)
    hu = cv2.HuMoments(momentler).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    hu_log /= (np.linalg.norm(hu_log) + 1e-10)

    # 2) 7 adet Istatistiksel Doku ve Kenar Ozniteligi
    pikseller = roi_gri.astype(np.float64).ravel()
    ort = np.mean(pikseller)
    std = np.std(pikseller) + 1e-10
    carpiklik = np.mean(((pikseller - ort) / std) ** 3)
    basiklik = np.mean(((pikseller - ort) / std) ** 4)

    olasilik = np.histogram(roi_gri.ravel(), bins=256, range=(0, 256))[0].astype(np.float64)
    olasilik /= (np.sum(olasilik) + 1e-10)
    entropi = -np.sum(olasilik * np.log2(olasilik + 1e-12))

    gx = cv2.Sobel(roi_gri, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_gri, cv2.CV_64F, 0, 1, ksize=3)
    gradyan_ort = np.mean(np.hypot(gx, gy))
    kenar_orani = np.mean(cv2.Canny(roi_gri, 80, 180) > 0)

    istatistik = np.array([
        ort / 255.0,
        std / 128.0,
        carpiklik,
        basiklik / 10.0,
        entropi / 8.0,
        gradyan_ort / 255.0,
        kenar_orani,
    ], dtype=np.float64)
    istatistik /= (np.linalg.norm(istatistik) + 1e-10)

    vektor = np.concatenate([hu_log, istatistik])
    vektor /= (np.linalg.norm(vektor) + 1e-10)
    return vektor


def tum_oznitelikleri_cikar(roi_bgr):
    roi_gri = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    v_renk = renk_histogram_vektoru(roi_bgr)
    v_lbp, lbp_harita = lbp_vektoru(roi_gri)
    v_hog = hog_vektoru(roi_gri)
    v_diger = diger_oznitelikler_vektoru(roi_gri)
    v_birlesik = np.concatenate([v_renk, v_lbp, v_hog, v_diger])
    v_birlesik /= (np.linalg.norm(v_birlesik) + 1e-10)
    return {
        "Renk (192-D)": v_renk,
        "LBP (256-D)": v_lbp,
        "HoG (8100-D)": v_hog,
        "Diger/Hu+Ist (14-D)": v_diger,
        "Birlesik (8562-D)": v_birlesik,
        "lbp_harita": lbp_harita,
    }


if __name__ == "__main__":
    img = cv2.imread("input.jpg")
    roiler = roileri_al(img)

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    print("=== GOREV 2: LBP, HoG VE DIGER OZNITELIK VEKTORLERI ===")

    for idx, (isim, (x, y, w, h)) in enumerate(roiler.items()):
        roi_bgr = img[y:y+h, x:x+w]
        sonuc = tum_oznitelikleri_cikar(roi_bgr)

        print(f"\n[{isim}]")
        for k in ["Renk (192-D)", "LBP (256-D)", "HoG (8100-D)", "Diger/Hu+Ist (14-D)", "Birlesik (8562-D)"]:
            v = sonuc[k]
            print(f"  {k:22s} -> Min: {np.min(v):.4f}, Max: {np.max(v):.4f}, Ort: {np.mean(v):.5f}")

        axes[idx, 0].imshow(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
        axes[idx, 0].set_title(f"{isim}")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(sonuc["lbp_harita"], cmap="gray")
        axes[idx, 1].set_title("LBP Doku Haritasi")
        axes[idx, 1].axis("off")

        axes[idx, 2].bar(range(256), sonuc["LBP (256-D)"], color="purple", width=1.0)
        axes[idx, 2].set_title("LBP Histogram Vektoru (256-D)")

        axes[idx, 3].plot(sonuc["HoG (8100-D)"][:150], color="darkorange")
        axes[idx, 3].set_title("HoG Vektoru (Ilk 150 / 8100)")

    plt.tight_layout()
    plt.savefig("cikti_gorev2_ozellikler.png", dpi=150)
    plt.close()
    print("\nCikti kaydedildi: cikti_gorev2_ozellikler.png")