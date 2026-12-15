import cv2
import numpy as np
import matplotlib.pyplot as plt


def roileri_al(img):
    H, W = img.shape[:2]
    boyut = min(128, H // 3, W // 3)
    # ROI_1: Referans bolge, ROI_2: Yakin/benzer bolge, ROI_3: Farkli uzak bolge
    roiler = {
        "ROI_1 (Referans)": (W // 6, H // 6, boyut, boyut),
        "ROI_2 (Benzer)":   (W // 6 + boyut // 2, H // 6 + boyut // 3, boyut, boyut),
        "ROI_3 (Farkli)":   (W - boyut - W // 8, H - boyut - H // 8, boyut, boyut),
    }
    return roiler


def renk_histogram_vektoru(roi_bgr, bin_sayisi=32):
    # BGR (3 kanal) ve HSV (3 kanal) normalize histogramlarini birlestir -> 192-D vektor
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    parcalar = []

    for kanal in range(3):
        h_bgr = cv2.calcHist([roi_bgr], [kanal], None, [bin_sayisi], [0, 256]).flatten()
        h_bgr = h_bgr / (np.sum(h_bgr) + 1e-10)
        parcalar.append(h_bgr)

    araliklar = [180, 256, 256]
    for kanal in range(3):
        h_hsv = cv2.calcHist([roi_hsv], [kanal], None, [bin_sayisi], [0, araliklar[kanal]]).flatten()
        h_hsv = h_hsv / (np.sum(h_hsv) + 1e-10)
        parcalar.append(h_hsv)

    vektor = np.concatenate(parcalar).astype(np.float64)
    vektor /= (np.linalg.norm(vektor) + 1e-10)
    return vektor


if __name__ == "__main__":
    img = cv2.imread("input.jpg")
    if img is None:
        raise FileNotFoundError("input.jpg bulunamadi!")

    roiler = roileri_al(img)
    cizim = img.copy()
    renkler_bgr = [(0, 255, 0), (255, 200, 0), (0, 0, 255)]

    fig, axes = plt.subplots(3, 2, figsize=(13, 10))

    print("=== GOREV 1: ROI RENK HISTOGRAMI OZNITELIK VEKTORLERI ===")
    for idx, (isim, (x, y, w, h)) in enumerate(roiler.items()):
        roi = img[y:y+h, x:x+w]
        vektor = renk_histogram_vektoru(roi, bin_sayisi=32)

        cv2.rectangle(cizim, (x, y), (x + w, y + h), renkler_bgr[idx], 3)
        cv2.putText(cizim, isim, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renkler_bgr[idx], 2)

        print(f"{isim:18s} | Konum: ({x},{y},{w},{h}) | Boyut: {vektor.shape[0]} | L2 Norm: {np.linalg.norm(vektor):.4f} | Ilk 4: {np.round(vektor[:4], 4)}")

        for k_idx, (k_adi, k_renk) in enumerate(zip(["Blue", "Green", "Red"], ["b", "g", "r"])):
            axes[idx, 0].plot(vektor[k_idx*32:(k_idx+1)*32], color=k_renk, label=k_adi)
        axes[idx, 0].set_title(f"{isim} - BGR Kanal Histogramlari")
        axes[idx, 0].legend(loc="upper right")
        axes[idx, 0].grid(alpha=0.3)

        axes[idx, 1].bar(range(len(vektor)), vektor, color="teal", width=1.0)
        axes[idx, 1].set_title(f"{isim} - 192-D Renk Oznitelik Vektoru (BGR + HSV)")
        axes[idx, 1].grid(alpha=0.3)

    cv2.imwrite("cikti_gorev1_roiler.png", cizim)
    plt.tight_layout()
    plt.savefig("cikti_gorev1_renk_vektor.png", dpi=150)
    plt.close()
    print("Ciktilar kaydedildi: cikti_gorev1_roiler.png, cikti_gorev1_renk_vektor.png")