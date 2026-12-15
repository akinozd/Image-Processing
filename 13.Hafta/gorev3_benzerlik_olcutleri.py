import cv2
import numpy as np
import matplotlib.pyplot as plt
from gorev1_renk_histogram_roi import roileri_al
from gorev2_lbp_hog_diger_roi import tum_oznitelikleri_cikar


# --- SIFIRDAN YAZILAN VEKTOR YAKINLIK / UZAKLIK OLCUTLERI ---
def kosinus_benzerligi(v1, v2):
    # cos(theta) = (v1 . v2) / (||v1|| * ||v2||) -> 1.0'a yakin = cok benzer
    pay = np.sum(v1 * v2)
    payda = np.sqrt(np.sum(v1 ** 2)) * np.sqrt(np.sum(v2 ** 2)) + 1e-12
    return float(pay / payda)


def oklid_mesafesi(v1, v2):
    # L2 normu: sqrt(sum((v1 - v2)^2)) -> 0.0'a yakin = cok benzer
    return float(np.sqrt(np.sum((v1 - v2) ** 2)))


def manhattan_mesafesi(v1, v2):
    # L1 normu: sum(|v1 - v2|) -> 0.0'a yakin = cok benzer
    return float(np.sum(np.abs(v1 - v2)))


def ki_kare_uzakligi(v1, v2):
    # Histogramlar icin Chi-Square uzakligi -> 0.0'a yakin = cok benzer
    v1_poz = np.abs(v1)
    v2_poz = np.abs(v2)
    return float(0.5 * np.sum(((v1_poz - v2_poz) ** 2) / (v1_poz + v2_poz + 1e-12)))


if __name__ == "__main__":
    img = cv2.imread("input.jpg")
    roiler = roileri_al(img)

    vektorler = {}
    for isim, (x, y, w, h) in roiler.items():
        vektorler[isim] = tum_oznitelikleri_cikar(img[y:y+h, x:x+w])

    r1 = vektorler["ROI_1 (Referans)"]
    r2 = vektorler["ROI_2 (Benzer)"]
    r3 = vektorler["ROI_3 (Farkli)"]

    karsilastirmalar = [
        ("ROI_1 vs ROI_1 (Ozdes)",  r1, r1),
        ("ROI_1 vs ROI_2 (Benzer)", r1, r2),
        ("ROI_1 vs ROI_3 (Farkli)", r1, r3),
    ]

    oznitelik_turleri = ["Renk (192-D)", "LBP (256-D)", "HoG (8100-D)", "Diger/Hu+Ist (14-D)", "Birlesik (8562-D)"]

    print("=== GOREV 3: OZNITELIK VEKTORU BENZERLIK VE UZAKLIK KARSILASTIRMASI ===")
    print(f"{'Karsilastirma':<25} | {'Oznitelik':<20} | {'Kosinus':<8} | {'Oklid':<8} | {'Manhattan':<10} | {'Ki-Kare'}")
    print("-" * 92)

    grafik_verisi = {tur: [] for tur in oznitelik_turleri}

    for k_adi, va, vb in karsilastirmalar:
        for tur in oznitelik_turleri:
            cos_s = kosinus_benzerligi(va[tur], vb[tur])
            euc_d = oklid_mesafesi(va[tur], vb[tur])
            man_d = manhattan_mesafesi(va[tur], vb[tur])
            chi_d = ki_kare_uzakligi(va[tur], vb[tur])
            grafik_verisi[tur].append(cos_s)
            print(f"{k_adi:<25} | {tur:<20} | {cos_s:<8.4f} | {euc_d:<8.4f} | {man_d:<10.4f} | {chi_d:.4f}")
        print("-" * 92)

    x_ekseni = np.arange(len(oznitelik_turleri))
    genislik = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))

    for idx, (k_adi, _, _) in enumerate(karsilastirmalar):
        skorlar = [grafik_verisi[tur][idx] for tur in oznitelik_turleri]
        ax.bar(x_ekseni + idx * genislik, skorlar, width=genislik, label=k_adi)

    ax.set_xticks(x_ekseni + genislik)
    ax.set_xticklabels(oznitelik_turleri, rotation=15)
    ax.set_ylabel("Kosinus Benzerligi (1.0 = Ozdes)")
    ax.set_title("Farkli Oznitelik Vektorlerinin ROI Benzerlik Karsilastirmasi")
    ax.set_ylim(0, 1.12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("cikti_gorev3_benzerlik.png", dpi=150)
    plt.close()
    print("Cikti kaydedildi: cikti_gorev3_benzerlik.png")