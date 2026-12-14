import cv2
import json
import numpy as np

sablon_konv = cv2.imread("sablon_konveyor.png", 0)
sablon_fikstur = cv2.imread("sablon_parca.png", 0)

with open("konveyor_zor_dogru_cevap.json", "r", encoding="utf-8") as f:
    dogru_veri = json.load(f)


def haritalari_cikar(video_yolu, sablon):
    cap = cv2.VideoCapture(video_yolu)
    haritalar = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gri = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        skor = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)
        haritalar.append(skor)
    cap.release()
    return haritalar


def esik_ile_say(haritalar, h, w, esik):
    cizgi_x = 480
    gecis_kareleri = []
    takip_listesi = []

    for kare_no, skor_haritasi in enumerate(haritalar):
        ys, xs = np.where(skor_haritasi >= esik)
        kutular = [[int(x), int(y), int(w), int(h)] for x, y in zip(xs, ys)]
        skorlar = [float(skor_haritasi[y, x]) for x, y in zip(xs, ys)]

        merkezler = []
        if len(kutular) > 0:
            indeksler = cv2.dnn.NMSBoxes(kutular, skorlar, esik, 0.3)
            if len(indeksler) > 0:
                for idx in np.array(indeksler).flatten():
                    bx, by, bw, bh = kutular[idx]
                    merkezler.append((bx + bw // 2, by + bh // 2))

        eslesen = set()
        for cx, cy in merkezler:
            bulunan_idx = -1
            for i, nesne in enumerate(takip_listesi):
                if i not in eslesen and abs(cx - nesne[0]) < 25 and abs(cy - nesne[1]) < 20:
                    bulunan_idx = i
                    break

            if bulunan_idx != -1:
                eski_x, eski_y, sayildi, _ = takip_listesi[bulunan_idx]
                if (not sayildi) and (eski_x < cizgi_x) and (cx >= cizgi_x):
                    sayildi = True
                    gecis_kareleri.append(kare_no)
                takip_listesi[bulunan_idx] = [cx, cy, sayildi, 0]
                eslesen.add(bulunan_idx)
            else:
                takip_listesi.append([cx, cy, cx >= cizgi_x, 0])
                eslesen.add(len(takip_listesi) - 1)

        yeni_takip = []
        for i, nesne in enumerate(takip_listesi):
            if i not in eslesen:
                nesne[3] += 1
            if nesne[3] <= 3:
                yeni_takip.append(nesne)
        takip_listesi = yeni_takip

    # Gecis karelerini dogru cevap JSON ile karsilastir (hedef vs square/hex)
    yakalanan_hedef = 0
    yanlis_pul_somun = 0
    for k in gecis_kareleri:
        eslesti = False
        for g in dogru_veri["gecisler"]:
            if abs(k - g["kare"]) <= 3:
                if g["tur"] == "hedef":
                    yakalanan_hedef += 1
                else:
                    yanlis_pul_somun += 1
                eslesti = True
                break
        if not eslesti:
            yanlis_pul_somun += 1

    return len(gecis_kareleri), yakalanan_hedef, yanlis_pul_somun


# 1) Zor videoda 0.50 - 0.90 arasi esik tablosu
haritalar_konv = haritalari_cikar("konveyor_zor.mp4", sablon_konv)
h_k, w_k = sablon_konv.shape

print(f"{'Esik':<6} | {'Toplam':<7} | {'Hedef (14)':<11} | {'Kacan Hedef':<12} | {'Yanlis Pul/Somun (7)'}")
print("-" * 65)
for esik in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
    toplam, hedef, yanlis = esik_ile_say(haritalar_konv, h_k, w_k, esik)
    print(f"{esik:<6.2f} | {toplam:<7d} | {hedef:<11d} | {14 - hedef:<12d} | {yanlis}")

# 2) Fikstur sablonunu (sablon_parca.png) zor videoda deneme
haritalar_fikstur = haritalari_cikar("konveyor_zor.mp4", sablon_fikstur)
h_f, w_f = sablon_fikstur.shape
en_yuksek_skor = max(np.max(m) for m in haritalar_fikstur)
toplam_f, _, _ = esik_ile_say(haritalar_fikstur, h_f, w_f, esik=0.72)

print("\n=== FIKSTUR SABLONU VIDEO TESTI ===")
print(f"Fikstur sablonunun videodaki en yuksek skoru: {en_yuksek_skor:.3f}")
print(f"Esik 0.72 iken sayilan parca sayisi           : {toplam_f}")