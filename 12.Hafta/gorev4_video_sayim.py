import cv2
import json
import numpy as np

sablon = cv2.imread("sablon_konveyor.png", 0)
h, w = sablon.shape


def video_say(video_yolu, json_yolu, cikti_yolu, esik=0.72):
    cap = cv2.VideoCapture(video_yolu)
    fps = cap.get(cv2.CAP_PROP_FPS)
    genislik = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    yukseklik = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(cikti_yolu, fourcc, fps, (genislik, yukseklik))

    cizgi_x = 480
    sayac = 0
    gecis_kareleri = []
    # Her eleman: [son_x, son_y, sayildi_mi, kayip_kare_sayisi]
    takip_listesi = []
    kare_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gri = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Sablon eslestirme ve esikleme
        skor_haritasi = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(skor_haritasi >= esik)

        kutular = []
        skorlar = []
        for x, y in zip(xs, ys):
            kutular.append([int(x), int(y), int(w), int(h)])
            skorlar.append(float(skor_haritasi[y, x]))

        # 2. NMS ile ust uste binen kutulari teke indir
        merkezler = []
        if len(kutular) > 0:
            indeksler = cv2.dnn.NMSBoxes(kutular, skorlar, esik, 0.3)
            if len(indeksler) > 0:
                for idx in np.array(indeksler).flatten():
                    bx, by, bw, bh = kutular[idx]
                    cx = bx + bw // 2
                    cy = by + bh // 2
                    merkezler.append((cx, cy))
                    # Bulunan hedef parcayi yesil kutu ile ciz
                    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

        # 3. Onceki karedeki parcalarla eslestir ve x = 480 gecisini say
        eslesen_indeksler = set()
        for cx, cy in merkezler:
            bulunan_idx = -1
            for i, nesne in enumerate(takip_listesi):
                if i in eslesen_indeksler:
                    continue
                if abs(cx - nesne[0]) < 25 and abs(cy - nesne[1]) < 20:
                    bulunan_idx = i
                    break

            if bulunan_idx != -1:
                eski_x, eski_y, sayildi, _ = takip_listesi[bulunan_idx]
                # Soldan saga cizgiyi tam bu karede gectiyse say
                if (not sayildi) and (eski_x < cizgi_x) and (cx >= cizgi_x):
                    sayac += 1
                    sayildi = True
                    gecis_kareleri.append(kare_no)

                takip_listesi[bulunan_idx] = [cx, cy, sayildi, 0]
                eslesen_indeksler.add(bulunan_idx)
            else:
                # Yeni giren parca
                takip_listesi.append([cx, cy, cx >= cizgi_x, 0])
                eslesen_indeksler.add(len(takip_listesi) - 1)

        # Ekrandan cikan eski kayitlari temizle
        yeni_takip = []
        for i, nesne in enumerate(takip_listesi):
            if i not in eslesen_indeksler:
                nesne[3] += 1
            if nesne[3] <= 3:
                yeni_takip.append(nesne)
        takip_listesi = yeni_takip

        # 4. Sayim cizgisini ve sayaci ekrana yazdir
        cv2.line(frame, (cizgi_x, 0), (cizgi_x, yukseklik), (0, 255, 255), 2)
        cv2.putText(frame, f"Sayac: {sayac}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(frame, f"Kare: {kare_no}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        out.write(frame)
        kare_no += 1

    cap.release()
    out.release()

    # Dogru cevap JSON ile karsilastir
    with open(json_yolu, "r", encoding="utf-8") as f:
        dogru_veri = json.load(f)

    print(f"\n=== {video_yolu} SONUCU ===")
    print("Bizim buldugumuz sayi:", sayac)
    print("Bizim gecis kareleri :", gecis_kareleri)
    print("Dogru cevap JSON     :", dogru_veri)


video_say("konveyor_kolay.mp4", "konveyor_kolay_dogru_cevap.json", "cikti_kolay.mp4", esik=0.72)
video_say("konveyor_zor.mp4", "konveyor_zor_dogru_cevap.json", "cikti_zor.mp4", esik=0.72)