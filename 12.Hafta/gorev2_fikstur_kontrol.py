import cv2
import json
import numpy as np

sablon = cv2.imread("sablon_parca.png", cv2.IMREAD_GRAYSCALE)
h, w = sablon.shape


def fikstur_kontrol_et(goruntu_yolu, json_yolu, esik=0.8, kayit_adi=None):
    img_renkli = cv2.imread(goruntu_yolu)
    img_gri = cv2.cvtColor(img_renkli, cv2.COLOR_BGR2GRAY)

    with open(json_yolu, "r", encoding="utf-8") as f:
        veri = json.load(f)

    # 1. Sablon eslestirme (TM_CCOEFF_NORMED)
    skor_haritasi = cv2.matchTemplate(img_gri, sablon, cv2.TM_CCOEFF_NORMED)

    # 2. Esik uzerindeki tum adaylari bul
    ys, xs = np.where(skor_haritasi >= esik)
    kutular = []
    skorlar = []
    for x, y in zip(xs, ys):
        kutular.append([int(x), int(y), int(w), int(h)])
        skorlar.append(float(skor_haritasi[y, x]))

    # 3. NMS ile ust uste binen kopya kutulari temizle
    secilen_merkezler = []
    if len(kutular) > 0:
        indeksler = cv2.dnn.NMSBoxes(kutular, skorlar, score_threshold=esik, nms_threshold=0.3)
        if len(indeksler) > 0:
            for idx in np.array(indeksler).flatten():
                bx, by, bw, bh = kutular[idx]
                secilen_merkezler.append((bx + bw // 2, by + bh // 2, skorlar[idx]))

    print(f"\n{'='*65}")
    print(f"GORUNTU: {goruntu_yolu} | ESIK: {esik} | NMS SONRASI BULUNAN: {len(secilen_merkezler)}")
    print(f"{'='*65}")

    dogru_tespit_sayisi = 0

    # 4. 24 cebin tamamini JSON ile karsilastir ve ciz
    for cep in veri["cepler"]:
        cx, cy = cep["merkez_xy"]
        gercek_durum = cep["durum"]          # "dolu", "bos", "kusurlu"
        aci = cep.get("aci_derece", 0)       # Eger egik/ters ise aci degeri gelir

        # Gercek etiketi belirle
        if gercek_durum == "bos":
            gercek_etiket = "bos"
        elif gercek_durum == "kusurlu":
            gercek_etiket = "kusurlu"
        elif aci != 0:
            gercek_etiket = f"ters/egik ({aci} deg)"
        else:
            gercek_etiket = "dogru"

        # Bu cebin merkezine yakin (<= 15 px) bir NMS kutusu var mi?
        bulunan_skor = None
        for mx, my, mskor in secilen_merkezler:
            if np.hypot(mx - cx, my - cy) <= 15:
                bulunan_skor = mskor
                break

        # Cebin tam merkezindeki ham skor (0.6 vs 0.8 yorumu icin)
        ham_skor = skor_haritasi[cy - h // 2, cx - w // 2]

        sol_ust = (cx - w // 2, cy - h // 2)
        sag_alt = (cx + w // 2, cy + h // 2)

        if bulunan_skor is not None:
            # YESIL: Sistem "dogru parca var" dedi
            renk = (0, 220, 0)
            ekran_yazisi = f"DOGRU ({bulunan_skor:.2f})"
            sistem_karari = "dogru"
        else:
            # KIRMIZI: Sistem reddetti (bos, ters/egik veya kusurlu)
            renk = (0, 0, 255)
            ekran_yazisi = gercek_etiket.upper()
            sistem_karari = "reddedildi"

        # Sistem karari gercekle ortusuyor mu kontrol et
        basarili = (sistem_karari == "dogru" and gercek_etiket == "dogru") or (
            sistem_karari == "reddedildi" and gercek_etiket != "dogru"
        )
        if basarili:
            dogru_tespit_sayisi += 1

        cv2.rectangle(img_renkli, sol_ust, sag_alt, renk, 2)
        cv2.putText(
            img_renkli, ekran_yazisi, (sol_ust[0], sol_ust[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, renk, 1, cv2.LINE_AA
        )

        print(
            f"Cep ({cep['satir']},{cep['sutun']}) | "
            f"Gercek: {gercek_etiket:18s} | "
            f"Ham Skor: {ham_skor:+.3f} | "
            f"Karar: {sistem_karari:10s} [{'OK' if basarili else 'HATA'}]"
        )

    print(f"--> TOPLAM BASARI: {dogru_tespit_sayisi} / {veri['cep_sayisi']} cep dogru siniflandirildi.")

    if kayit_adi:
        cv2.imwrite(kayit_adi, img_renkli)


# 1) Fikstur A testi (esik = 0.8)
fikstur_kontrol_et("fikstur_A.png", "fikstur_A_dogru_cevap.json", esik=0.8, kayit_adi="sonuc_fikstur_A.png")

# 2) Fikstur B testi (esik = 0.8 ve esik = 0.6 karsilastirmasi)
fikstur_kontrol_et("fikstur_B.png", "fikstur_B_dogru_cevap.json", esik=0.8, kayit_adi="sonuc_fikstur_B_08.png")
fikstur_kontrol_et("fikstur_B.png", "fikstur_B_dogru_cevap.json", esik=0.6, kayit_adi="sonuc_fikstur_B_06.png")