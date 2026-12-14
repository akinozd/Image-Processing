import cv2
import numpy as np
import time

def my_ssd(img, tpl):
    img = img.astype(np.float64)
    tpl = tpl.astype(np.float64)
    H, W = img.shape
    h, w = tpl.shape
    sonuc = np.zeros((H - h + 1, W - w + 1))

    for i in range(H - h + 1):
        for j in range(W - w + 1):
            parca = img[i:i+h, j:j+w]
            sonuc[i, j] = np.sum((parca - tpl) ** 2)
    return sonuc

def my_ncc(img, tpl):
    img = img.astype(np.float64)
    tpl = tpl.astype(np.float64)
    H, W = img.shape
    h, w = tpl.shape
    sonuc = np.zeros((H - h + 1, W - w + 1))

    tpl_ort = tpl - np.mean(tpl)
    tpl_payda = np.sqrt(np.sum(tpl_ort ** 2))

    for i in range(H - h + 1):
        for j in range(W - w + 1):
            parca = img[i:i+h, j:j+w]
            parca_ort = parca - np.mean(parca)
            parca_payda = np.sqrt(np.sum(parca_ort ** 2))
            sonuc[i, j] = np.sum(parca_ort * tpl_ort) / (tpl_payda * parca_payda + 1e-10)
    return sonuc


imgA = cv2.imread("fikstur_A.png", 0)
sablon = cv2.imread("sablon_parca.png", 0)

# Sure ve piksel farki karsilastirmasi
t1 = time.time()
cv_ssd = cv2.matchTemplate(imgA, sablon, cv2.TM_SQDIFF)
print("OpenCV SSD sure:", time.time() - t1)

t1 = time.time()
benim_ssd = my_ssd(imgA, sablon)
print("Benim SSD sure:", time.time() - t1)
print("SSD max fark:", np.max(np.abs(cv_ssd - benim_ssd)))

t1 = time.time()
cv_ncc = cv2.matchTemplate(imgA, sablon, cv2.TM_CCOEFF_NORMED)
print("OpenCV NCC sure:", time.time() - t1)

t1 = time.time()
benim_ncc = my_ncc(imgA, sablon)
print("Benim NCC sure:", time.time() - t1)
print("NCC max fark:", np.max(np.abs(cv_ncc - benim_ncc)))

# Fikstur B uzerinde deneme
imgB = cv2.imread("fikstur_B.png", 0)
ssd_B = my_ssd(imgB, sablon)
ncc_B = my_ncc(imgB, sablon)

_, _, min_loc, _ = cv2.minMaxLoc(ssd_B)
_, max_val, _, max_loc = cv2.minMaxLoc(ncc_B)

print("Fikstur B SSD buldugu yer:", min_loc)
print("Fikstur B NCC buldugu yer:", max_loc, "skor:", max_val)