import cv2
import numpy as np

img = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)
h, w = img.shape

n = 5
yari = n // 2
cikti = np.zeros((h, w), dtype=np.uint8)

for y in range(yari, h - yari):
    for x in range(yari, w - yari):
        hist = [0, 0, 0, 0, 0, 0, 0, 0]
        for ky in range(-yari, yari + 1):
            for kx in range(-yari, yari + 1):
                sele_id = int(img[y + ky, x + kx]) // 32
                hist[sele_id] += 1
        
        en_buyuk_sele = hist.index(max(hist))
        cikti[y, x] = en_buyuk_sele * 32

cv2.imwrite("cikti_task1_8sele.jpg", cikti)
print("Task 1 bitti.")