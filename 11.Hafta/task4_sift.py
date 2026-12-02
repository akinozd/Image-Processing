import cv2

img = cv2.imread("input.jpg")
gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()
anahtar_noktalar, tanimlayicilar = sift.detectAndCompute(gri, None)

sonuc = cv2.drawKeypoints(
    img,
    anahtar_noktalar,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

cv2.imwrite("cikti_task4_sift.jpg", sonuc)
print("Task 4 bitti. Bulunan nokta:", len(anahtar_noktalar))