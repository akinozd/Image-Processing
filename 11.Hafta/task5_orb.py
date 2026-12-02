import cv2

img = cv2.imread("input.jpg")
gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

orb = cv2.ORB_create(nfeatures=500)
anahtar_noktalar, tanimlayicilar = orb.detectAndCompute(gri, None)

sonuc = cv2.drawKeypoints(img, anahtar_noktalar, None, color=(0, 255, 0), flags=0)

cv2.imwrite("cikti_task5_orb.jpg", sonuc)
print("Task 5 bitti. Bulunan nokta:", len(anahtar_noktalar))