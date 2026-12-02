import cv2
import numpy as np
from skimage.feature import hog

img = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)

ozellikler, hog_resim = hog(
    img,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    visualize=True
)

hog_uint8 = cv2.normalize(hog_resim, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite("cikti_task3_hog.jpg", hog_uint8)
print("Task 3 bitti.")