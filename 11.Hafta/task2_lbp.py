import cv2
import numpy as np
from skimage.feature import local_binary_pattern

img = cv2.imread("input.jpg", cv2.IMREAD_GRAYSCALE)

# P=8 komsu, R=1 yaricap
lbp = local_binary_pattern(img, P=8, R=1, method="default")
lbp_uint8 = lbp.astype(np.uint8)

cv2.imwrite("cikti_task2_lbp.jpg", lbp_uint8)
print("Task 2 bitti.")