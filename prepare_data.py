import os
import cv2

RAW_DIR = "data/raw"
CARTOON_DIR = "data/cartoon"

os.makedirs(CARTOON_DIR, exist_ok=True)

def cartoonize(img):
    # 1. Smooth colors (effet peinture)
    for _ in range(2):
        img = cv2.pyrDown(img)
    for _ in range(2):
        img = cv2.pyrUp(img)

    img = cv2.bilateralFilter(img, 9, 300, 300)

    # 2. Détection des contours (style dessin)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        2
    )

    # 3. Combine contours + couleurs
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cartoon = cv2.bitwise_and(img, edges)

    # 4. Augmenter saturation (style animé)
    hsv = cv2.cvtColor(cartoon, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.multiply(hsv[:, :, 1], 1.3)
    cartoon = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cartoon = cv2.detailEnhance(cartoon, sigma_s=10, sigma_r=0.15)

    return cartoon