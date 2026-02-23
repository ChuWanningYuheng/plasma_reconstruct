import cv2
import numpy as np
import math
import os

# === ПУТИ К ИЗОБРАЖЕНИЯМ ===
image_files = ["/mnt/data/IMG_8700.jpeg", 
               "/mnt/data/IMG_8701.jpeg", 
               "/mnt/data/IMG_8702.jpeg"]

# === ЗАГРУЗКА ИЗОБРАЖЕНИЙ ===
images = [cv2.imread(f) for f in image_files]
centers = []

# === НАХОЖДЕНИЕ ЦЕНТРА ДВИГАТЕЛЯ ===
def find_engine_center(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 7)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
                               param1=50, param2=30, minRadius=30, maxRadius=150)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for c in circles[0, :]:
            x, y, r = c
            return (x, y)
    return (image.shape[1] // 2, image.shape[0] // 2)  # fallback

for img in images:
    centers.append(find_engine_center(img))

# === ВЫРАВНИВАНИЕ ИЗОБРАЖЕНИЙ ===
base_center = centers[0]
height, width = images[0].shape[:2]
aligned = []

for i, img in enumerate(images):
    dx = base_center[0] - centers[i][0]
    dy = base_center[1] - centers[i][1]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(img, M, (width, height))
    aligned.append(shifted)

# === СОЗДАНИЕ СОВМЕЩЕННОГО ИЗОБРАЖЕНИЯ ===
blended = np.zeros_like(aligned[0], dtype=np.float32)
for img in aligned:
    blended += img.astype(np.float32) / len(aligned)
blended = np.clip(blended, 0, 255).astype(np.uint8)
cv2.imwrite("/mnt/data/blended_result.jpg", blended)

# === АНАЛИЗ ОТКЛОНЕНИЯ СТРУИ ===
def analyze_thrust(img, center, idx):
    img_copy = img.copy()
    x0, y0 = center

    # Ось двигателя (горизонтальная линия)
    cv2.line(img_copy, (x0 - 100, y0), (x0 + 300, y0), (0, 255, 0), 2)

    # Поиск центра струи (по синему каналу)
    blue = img[:, :, 0]
    _, thresh = cv2.threshold(blue, 40, 255, cv2.THRESH_BINARY)
    M = cv2.moments(thresh)
    if M["m00"] > 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        # Линия струи
        cv2.line(img_copy, (x0, y0), (cx, cy), (0, 0, 255), 2)
        # Расчёт угла
        dx = cx - x0
        dy = cy - y0
        angle = math.degrees(math.atan2(dy, dx))
        cv2.putText(img_copy, f"Angle: {angle:.2f} deg", (x0 + 10, y0 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        cv2.putText(img_copy, "No flame detected", (x0 + 10, y0 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    out_path = f"/mnt/data/annotated_{idx}.jpg"
    cv2.imwrite(out_path, img_copy)

# === АНАЛИЗ КАЖДОГО ИЗОБРАЖЕНИЯ ===
for i in range(3):
    analyze_thrust(aligned[i], base_center, i)  # сохраняется в annotated_0.jpg и т.д.

print("Готово! Сохранены файлы: blended_result.jpg, annotated_0.jpg, annotated_1.jpg, annotated_2.jpg")
