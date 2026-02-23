"""
manual_corner_labeler.py
Интерактивная утилита для ручной разметки углов шахматной доски.
"""

import cv2
import numpy as np
import os
import sys

# ========== КОНФИГУРАЦИЯ ==========
PATTERN_SIZE = (7, 7)  # Количество ВНУТРЕННИХ углов (cols, rows)
# ==================================



def manual_label_image(img):
    """
    Основная функция для ручной разметки одного изображения.
    """
=    print(f"Необходимо отметить {PATTERN_SIZE[0]*PATTERN_SIZE[1]} углов.")
    print("Инструкция:")
    print("  1. Кликайте на углы ПО ПОРЯДКУ: слева-направо, сверху-вниз.")
    print("  2. 'z' - отменить последнюю точку.")
    print("  3. 'c' - завершить разметку (после указания всех точек).")
    print("  4. 'q' или ESC - выйти без сохранения.\n")
    if img is None:
        print(f"Ошибка: не удалось загрузить {image_path}")
        return

    img_display = img.copy()
    points = []  # Список для хранения координат

    def mouse_callback(event, x, y, flags, param):
        nonlocal img_display, points
        if event == cv2.EVENT_LBUTTONDOWN:
            # Добавляем точку и рисуем её
            points.append((float(x), float(y)))
            cv2.circle(img_display, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(img_display, str(len(points)), (x+10, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.imshow('Manual Corner Labeler', img_display)
            print(f"Точка {len(points)}: ({x}, {y})")

    cv2.namedWindow('Manual Corner Labeler')
    cv2.setMouseCallback('Manual Corner Labeler', mouse_callback)
    cv2.imshow('Manual Corner Labeler', img_display)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('z'):  # Отмена последней точки
            if points:
                removed = points.pop()
                print(f"Точка {len(points)+1} удалена: {removed}")
                # Перерисовываем изображение
                img_display = img.copy()
                for i, (px, py) in enumerate(points):
                    cv2.circle(img_display, (int(px), int(py)), 5, (0, 0, 255), -1)
                    cv2.putText(img_display, str(i+1), (int(px)+10, int(py)-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.imshow('Manual Corner Labeler', img_display)
        elif key == ord('c'):  # Завершить
            expected_points = PATTERN_SIZE[0] * PATTERN_SIZE[1]
            if len(points) == expected_points:
                print(f"\nРазметка завершена. Сохранение {len(points)} точек...")
                # Сохраняем в файл
                base_name = os.path.splitext(image_path)[0]
                output_path = base_name + '_manual_corners.npz'
                np.savez(output_path, points=np.array(points, dtype=np.float32))
                print(f"Координаты сохранены в: {output_path}")
                cv2.destroyAllWindows()
                return True
            else:
                print(f"Ошибка: отмечено {len(points)} точек, а должно быть {expected_points}.")
                print("Продолжайте разметку или отмените (z).")
        elif key == ord('q') or key == 27:  # Выход
            print("Выход без сохранения.")
            cv2.destroyAllWindows()
            return False

