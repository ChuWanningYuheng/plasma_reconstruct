import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import sys
def get_chessboard_calibration(chessboard_image, pattern_size, square_size_real):
    """
    Калибровка по шахматной доске для получения масштаба
    """
    gray = cv2.cvtColor(chessboard_image, cv2.COLOR_BGR2GRAY)
    
    # Находим углы шахматной доски
    found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    
    if not found:
        print("Шахматная доска не найдена на калибровочном изображении!")
        return None
    
    # Уточняем углы
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_refined = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
    
    # Создаем объектные точки (в реальных единицах)
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2) * square_size_real
    
    # Находим углы в пикселях
    corners_pixels = corners_refined.reshape(-1, 2)
    
    # Вычисляем среднее расстояние между соседними углами в пикселях
    distances_pixels = []
    for i in range(pattern_size[1]):  # по строкам
        for j in range(pattern_size[0] - 1):  # по столбцам
            idx1 = i * pattern_size[0] + j
            idx2 = i * pattern_size[0] + j + 1
            dist = np.linalg.norm(corners_pixels[idx1] - corners_pixels[idx2])
            distances_pixels.append(dist)
    
    for i in range(pattern_size[1] - 1):  # по строкам
        for j in range(pattern_size[0]):  # по столбцам
            idx1 = i * pattern_size[0] + j
            idx2 = (i + 1) * pattern_size[0] + j
            dist = np.linalg.norm(corners_pixels[idx1] - corners_pixels[idx2])
            distances_pixels.append(dist)
    
    avg_pixel_distance = np.mean(distances_pixels)
    
    # Вычисляем масштаб: реальный размер / пиксельный размер
    pixel_to_real_scale = square_size_real / avg_pixel_distance
    
    print(f"Среднее расстояние между углами: {avg_pixel_distance:.2f} пикселей")
    print(f"Масштаб: 1 пиксель = {pixel_to_real_scale:.6f} реальных единиц")
    
    return {
        'pixel_to_real_scale': pixel_to_real_scale,
        'avg_pixel_distance': avg_pixel_distance,
        'corners': corners_refined,
        'obj_points': objp
    }


    
    
    # Fallback: центр изображения
    height, width = image.shape[:2]
    return (width // 2, height // 2)