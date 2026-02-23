import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.join(os.getcwd(), 'func'))
from projection_math import *

def shift_coordinate_system(R, t, new_origin_3d):
    """
    Переносит систему координат в новую точку с проверками
    """
    print(f"DEBUG: Смещение системы координат в точку {new_origin_3d}")
    
    # Преобразуем новые координаты начала в систему камеры
    new_origin_cam = R @ new_origin_3d.reshape(3, 1) + t.reshape(3, 1)
    
    # Новый вектор t (начало в новой точке)
    t_new = t.reshape(3, 1) + R @ new_origin_3d.reshape(3, 1)
    # t_new = new_origin_cam
    
    # Матрица вращения остается той же (ориентация не меняется)
    R_new = R.copy()
    
    print(f"DEBUG: Старые параметры - R: {R.shape}, t: {t.shape}")
    print(f"DEBUG: Новые параметры - R_new: {R_new.shape}, t_new: {t_new.shape}")
    print(f"DEBUG: Новое начало в системе камеры: {new_origin_cam.flatten()}")
    
    return R_new, t_new

def back_project_to_plane(point_2d, K, R, t, plane_z=0):
    """
    Обратное проецирование 2D точки в 3D на заданной плоскости
    """
    # Преобразуем точку в однородные координаты камеры
    point_2d_homogeneous = np.array([point_2d[0], point_2d[1], 1.0], dtype=np.float64)
    
    # Вычисляем луч в координатах камеры
    ray_camera = np.linalg.inv(K) @ point_2d_homogeneous
    
    # Убедимся, что ray_camera является 3D вектором
    if ray_camera.shape != (3,):
        ray_camera = ray_camera.flatten()
    
    # Преобразуем луч в мировую систему координат
    ray_world = R.T @ ray_camera
    
    # Убедимся, что ray_world является 3D вектором
    if ray_world.shape != (3,):
        ray_world = ray_world.flatten()
    
    # Положение камеры в мире
    t_reshaped = t.reshape(3, 1) if len(t.shape) == 1 else t
    cam_pos = -R.T @ t_reshaped
    cam_pos = cam_pos.flatten()
    
    # Находим параметр lambda для пересечения с plane_z
    if ray_world.shape[0] >= 3 and abs(ray_world[2]) > 1e-12:
        lambda_val = (plane_z - cam_pos[2]) / ray_world[2]
    else:
        # Луч параллелен плоскости, используем fallback
        lambda_val = 1.0
    
    # Вычисляем 3D точку
    point_3d = cam_pos + lambda_val * ray_world
    
    return point_3d
def debug_camera_chain(R, t, K, demo_center):
    """
    Отладочная функция для проверки цепочки преобразований камеры
    """
    print("=== ДЕБАГ ЦЕПОЧКИ КАМЕРЫ ===")
    
    # 1. Восстанавливаем исходное положение камеры
    cam_pos_original = get_camera_position_from_look_at(R, t)
    print(f"1. Исходное положение камеры: {cam_pos_original}")
    
    # 2. Определяем 3D положение центра струи
    plane_z = 0
    center_3d = back_project_to_plane(demo_center, K, R, t, plane_z=plane_z)
    print(f"2. Центр струи в 3D: {center_3d}")
    
    # 3. Применяем shift_coordinate_system
    R_shifted, t_shifted = shift_coordinate_system(R, t, center_3d)
    print(f"3. После shift_coordinate_system:")
    print(f"   R_shifted: {R_shifted}")
    print(f"   t_shifted: {t_shifted}")
    
    # 4. Восстанавливаем положение камеры в новой системе
    cam_pos_shifted = get_camera_position_from_look_at(R_shifted, t_shifted)
    print(f"4. Положение камеры в новой системе: {cam_pos_shifted}")
    
    # 5. Проверяем, куда смотрит камера в новой системе
    test_point = np.array([0, 0, 0])  # центр струи в новой системе
    test_in_cam = R_shifted @ test_point + t_shifted.flatten()
    print(f"5. Центр струи в системе камеры: {test_in_cam}")
    
    return R_shifted, t_shifted

def draw_coordinate_axes_corrected(image, K, R, t, axis_length, center_2d=None):
    """
    Рисует оси координат с правильным направлением из заданной точки
    """
    if center_2d is None:
        # Если центр не задан, используем центр изображения
        height, width = image.shape[:2]
        center_2d = (width // 2, height // 2)
    
    try:
        # ОПРЕДЕЛЯЕМ ПЛОСКОСТЬ ДВИГАТЕЛЯ - используем отрицательное значение для плоскости ниже камеры
        plane_z = -100.0  # Подберите это значение в зависимости от вашей установки
        
        print(f"=== НАЧАЛО ОТРИСОВКИ ОСЕЙ ===")
        print(f"DEBUG: Центр 2D: {center_2d}, plane_z: {plane_z}")
        print(f"DEBUG: Входные R: {R.shape}, t: {t.shape}")
        
        # Определяем 3D положение центра в плоскости двигателя
        center_3d = back_project_to_plane(center_2d, K, R, t, plane_z=plane_z)
        
        # Убедимся, что center_3d является 3D вектором
        if center_3d.shape != (3,):
            center_3d = np.array([0, 0, plane_z], dtype=np.float64)
        
        print(f"DEBUG: Центр 3D: {center_3d}")
        
        # ПЕРЕНОСИМ СИСТЕМУ КООРДИНАТ В ЦЕНТР СТРУИ
        R_centered, t_centered = shift_coordinate_system(R, t, center_3d)
        
        # Точки осей в НОВОЙ системе координат (начало в центре струи)
        points_3d = np.array([
            [0, 0, 0],           # начало координат (центр струи)
            [axis_length, 0, 0], # ось X (вправо)
            [0, -axis_length, 0], # ось Y (ВВЕРХ в изображении - исправлено!)
            [0, 0, axis_length]  # ось Z (от камеры)
        ], dtype=np.float64)
        
        print(f"DEBUG: points_3d:\n{points_3d}")
        
        # Преобразуем матрицу вращения в вектор вращения для cv2.projectPoints
        if R_centered.shape == (3, 3):
            rvec, _ = cv2.Rodrigues(R_centered.astype(np.float64))
        else:
            rvec = R_centered.astype(np.float64)
        
        # Убедимся, что rvec и t_centered имеют правильную форму и тип
        rvec = rvec.reshape(3, 1) if len(rvec.shape) == 1 else rvec
        t_centered = t_centered.reshape(3, 1) if len(t_centered.shape) == 1 else t_centered
        
        # Приводим все к float64 для OpenCV
        rvec = rvec.astype(np.float64)
        t_centered = t_centered.astype(np.float64)
        K = K.astype(np.float64)
        
        print(f"DEBUG: Параметры для projectPoints:")
        print(f"  rvec: {rvec.flatten()}")
        print(f"  t_centered: {t_centered.flatten()}")
        
        # Проецируем на изображение
        points_2d, _ = cv2.projectPoints(points_3d, rvec, t_centered, K, None)
        points_2d = points_2d.reshape(-1, 2)
        
        print(f"DEBUG: Проецированные точки 2D:\n{points_2d}")
        
        # === ПРОВЕРКА: проецируем обратно точку (0,0,0) - должна совпасть с центром ===
        test_point_3d = np.array([[0, 0, 0]], dtype=np.float64)
        test_point_2d, _ = cv2.projectPoints(test_point_3d, rvec, t_centered, K, None)
        test_point_2d = test_point_2d.reshape(-1, 2)[0]
        
        print(f"ПРОВЕРКА: Точка (0,0,0) проецируется в: {test_point_2d}")
        print(f"ПРОВЕРКА: Ожидаемый центр: {center_2d}")
        print(f"ПРОВЕРКА: Расхождение: {np.linalg.norm(test_point_2d - np.array(center_2d))}")
        
        # Рисуем оси
        origin = tuple(points_2d[0].astype(int))
        x_axis = tuple(points_2d[1].astype(int))
        y_axis = tuple(points_2d[2].astype(int))
        z_axis = tuple(points_2d[3].astype(int))
        
        # Рисуем линии осей
        cv2.arrowedLine(image, origin, x_axis, (0, 0, 255), 3)  # X - красный
        cv2.arrowedLine(image, origin, y_axis, (0, 255, 0), 3)  # Y - зеленый
        cv2.arrowedLine(image, origin, z_axis, (255, 0, 0), 3)  # Z - синий
        
        # Подписи осей
        cv2.putText(image, "X", x_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(image, "Y", y_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, "Z", z_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Подпись начала координат
        cv2.putText(image, f"Center ({center_2d[0]},{center_2d[1]})", 
                   (origin[0] + 10, origin[1] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Рисуем точку проверки
        cv2.circle(image, tuple(test_point_2d.astype(int)), 5, (255, 255, 0), -1)  # Желтая точка для проверки
        
        print(f"=== ЗАВЕРШЕНИЕ ОТРИСОВКИ ОСЕЙ ===")
        
        return image, R_centered, t_centered, points_2d
        
    except Exception as e:
        print(f"Ошибка при рисовании осей: {e}")
        import traceback
        traceback.print_exc()
        return image, R, t

def test_reprojection(image, K, R, t, test_points_3d, title="Тест репроекции"):
    """
    Тестирует корректность репроекции 3D точек в 2D
    """
    image_test = image.copy()
    
    # Преобразуем R в rvec
    if R.shape == (3, 3):
        rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    else:
        rvec = R.astype(np.float64)
    
    # Проецируем тестовые точки
    points_2d, _ = cv2.projectPoints(test_points_3d, rvec, t, K, None)
    points_2d = points_2d.reshape(-1, 2)
    
    # Рисуем точки
    for i, point in enumerate(points_2d):
        color = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0)][i % 4]
        cv2.circle(image_test, tuple(point.astype(int)), 8, color, -1)
        cv2.putText(image_test, f"P{i}", 
                   (int(point[0]) + 10, int(point[1]) + 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Показываем результат
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(image_test, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()
    
    print(f"{title}:")
    for i, (point_3d, point_2d) in enumerate(zip(test_points_3d, points_2d)):
        print(f"  Точка {i}: 3D {point_3d} -> 2D {point_2d}")

def align_rings_with_calibration(image_paths, chessboard_calib, K, R, t, output_size=None, 
                               black_threshold=30, brightness_threshold=200):
    """
    Совмещение центров струи с правильными осями координат
    БЕЗ обрезки изображений - используем исходный размер
    """
    all_centers = []
    images = []
    scale_factors = []
    
    print("Фаза 1: Поиск центров на изображениях исходного размера...")
    for i, image_path in enumerate(image_paths):
        print(f"  Обработка {i+1}/{len(image_paths)}: {os.path.basename(image_path)}")
        
        image = cv2.imread(image_path)
        if image is None:
            continue
        
        images.append(image)
        scale_factors.append(1)
        
        # НАХОДИМ ЦЕНТР НА ИСХОДНОМ ИЗОБРАЖЕНИИ БЕЗ ОБРЕЗКИ
        center_original = find_ring_center_robust(image, brightness_threshold)
        all_centers.append(center_original)
        
        print(f"    Размер: {image.shape[1]}x{image.shape[0]}, Центр: {center_original}")
    
    if not images:
        print("Не найдено подходящих изображений!")
        return [], [], 0, (0, 0), (0, 0), R, t
    
    # Находим размеры первого изображения (все изображения предполагаются одного размера)
    img_res = (images[0].shape[1], images[0].shape[0])
    print(f"Размер изображений: {img_res[0]}x{img_res[1]}")
    
    # Находим медианное положение центра
    centers_array = np.array(all_centers)
    median_center = np.median(centers_array, axis=0).astype(int)
    
    print("Фаза 2: Пропускаем совмещение - используем исходные изображения...")
    
    # ВОЗВРАЩАЕМ ИСХОДНЫЕ ИЗОБРАЖЕНИЯ БЕЗ ИЗМЕНЕНИЙ
    aligned_images = []
    final_scale_factors = []
    
    for i, image in enumerate(images):
        # Если задан output_size, изменяем размер и сохраняем коэффициент масштабирования
        scale_factor = 1.0
        if output_size:
            original_for_scale = image.copy()
            resized_image = cv2.resize(image, output_size)
            scale_factor = output_size[0] / original_for_scale.shape[1]
            aligned_images.append(resized_image)
        else:
            aligned_images.append(image)
        
        final_scale_factors.append(scale_factor)
        print(f"  Сохранено {i+1}/{len(images)}, масштаб: {scale_factor:.3f}")
    
    # Визуализация с правильными осями координат
    print("Фаза 3: Визуализация с осями координат...")
    
    # Берем первое изображение для демонстрации осей
    R_updated = R
    t_updated = t
    
    if images and all_centers:
        demo_image = images[0].copy()
        demo_center = all_centers[0]  # Используем оригинальные координаты центра
        
        print(f"\n=== ТЕСТ СТАРОЙ СИСТЕМЫ КООРДИНАТ ===")
        # Тестируем репроекцию в старой системе
        test_points_old = np.array([
            [0, 0, 0],
            [50, 0, 0],
            [0, -50, 0],
            [0, 0, 50]
        ], dtype=np.float64)
        
        test_reprojection(demo_image, K, R, t, test_points_old, "Тест старой системы координат")
        
        # Рисуем оси координат из центра струи
        axis_length = 50.0
        # Замените вызов draw_coordinate_axes_corrected на:
        R_updated, t_updated = debug_camera_chain(R, t, K, demo_center)
        image_with_axes, R_updated, t_updated, points_2d = draw_coordinate_axes_corrected(
            demo_image, K, R, t, axis_length, center_2d=demo_center
        )
        
        print(f"\n=== ТЕСТ НОВОЙ СИСТЕМЫ КООРДИНАТ ===")
        # Тестируем репроекцию в новой системе
        test_points_new = np.array([
            [0, 0, 0],           # Начало в центре струи
            [axis_length, 0, 0], # Ось X
            [0, -axis_length, 0], # Ось Y  
            [0, 0, axis_length]  # Ось Z
        ], dtype=np.float64)
        
        test_reprojection(image_with_axes, K, R_updated, t_updated, test_points_new, "Тест новой системы координат")
        
        # Показываем результат с осями
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(image_with_axes, cv2.COLOR_BGR2RGB))
        plt.title("Оси координат в центре струи (исходный размер)")
        plt.axis('off')
        plt.show()
    
    pixel_to_real_scale = chessboard_calib['pixel_to_real_scale']
    print(f"Базовый масштаб из калибровки: 1 пиксель = {pixel_to_real_scale:.6f} единиц")
    
    if images:
        width, height = images[0].shape[1], images[0].shape[0]
        print(f"Размеры вычислительной области: {pixel_to_real_scale*width:.3f} x {pixel_to_real_scale*height:.3f} реальных единиц")
        img_size = (pixel_to_real_scale*width, pixel_to_real_scale*height)
    else:
        img_size = (0, 0)
    
    return aligned_images, final_scale_factors, pixel_to_real_scale, img_size, img_res, R_updated, t_updated, points_2d

# Остальные функции остаются без изменений....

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

def extract_non_black_region_morphological(image, black_threshold=30, min_area=100):
    """
    Функция, которая обрезает всё, кроме струи двигателя
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Пороговая обработка
    _, mask = cv2.threshold(gray, black_threshold, 255, cv2.THRESH_BINARY)
    
    # Морфологические операции для очистки маски
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Находим контуры
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Фильтруем маленькие контуры
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
    
    if not filtered_contours:
        return None
    
    # Общий bounding rectangle для всех контуров
    all_points = np.vstack(filtered_contours)
    x, y, w, h = cv2.boundingRect(all_points)
    
    # Добавляем отступ
    margin = 5
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(image.shape[1] - x, w + 2 * margin)
    h = min(image.shape[0] - y, h + 2 * margin)
    
    # Вырезаем регион
    roi = image[y:y+h, x:x+w]
    
    return roi, (x, y, w, h), mask

def find_ring_center_robust(image, brightness_threshold=200):
    """
    Определение центра плазменной струи
    """
    original = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Находим яркие области (светящееся кольцо)
    _, bright_mask = cv2.threshold(gray, brightness_threshold, 255, cv2.THRESH_BINARY)
    
    # Морфологические операции для улучшения маски
    kernel = np.ones((5,5), np.uint8)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)
    
    # Находим контуры ярких областей
    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # Если не нашли ярких областей, используем всю не-черную область
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, adaptive_thresh = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(adaptive_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Берем самый большой контур
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Находим bounding rectangle и центр
        x, y, w, h = cv2.boundingRect(largest_contour)
        center = (x + w // 2, y + h // 2)
        
        # Также находим центр масс для большей точности
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            center_x = int(M["m10"] / M["m00"])
            center_y = int(M["m01"] / M["m00"])
            center = (center_x, center_y)
        
        return center
    
    # Fallback: центр изображения
    height, width = image.shape[:2]
    return (width // 2, height // 2)
def process_folder_with_calibration(folder_path, chessboard_image_path, pattern_size, 
                                  square_size_real, K, R, t, output_size=None, 
                                  black_threshold=30, brightness_threshold=200):
    """
    Полный процесс: калибровка + совмещение + измерения в реальных единицах
    """
    # Загружаем калибровочное изображение
    chessboard_image = cv2.imread(chessboard_image_path)
    if chessboard_image is None:
        print(f"Не удалось загрузить калибровочное изображение: {chessboard_image_path}")
        return None, None, (0, 0), (0, 0), R, t
    
    # Калибровка по шахматной доске
    print("Калибровка по шахматной доске...")
    calib_data = get_chessboard_calibration(chessboard_image, pattern_size, square_size_real)
    if calib_data is None:
        return None, None, (0, 0), (0, 0), R, t
    
    # Загружаем изображения для обработки
    image_names = [f for f in os.listdir(folder_path) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_paths = [os.path.join(folder_path, f) for f in image_names]
    
    if not image_paths:
        print("Не найдено изображений в папке")
        return None, None, (0, 0), (0, 0), R, t
    
    print(f"Найдено {len(image_paths)} изображений для обработки")
    
    # Совмещаем изображения с учетом калибровки
    aligned_images, scale_factors, pixel_to_real_scale, img_size, img_res, R_updated, t_updated, points_2d = align_rings_with_calibration(
        image_paths, calib_data, K, R, t, output_size, black_threshold, brightness_threshold
    )
    
    print(f"Успешно обработано {len(aligned_images)} изображений")
    
    # Сохраняем результаты
    output_folder = os.path.join(folder_path, "calibrated_results")
    os.makedirs(output_folder, exist_ok=True)
    
    # Сохраняем выровненные изображения
    for i, img in enumerate(aligned_images):
        filename = f"aligned_calibrated_{image_names[i]}"
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, img)
    
    return aligned_images, calib_data, img_size, img_res, R_updated, t_updated, points_2d