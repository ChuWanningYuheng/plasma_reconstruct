import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.append(os.path.join(os.getcwd(), 'func'))
from projection_math import *
from coord_sys_transform import *
from find_ring_center import find_ring_center
# from get_chessboard_calibration import get_chessboard_calibration
from cut_image import *
def get_chessboard_calibration(chessboard_image, pattern_size, square_size_real):
    """
    Калибровка по шахматной доске с ручным выделением отрезка
    """
    # Создаем копию изображения для рисования
    chessboard_image = cv2.resize(chessboard_image, (800, 600))  # Фиксированный размер

    img_display = chessboard_image.copy()
    
    # Список для хранения точек
    points = []
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal points, img_display
        
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < 2:
                points.append((x, y))
                cv2.circle(img_display, (x, y), 5, (0, 0, 255), -1)
                
                if len(points) == 2:
                    # Рисуем линию между точками
                    cv2.line(img_display, points[0], points[1], (0, 255, 0), 2)
                    
                    # Вычисляем длину в пикселях
                    pixel_length = np.linalg.norm(np.array(points[0]) - np.array(points[1]))
                    cv2.putText(img_display, f"Length: {pixel_length:.1f} px", 
                               (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Создаем окно и устанавливаем обработчик мыши
    # Уменьшаем размер изображения для отображения
    # Уменьшаем изображение для удобства
    cv2.namedWindow("Select a line segment (click two points)")
    cv2.setMouseCallback("Select a line segment (click two points)", mouse_callback)
    
    print("Выберите отрезок для калибровки:")
    print("1. Кликните левой кнопкой мыши на первом конце отрезка")
    print("2. Кликните левой кнопкой мыши на втором конце отрезка")
    print("3. Нажмите 'Space' для продолжения или 'Esc' для отмены")
    
    while True:
        cv2.imshow("Select a line segment (click two points)", img_display)
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # Esc - отмена
            cv2.destroyAllWindows()
            return None
        elif key == 32:  # Space - продолжить
            if len(points) == 2:
                cv2.destroyAllWindows()
                break
    
    # Запрашиваем реальный размер отрезка
    pixel_length = np.linalg.norm(np.array(points[0]) - np.array(points[1]))
    
    # Если square_size_real не None, используем его как подсказку
    if square_size_real:
        print(f"Длина отрезка в пикселях: {pixel_length:.2f}")
        print(f"Ожидаемый размер клетки: {square_size_real}")
        
        # Можем предложить пользователю ввести значение
        while True:
            try:
                user_input = input(f"Введите реальную длину отрезка в мм (по умолчанию {square_size_real}): ")
                if user_input.strip() == "":
                    real_length = square_size_real
                else:
                    real_length = float(user_input)
                break
            except ValueError:
                print("Пожалуйста, введите число")
    else:
        real_length = float(input(f"Введите реальную длину отрезка в мм: "))
    
    # Вычисляем масштаб
    pixel_to_real_scale = real_length / pixel_length
    
    print(f"Средняя длина отрезка: {pixel_length:.2f} пикселей")
    print(f"Реальная длина: {real_length:.2f} мм")
    print(f"Масштаб: 1 пиксель = {pixel_to_real_scale:.6f} мм")
    
    return {
        'pixel_to_real_scale': pixel_to_real_scale,
        'pixel_length': pixel_length,
        'real_length': real_length,
        'points': points
    }
# Загружаем калибровочные данные всех камер из папки (из предыдущего шага)
def load_all_cameras(calibration_folder="calibration_data"):
    """
    Загружает все камеры из папки calibration_data
    Возвращает словарь {camera_name: camera_data}
    """
    cameras = {}
    calibration_folder = Path(calibration_folder)
    
    for file_path in calibration_folder.glob("*.txt"):
        camera_data = parse_camera_file(str(file_path))
        cameras[camera_data['name']] = camera_data
    
    return cameras

# Функция парсинга файлов камер (как в предыдущем шаге)
def parse_camera_file(file_path):
    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    camera_name = Path(file_path).stem
    data = {'name': camera_name}
    current_matrix = None
    matrix_lines = []
    
    for line in lines:
        if line in ['K', 'R', 't']:
            if current_matrix and matrix_lines:
                if current_matrix == 't':
                    t_str = ' '.join(matrix_lines)
                    t_str = t_str.replace('[', '').replace(']', '').replace(',', '')
                    values = list(map(float, t_str.split()))
                    data['t'] = np.array(values)
                else:
                    flat_values = []
                    for matrix_line in matrix_lines:
                        flat_values.extend(map(float, matrix_line.split()))
                    data[current_matrix] = np.array(flat_values).reshape(3, 3)
            
            current_matrix = line
            matrix_lines = []
        else:
            matrix_lines.append(line)
    
    if current_matrix and matrix_lines:
        if current_matrix == 't':
            t_str = ' '.join(matrix_lines)
            t_str = t_str.replace('[', '').replace(']', '').replace(',', '')
            values = list(map(float, t_str.split()))
            data['t'] = np.array(values)
        else:
            flat_values = []
            for matrix_line in matrix_lines:
                flat_values.extend(map(float, matrix_line.split()))
            data[current_matrix] = np.array(flat_values).reshape(3, 3)
    
    if 'R' in data and 't' in data:
        data['pos'] = -data['R'].T @ data['t']
    
    return data

def process_images_with_multiple_cameras(images_folder, chessboard_folder, cameras_dict, 
                                       pattern_size, square_size_real,
                                       black_threshold=30, brightness_threshold=200, crop=True):
    """
    Обработка изображений с разными камерами
    
    Args:
        images_folder: папка с фотографиями candle (для каждой камеры свой файл)
        chessboard_folder: папка с калибровочными шахматными досками
        cameras_dict: словарь с данными камер из load_all_cameras()
        pattern_size: размер шахматной доски
        square_size_real: реальный размер клетки
    """
    results = {}
    
    # Для каждой камеры в словаре
    for camera_name, camera_data in cameras_dict.items():
        print(f"\n{'='*50}")
        print(f"Обработка камеры: {camera_name}")
        print(f"{'='*50}")
        
        # Пути к файлам для данной камеры
        image_path = os.path.join(images_folder, f"{camera_name}.jpg")
        chessboard_path = os.path.join(chessboard_folder, f"{camera_name}.jpg")
        
        # Проверяем существование файлов
        if not os.path.exists(image_path):
            print(f"  Предупреждение: не найден файл изображения {image_path}")
            continue
        
        if not os.path.exists(chessboard_path):
            print(f"  Предупреждение: не найден файл шахматной доски {chessboard_path}")
            continue
        
        # Обрабатываем изображение для данной камеры
        result = process_single_camera_image(
            image_path=image_path,
            chessboard_path=chessboard_path,
            camera_data=camera_data,
            pattern_size=pattern_size,
            square_size_real=square_size_real,
            black_threshold=black_threshold,
            brightness_threshold=brightness_threshold,
            crop=crop
        )
        
        if result:
            results[camera_name] = result
            print(f"  Успешно обработана камера {camera_name}")
    
    return results

def process_single_camera_image(image_path, chessboard_path, camera_data, 
                              pattern_size, square_size_real,
                              black_threshold=30, brightness_threshold=200, crop=True):
    """
    Обработка одиночного изображения с калибровкой
    """
    # Загружаем шахматную доску для калибровки
    chessboard_image = cv2.imread(chessboard_path)
    if chessboard_image is None:
        print(f"Не удалось загрузить калибровочное изображение: {chessboard_path}")
        return None
    
    # Калибровка по шахматной доске
    print("  Калибровка по шахматной доске...")
    calib_data = get_chessboard_calibration(chessboard_image, pattern_size, square_size_real)
    if calib_data is None:
        return None
    
    # Загружаем изображение для обработки
    image = cv2.imread(image_path)
    if image is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return None
    
    # Получаем параметры камеры
    K = camera_data.get('K')
    R = camera_data.get('R')
    t = camera_data.get('t')
    pos = camera_data.get('pos')
    
    if K is None or R is None or t is None:
        print(f"Отсутствуют калибровочные данные для камеры")
        return None
    
    # Совмещаем изображение с учетом калибровки
    images, pixel_to_real_scale, img_size, img_res, R_updated, t_updated, center, K_updated = align_rings_with_calibration(
        image_path, calib_data, K, R, t, 
        black_threshold, brightness_threshold, crop
    )
    
    if not images:
        return None
    
    result = {
        'original_image': image,
        'aligned_image': images[0] if images else None,
        'calib_data': calib_data,
        'img_size': img_size,
        'img_resolution': img_res,
        'R_original': R,
        't_original': t,
        'K_original': K,
        'camera_pos_original': pos,
        'R_updated': R_updated,
        't_updated': t_updated,
        'K_updated': K_updated,
        'center': center,
        'pixel_to_real_scale': pixel_to_real_scale,
        'camera_name': camera_data['name']
    }
    
    # Вычисляем обновленную позицию камеры
    if R_updated is not None and t_updated is not None:
        result['camera_pos_updated'] = -R_updated.T @ t_updated
    
    return result
def align_rings_with_calibration(image_path, chessboard_calib, K, R, t,
                                       black_threshold=30, brightness_threshold=200, crop=True):
    """
    Совмещение центра струи с правильными осями координат для ОДНОГО изображения
    Ручной выбор центра + фиксированная обрезка
    """
    # Загружаем изображение
    image = cv2.imread(image_path)
    if image is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return [], 0, (0, 0), (0, 0), R, t, None, K
    
    print(f"Обработка изображения: {os.path.basename(image_path)}")
    
    # Функция для ручного выбора центра
    def select_center_interactive(img, window_title="Выбор центра"):
        img_copy = img.copy()
        center = [None]
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                center[0] = (x, y)
                # Обновляем отображение
                img_display = img.copy()
                cv2.circle(img_display, (x, y), 5, (0, 0, 255), -1)
                cv2.line(img_display, (x-10, y), (x+10, y), (0, 0, 255), 2)
                cv2.line(img_display, (x, y-10), (x, y+10), (0, 0, 255), 2)
                cv2.putText(img_display, "Центр", (x+15, y-15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.imshow(window_title, img_display)
        
        cv2.namedWindow(window_title)
        cv2.setMouseCallback(window_title, mouse_callback)
        
        # Уменьшаем для удобства отображения
        h, w = img_copy.shape[:2]
        max_display_size = 800
        if w > max_display_size or h > max_display_size:
            scale = min(max_display_size / w, max_display_size / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img_display = cv2.resize(img_copy, (new_w, new_h))
            scale_factor = scale
            
            def mouse_callback_scaled(event, x_scaled, y_scaled, flags, param):
                x = int(x_scaled / scale_factor)
                y = int(y_scaled / scale_factor)
                if event == cv2.EVENT_LBUTTONDOWN:
                    center[0] = (x, y)
                    img_display_scaled = cv2.resize(img.copy(), (new_w, new_h))
                    center_scaled = (int(x * scale_factor), int(y * scale_factor))
                    cv2.circle(img_display_scaled, center_scaled, 5, (0, 0, 255), -1)
                    cv2.line(img_display_scaled, (center_scaled[0]-10, center_scaled[1]), 
                            (center_scaled[0]+10, center_scaled[1]), (0, 0, 255), 2)
                    cv2.line(img_display_scaled, (center_scaled[0], center_scaled[1]-10), 
                            (center_scaled[0], center_scaled[1]+10), (0, 0, 255), 2)
                    cv2.putText(img_display_scaled, "Центр", (center_scaled[0]+15, center_scaled[1]-15), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    cv2.imshow(window_title, img_display_scaled)
            
            cv2.setMouseCallback(window_title, mouse_callback_scaled)
            cv2.imshow(window_title, img_display)
        else:
            cv2.imshow(window_title, img_copy)
        
        print("  Кликните левой кнопкой мыши, чтобы установить центр")
        print("  Нажмите SPACE для подтверждения или ESC для отмены")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC - отмена
                cv2.destroyWindow(window_title)
                return None
            elif key == 32:  # SPACE - подтверждение
                cv2.destroyWindow(window_title)
                if center[0] is None:
                    print("  Центр не выбран!")
                    return None
                return center[0]
    
    # 1. Ручной выбор центра
    print("Ручной выбор центра:")
    center_original = select_center_interactive(image, "Выбор центра")
    if center_original is None:
        print("Центр не выбран!")
        # Используем автоматическое определение как fallback
        center_original = find_ring_center(image, brightness_threshold)
        if center_original is None:
            print("Не удалось определить центр автоматически!")
            return [], 0, (0, 0), (0, 0), R, t, None, K
        print(f"  Использован автоматический центр: {center_original}")
    
    # 2. Обрезка фиксированным прямоугольником
    if crop:
        print("\nОбрезка фиксированным прямоугольником:")
        
        # ФИКСИРОВАННЫЙ РАЗМЕР ПРЯМОУГОЛЬНИКА
        fixed_width = 600  # Ширина прямоугольника
        fixed_height = 860  # Высота прямоугольника
        
        print(f"Используется фиксированный размер: {fixed_width}x{fixed_height} пикселей")
        
        # Строим прямоугольник относительно центра
        # Центр должен быть на 1/10 высоты от нижней грани (9/10 над центром)
        x = int(center_original[0] - fixed_width / 2)  # центр по горизонтали
        y = int(center_original[1] - 0.94 * fixed_height)  # 1/10 высоты под центром
        
        # Проверяем границы изображения
        x = max(0, min(x, image.shape[1] - fixed_width))
        y = max(0, min(y, image.shape[0] - fixed_height))
        
        # Обрезаем изображение
        image_cropped = image[y:y+fixed_height, x:x+fixed_width]
        
        # Пересчитываем центр
        center_cropped = (center_original[0] - x, center_original[1] - y)
        
        print(f"  ROI: x={x}, y={y}, w={fixed_width}, h={fixed_height}")
        print(f"  Центр после обрезки: {center_cropped}")
        print(f"  Положение центра относительно высоты: {center_cropped[1]/fixed_height:.1%} от верха")
        
        # Обновляем матрицу K
        K_updated = K.copy()
        K_updated[0, 2] = K[0, 2] - x  # cx
        K_updated[1, 2] = K[1, 2] - y  # cy
        
        images = [image_cropped]
        center = center_cropped
    else:
        # Без обрезки
        images = [image]
        center = center_original
        K_updated = K
        x, y, fixed_width, fixed_height = 0, 0, image.shape[1], image.shape[0]
    
    # Обновляем параметры камеры
    t_updated = img_point_to_cam_sys(center, R, t, K_updated)
    R_updated = R
    
    # Получаем масштаб
    pixel_to_real_scale = chessboard_calib['pixel_to_real_scale']
    print(f"\nМасштаб: 1 пиксель = {pixel_to_real_scale:.6f} единиц")
    
    # Вычисляем размеры изображения
    if images:
        width, height = images[0].shape[1], images[0].shape[0]
        img_size = (pixel_to_real_scale * width, pixel_to_real_scale * height)
        img_res = (width, height)
        print(f"Размер изображения: {width}x{height} пикселей")
        print(f"Размер в реальных единицах: {img_size[0]:.2f}x{img_size[1]:.2f}")
        
        # Показываем результат на 1.5 секунды
        img_check = images[0].copy()
        cv2.circle(img_check, center, 5, (0, 0, 255), -1)
        cv2.imshow("Результат обработки", img_check)
        cv2.waitKey(1500)
        cv2.destroyAllWindows()
    else:
        img_size = (0, 0)
        img_res = (0, 0)
    
    print(f"Обработка завершена")
    print(f"Центр: {center}")
    print(f"Обновленная матрица K:")
    print(f"  cx: {K[0,2]} -> {K_updated[0,2]}")
    print(f"  cy: {K[1,2]} -> {K_updated[1,2]}")
    
    return images, pixel_to_real_scale, img_size, img_res, R_updated, t_updated, center, K_updated

# Вспомогательная функция для визуализации
def visualize_results(results_dict, save_folder="results_visualization__"):
    """
    Визуализация результатов обработки всех камер
    Сохраняет изображения в исходном разрешении без белых полей
    """
    os.makedirs(save_folder, exist_ok=True)
    
    for camera_name, result in results_dict.items():
        if result['aligned_image'] is None:
            print(f"  Пропуск {camera_name}: нет выровненного изображения")
            continue
        
        # Получаем обрезанное изображение
        aligned_image = result['aligned_image']
        
        # Получаем центр для рисования
        center = result['center']
        
        # Создаем копию изображения с отмеченным центром
        image_with_center = aligned_image.copy()
        
        # Рисуем центр (красный круг с перекрестием)
        center_x, center_y = int(center[0]), int(center[1])
        cv2.circle(image_with_center, (center_x, center_y), 10, (0, 0, 255), 2)  # Красный круг
        cv2.line(image_with_center, (center_x-15, center_y), (center_x+15, center_y), (0, 0, 255), 2)  # Горизонтальная линия
        cv2.line(image_with_center, (center_x, center_y-15), (center_x, center_y+15), (0, 0, 255), 2)  # Вертикальная линия
        
        # Добавляем текст с информацией о центре
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        text = f"Center: ({center_x}, {center_y})"
        text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
        text_x = 10
        text_y = 30
        
        # Фон для текста
        cv2.rectangle(image_with_center, 
                     (text_x, text_y - text_size[1] - 5), 
                     (text_x + text_size[0] + 10, text_y + 5), 
                     (255, 255, 255), -1)
        
        # Текст
        cv2.putText(image_with_center, text, (text_x + 5, text_y), 
                   font, font_scale, (0, 0, 0), font_thickness)
        
        # Сохраняем изображение с центром (в исходном разрешении)
        save_path = os.path.join(save_folder, f"{camera_name}_with_center.jpg")
        cv2.imwrite(save_path, image_with_center)
        print(f"  Изображение с центром сохранено: {save_path} ({aligned_image.shape[1]}x{aligned_image.shape[0]})")
        
        # Сохраняем чистое изображение без отметок
        clean_save_path = os.path.join(save_folder, f"{camera_name}_clean.jpg")
        cv2.imwrite(clean_save_path, aligned_image)
        print(f"  Чистое изображение сохранено: {clean_save_path} ({aligned_image.shape[1]}x{aligned_image.shape[0]})")
    
    # Создаем сводную таблицу результатов
    print("\nСводная таблица результатов:")
    print(f"{'Камера':<15} {'Размер (пикс)':<20} {'Центр (пикс)':<20} {'Позиция камеры':<30}")
    print("-" * 85)
    
    for camera_name, result in results_dict.items():
        if result['aligned_image'] is None:
            continue
            
        center = result['center']
        img_res = result['img_resolution']
        cam_pos = result.get('camera_pos_original', 'N/A')
        
        print(f"{camera_name:<15} {img_res[0]}x{img_res[1]:<19} ({center[0]:.1f}, {center[1]:.1f}):<19, {str(cam_pos):<30}")
    
