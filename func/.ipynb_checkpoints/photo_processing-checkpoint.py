import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.join(os.getcwd(), 'func'))
from projection_math import *
from coord_sys_transform import *
from find_ring_center import find_ring_center
from get_chessboard_calibration import get_chessboard_calibration
from cut_image import *

def align_rings_with_calibration(image_paths, chessboard_calib, K, R, t, 
                               black_threshold=30, brightness_threshold=200, crop = False):
    """
    Совмещение центров струи с правильными осями координат
    """
    all_centers = []
    images = []
    scale_factors = []
    
    print("Поиск центров на изображениях исходного размера...")
    start_points = []
    end_points = []
    for i, image_path in enumerate(image_paths):
        print(f"  Обработка {i+1}/{len(image_paths)}: {os.path.basename(image_path)}")
        
        image = cv2.imread(image_path)
        if image is None:
            continue
        start_point, end_point, largest_ellipse = find_light_ellipse_contour(image)
        # plot_cut_zone(image, start_point, end_point, largest_ellipse)
        start_points.append(start_point)
        end_points.append(end_point)
        images.append(image)
        scale_factors.append(1)
        
        # НАХОДИМ ЦЕНТР НА ИСХОДНОМ ИЗОБРАЖЕНИИ БЕЗ ОБРЕЗКИ
        center_original = find_ring_center(image, brightness_threshold)
        all_centers.append(center_original)
        
        print(f"    Размер: {image.shape[1]}x{image.shape[0]}, Центр: {center_original}")
    
    if not images:
        print("Не найдено подходящих изображений!")
        return [], [], 0, (0, 0), (0, 0), R, t
    zone_height = abs(end_point[1] - start_point[1])
    y_min = int(min([pt[1] for pt in start_points if pt is not None]) - zone_height/2)
    y_max = int(max([pt[1] for pt in end_points if pt is not None]) + zone_height/2)
    # Находим размеры первого изображения (все изображения предполагаются одного размера)
    img_res = (images[0].shape[1], images[0].shape[0])
    print(f"Размер изображений: {img_res[0]}x{img_res[1]}")
    
    # Находим медианное положение центра
    centers_array = np.array(all_centers)
    median_center = np.median(centers_array, axis=0).astype(int)

    
    if images and all_centers:
        demo_image = images[0].copy()
        demo_center = all_centers[0]  # Используем оригинальные координаты центр
        t_updated = img_point_to_cam_sys(demo_center, R, t, K)
        R_updated = R
    else:
        return None, None, None, None, None, None, None
    pixel_to_real_scale = chessboard_calib['pixel_to_real_scale']
    print(f"Базовый масштаб из калибровки: 1 пиксель = {pixel_to_real_scale:.6f} единиц")    
    if images:
        width, height = images[0].shape[1], images[0].shape[0]
        print(f"Размеры вычислительной области: {pixel_to_real_scale*width:.3f} x {pixel_to_real_scale*height:.3f} реальных единиц")
        img_size = (pixel_to_real_scale*width, pixel_to_real_scale*height)
        images_copy = []  
        #Если мы хотим обрезать фотографию
        if crop:
            x_center, y_center = demo_center
            y_center_ = y_center - y_min
            print(y_center_)
            demo_center = (x_center, y_center_)
            for image in images: 
                image_height_start = image.shape[1]
                image = image[y_min:y_max, :]
                width, height = image.shape[1], image.shape[0]
                img_size = (pixel_to_real_scale*width, pixel_to_real_scale*height)
                img_res = (image.shape[1], image.shape[0])
                K[0][2] = width/2
                K[1][2] = height/2
                images_copy.append(image)
                img_pl = image.copy()
                point_radius = 5            # Размер точки
                point_color = (0, 0, 255)   # Красный цвет в BGR
                point_thickness = -1        # Заливка (делает круг сплошной точкой)
                # Рисуем точку на копии изображения img_pl
                # cv2.circle(изображение, центр (x, y), радиус, цвет BGR, толщина)
                # cv2.circle(img_pl, demo_center, point_radius, point_color, point_thickness)
                
                # # Отображение результата (опционально)
                # cv2.imshow("Image with Point", img_pl)
                # cv2.waitKey(0)
            images = images_copy
            
                
    else:
        img_size = (0, 0)
    
    return images, pixel_to_real_scale, img_size, img_res, R_updated, t_updated, demo_center, K


    
def process_folder_with_calibration(folder_path, chessboard_image_path, pattern_size, 
                                  square_size_real, K, R, t, output_size=None, 
                                  black_threshold=30, brightness_threshold=200, crop = False):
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
    images, pixel_to_real_scale, img_size, img_res, R_updated, t_updated, center, K = align_rings_with_calibration(
        image_paths, calib_data, K, R, t, black_threshold, brightness_threshold, crop
    )
    
    print(f"Успешно обработано {len(images)} изображений")
    
    # Сохраняем результаты
    output_folder = os.path.join(folder_path, "calibrated_results")
    os.makedirs(output_folder, exist_ok=True)
    
    # Сохраняем выровненные изображения
    for i, img in enumerate(images):
        filename = f"aligned_calibrated_{image_names[i]}"
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, img)
    
    return images, calib_data, img_size, img_res, R_updated, t_updated, center, pixel_to_real_scale, K