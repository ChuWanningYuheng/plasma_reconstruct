import cv2
import numpy as np
import os
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import sys

def find_light_ellipse_contour(img):
    """
    Находит эллипс двигателя и строит его малую ось (меньшую ось эллипса)
    """
    # Создаем копию для результата
    result_img = img.copy()
    
    # 1. Преобразование в оттенки серого
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Применение размытия для уменьшения шумов
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 3. Бинаризация изображения
    _, thresh = cv2.threshold(blur, 200, 255, cv2.THRESH_BINARY)
    
    # 4. Морфологические операции для улучшения контуров
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    
    # 5. Поиск контуров
    contours, hierarchy = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 6. Поиск самого большого эллипса
    largest_ellipse = None
    max_area = 0
    
    for contour in contours:
        if cv2.contourArea(contour) > 100 and len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            ellipse_area = np.pi * ellipse[1][0] * ellipse[1][1] / 4  # Площадь эллипса: π*a*b
            
            if ellipse_area > max_area:
                max_area = ellipse_area
                largest_ellipse = ellipse
    
    # Инициализируем точки для возврата
    start_point, end_point = None, None
    
    # 7. Если найден эллипс, рисуем его и вычисляем малую ось
    if largest_ellipse is not None:
        # Рисуем найденный эллипс
        cv2.ellipse(result_img, largest_ellipse, (0, 255, 0), 2)
        
        # Получаем параметры эллипса
        center, axes, angle = largest_ellipse
        
        # Определяем большую и малую оси
        width, height = axes
        
        # Определяем, какая ось является малой
        if width > height:
            # width - большая ось, height - малая
            major_length = width
            minor_length = height
            major_angle = angle  # угол большой оси (width)
            minor_angle = (angle + 90) % 180  # угол малой оси (перпендикулярно)
        else:
            # height - большая ось, width - малая
            major_length = height
            minor_length = width
            major_angle = (angle + 90) % 180  # угол большой оси
            minor_angle = angle  # угол малой оси (width)
        
        # Длина линии оси (используем большую полуось для видимости)
        axis_length = major_length
        
        # Вычисляем конечные точки БОЛЬШОЙ оси
        angle_rad = np.radians(major_angle)
        dx = axis_length * np.cos(major_angle)
        dy = axis_length * np.sin(major_angle)
        
        start_point = (int(center[0] - dx/2), int(center[1] - dy/2))
        end_point = (int(center[0] + dx/2), int(center[1] + dy/2))
        
        # Рисуем малую ось
        cv2.line(result_img, start_point, end_point, (0, 0, 255), 2)
        
        # Рисуем центр
        cv2.circle(result_img, (int(center[0]), int(center[1])), 5, (255, 0, 0), -1)
        
        # Выводим информацию
        print(f"Центр: {center}")
        print(f"Оси (width, height): {axes}")
        print(f"Угол width: {angle:.1f}°")
        print(f"Длина малой оси: {minor_length:.1f}")
        print(f"Угол малой оси: {minor_angle:.1f}°")

    
    return start_point, end_point, largest_ellipse

def plot_cut_zone(img, start_point, end_point, largest_ellipse):
    img_with_cut = img.copy()
    
    if largest_ellipse is not None:
        # Рисуем эллипс
        cv2.ellipse(img_with_cut, largest_ellipse, (0, 255, 0), 3)
    
    if start_point is not None and end_point is not None:
        # Рисуем малую ось
        cv2.line(img_with_cut, start_point, end_point, (0, 0, 255), 3)
        
        # Вся ширина изображения
        x_min = 0
        x_max = img.shape[1]  # ширина
        
        # Y-границы ИЗ УЖЕ ПОЛУЧЕННЫХ ТОЧЕК
        zone_height = abs(end_point[1] - start_point[1])
        y_min = int(start_point[1] - zone_height/3) # берем Y из start_point
        y_max = int(end_point[1] + zone_height/3)    # берем Y из end_point
        print(y_min)
        print(y_max)
        # Если нужно, чтобы y_min было меньше (верх), а y_max больше (низ)
        if y_min > y_max:
            y_min, y_max = y_max, y_min  # меняем местами
        
        # Рисуем прямоугольник на всю ширину
        cv2.rectangle(img_with_cut, 
                     (x_min, y_min), 
                     (x_max, y_max), 
                     (255, 255, 0),  # голубой цвет
                     2)              # толщина
        
        cut_zone = (x_min, y_min, x_max, y_max)
        # Уменьшаем изображение в 5 раз перед показом
        scale_factor = 0.2  # 1/5 = 0.2
        height, width = img_with_cut.shape[:2]
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        
        # Изменяем размер
        resized_img = cv2.resize(img_with_cut, (new_width, new_height))
        
        # Показываем
        cv2.imshow("Results", resized_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
