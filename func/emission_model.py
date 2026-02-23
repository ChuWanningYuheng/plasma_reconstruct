"""
Функция, задающая модель излучения плазменной струи 
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from math import pi
import sys
import os
import matplotlib.ticker as ticker
def emission_model(x, y, z, X, Y, Z, voxel_size):
    """
    Модель плазменной струи с одним пиком, вытянутым вдоль оси X.
    Струя имеет максимальную ширину в начале и постепенно сужается к концу.
    Поперечное сечение (ZY) - круг с угловой неравномерностью в интенсивности.
    """
    # Инициализация поля нулями
    emission = np.zeros_like(x)
    
    # Параметры струи
    x_start = 0   # Начало струи (мм)
    x_end = 1500  # Конец струи (мм)
    x_center = 130  # Центр струи для гауссовского профиля (мм)
    
    # Максимальный и минимальный радиусы струи
    R_max = 30.0      # Максимальный радиус в начале струи (мм)
    R_min = 10.0       # Минимальный радиус в конце струи (мм)
    
    # Ширина гауссовского профиля вдоль X
    sigma_x = 70.0   # Довольно большое значение для вытянутости
    
    # Параметры угловой неравномерности в плоскости ZY
    asym_strength = 0.4      # Сила асимметрии (0-1)
    asym_angle = np.pi/3     # Угол направления максимальной интенсивности
    asym_frequency = 3       # Частота угловой модуляции
    
    # Радиальное расстояние от оси струи
    r = np.sqrt(y**2 + z**2)
    
    # Угол в плоскости YZ
    theta = np.arctan2(z, y)
    
    # Нормализованная координата X для определения радиуса
    # От 0 в начале до 1 в конце
    x_norm = np.clip((x - x_start) / (x_end - x_start), 0, 1)
    
    # Текущий радиус: максимальный в начале, минимальный в конце
    # Линейное уменьшение радиуса
    R_current = R_max * (1 - x_norm) + R_min * x_norm
    
    # Осевой профиль: гаусс вдоль X с центром в x_center
    axial_profile = np.exp(-(x - x_center)**2 / (2 * sigma_x**2))
    
    # Радиальный профиль: 1 на оси, 0 на границе струи
    # Параболический профиль, плавно спадающий к краям
    radial_profile = np.zeros_like(r)
    mask_inside = r <= R_current
    radial_profile[mask_inside] = 1 - (r[mask_inside] / R_current[mask_inside])**2
    
    # Угловая неравномерность в плоскости ZY (основное изменение)
    # Создаем сложную асимметричную структуру:
    angular_factor = np.ones_like(r)
    if np.any(mask_inside):
        # 1. Основная асимметрия: максимум под углом asym_angle
        main_asym = 1 + asym_strength * np.cos(theta[mask_inside] - asym_angle)
        
        # 2. Вторичная модуляция: спиральная структура
        #    Зависит от радиуса и координаты X
        spiral_phase = 2 * np.pi * r[mask_inside] / R_current[mask_inside] + 5 * x_norm[mask_inside]
        spiral_mod = 0.8 + 0.2 * np.sin(spiral_phase)
        
        # 3. Высокочастотная угловая модуляция
        high_freq = 0.9 + 0.1 * np.cos(asym_frequency * theta[mask_inside])
        
        # 4. Радиальная зависимость асимметрии: сильнее на краях
        asym_radial = 1 - 0.3 * (r[mask_inside] / R_current[mask_inside])**2
        
        # 5. Осевая зависимость: асимметрия меняется вдоль струи
        asym_axial = 1 + 0.2 * np.sin(3 * np.pi * x_norm[mask_inside])
        
        # Комбинируем все компоненты
        angular_factor[mask_inside] = (main_asym * spiral_mod * high_freq * 
                                       asym_radial * asym_axial)
        
        # Нормализуем угловой фактор так, чтобы среднее = 1
        mean_angular = np.mean(angular_factor[mask_inside])
        if mean_angular > 0:
            angular_factor[mask_inside] = angular_factor[mask_inside] / mean_angular
    
    # Добавляем локальные неоднородности (турбулентность)
    # Используем детерминированный шум на основе координат
    turbulence = np.ones_like(r)
    if np.any(mask_inside):
        # Детерминированный шум для воспроизводимости
        np.random.seed(42)
        # Шум зависит от всех трех координат
        noise_phase = (0.1 * x[mask_inside] + 
                      0.2 * y[mask_inside] + 
                      0.15 * z[mask_inside])
        turbulence[mask_inside] = 0.9 + 0.2 * np.sin(noise_phase)
    
    # Итоговая интенсивность
    emission = axial_profile * radial_profile * angular_factor * turbulence
    
    # Нормализуем так, чтобы максимум был равен 1
    max_val = np.max(emission)
    if max_val > 0:
        emission = emission / max_val
    
    return emission
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as ticker

def emission_model_with_tilt(x, y, z, X, Y, Z, voxel_size, tilt_angle=5):
    """
    Модель плазменной струи с наклоном и неоднородностями.
    Струя имеет наклон 10-15° в плоскости XY и сложную внутреннюю структуру.
    
    Parameters:
    -----------
    x, y, z: array_like
        Координаты точек для расчета
    X, Y, Z: array_like
        Сетки координат
    voxel_size: float
        Размер вокселя (не используется напрямую, но оставлен для совместимости)
    tilt_angle: float
        Угол наклона струи в градусах (10-15°)
    
    Returns:
    --------
    emission: array_like
        Интенсивность излучения в каждой точке
    """
    # Инициализация поля нулями
    emission = np.zeros_like(x)
    
    # Параметры струи
    x_start = 0   # Начало струи (мм)
    x_end = 1500  # Конец струи (мм)
    x_center = 130  # Центр струи для гауссовского профиля (мм)
    
    # Максимальный и минимальный радиусы струи
    R_max = 30.0  # Максимальный радиус в начале струи (мм)
    R_min = 10.0  # Минимальный радиус в конце струи (мм)
    
    # Ширина гауссовского профиля вдоль X
    sigma_x = 70.0
    
    # Параметры угловой неравномерности
    asym_strength = 0.6  # Увеличиваем асимметрию
    asym_angle = np.pi/3
    asym_frequency = 4   # Увеличиваем частоту модуляции
    
    # ===== 1. НАКЛОН СТРУИ =====
    # Преобразуем угол наклона в радианы
    tilt_rad = np.radians(tilt_angle)
    
    # Смещаем координату Y в зависимости от X (наклон в плоскости XY)
    # Струя опускается вниз при движении по X
    y_tilt = y - np.tan(tilt_rad) * (x - x_start)
    
    # ===== 2. ОСЕВОЙ ПРОФИЛЬ С НЕОДНОРОДНОСТЯМИ =====
    # Базовый гауссовский профиль
    axial_profile = np.exp(-(x - x_center)**2 / (2 * sigma_x**2))
    
    # Добавляем модуляцию вдоль оси (неоднородности по длине)
    axial_modulation = 1 + 0.3 * np.sin(0.05 * x) * np.cos(0.03 * x)
    axial_profile = axial_profile * axial_modulation
    
    # ===== 3. РАДИАЛЬНЫЙ ПРОФИЛЬ С ИЗМЕНЯЮЩИМСЯ РАДИУСОМ =====
    # Нормализованная координата X
    x_norm = np.clip((x - x_start) / (x_end - x_start), 0, 1)
    
    # Текущий радиус с неоднородностями
    R_current_base = R_max * (1 - x_norm) + R_min * x_norm
    
    # Добавляем модуляцию радиуса вдоль струи
    radius_modulation = 1 + 0.2 * np.sin(0.1 * x) * np.sin(0.07 * x + 1.5)
    R_current = R_current_base * radius_modulation
    
    # Радиальное расстояние от оси струи (с учетом наклона)
    # Используем смещенную координату Y для учета наклона
    r = np.sqrt(y_tilt**2 + z**2)
    
    # Радиальный профиль (параболический)
    radial_profile = np.zeros_like(r)
    mask_inside = r <= R_current
    radial_profile[mask_inside] = 1 - (r[mask_inside] / R_current[mask_inside])**2
    
    # ===== 4. УГЛОВАЯ АСИММЕТРИЯ =====
    # Угол в плоскости YZ (с учетом наклона)
    theta = np.arctan2(z, y_tilt)
    
    angular_factor = np.ones_like(r)
    if np.any(mask_inside):
        # Основная асимметрия
        main_asym = 1 + asym_strength * np.cos(theta[mask_inside] - asym_angle)
        
        # Спиральная структура
        spiral_phase = 2 * np.pi * r[mask_inside] / R_current[mask_inside] + 5 * x_norm[mask_inside]
        spiral_mod = 0.7 + 0.3 * np.sin(spiral_phase)
        
        # Высокочастотная угловая модуляция
        high_freq = 0.85 + 0.15 * np.cos(asym_frequency * theta[mask_inside])
        
        # Радиальная зависимость
        asym_radial = 1 - 0.4 * (r[mask_inside] / R_current[mask_inside])**2
        
        # Осевая зависимость
        asym_axial = 1 + 0.3 * np.sin(3 * np.pi * x_norm[mask_inside])
        
        # Комбинация
        angular_factor[mask_inside] = (main_asym * spiral_mod * high_freq * 
                                      asym_radial * asym_axial)
        
        # Нормализация
        mean_angular = np.mean(angular_factor[mask_inside])
        if mean_angular > 0:
            angular_factor[mask_inside] = angular_factor[mask_inside] / mean_angular
    
    # ===== 5. ТУРБУЛЕНТНОСТЬ И НЕОДНОРОДНОСТИ =====
    turbulence = np.ones_like(r)
    if np.any(mask_inside):
        # Детерминированный шум для воспроизводимости
        np.random.seed(42)
        
        # Многочастотный шум для создания сложной структуры
        noise_phase1 = 0.1 * x[mask_inside] + 0.2 * y_tilt[mask_inside] + 0.15 * z[mask_inside]
        noise_phase2 = 0.05 * x[mask_inside] + 0.3 * y_tilt[mask_inside] + 0.1 * z[mask_inside]
        noise_phase3 = 0.15 * x[mask_inside] + 0.1 * y_tilt[mask_inside] + 0.25 * z[mask_inside]
        
        turbulence[mask_inside] = (0.8 + 0.2 * np.sin(noise_phase1) + 
                                  0.15 * np.cos(noise_phase2) + 
                                  0.1 * np.sin(noise_phase3))
    
    # ===== 6. ЛОКАЛЬНЫЕ СГУСТКИ =====
    # Создаем несколько локальных областей повышенной интенсивности
    blobs = np.ones_like(x)
    
    # Параметры сгустков
    n_blobs = 8
    blob_positions_x = np.linspace(x_start + 100, x_end - 100, n_blobs)
    blob_positions_y = -np.tan(tilt_rad) * (blob_positions_x - x_start)  # По линии наклона
    blob_positions_z = np.random.uniform(-10, 10, n_blobs)
    blob_intensities = np.random.uniform(1.3, 1.8, n_blobs)
    blob_sizes = np.random.uniform(15, 30, n_blobs)
    
    for bx, by, bz, intensity, size in zip(blob_positions_x, blob_positions_y, 
                                          blob_positions_z, blob_intensities, blob_sizes):
        # Расстояние до центра сгустка
        dist = np.sqrt((x - bx)**2 + (y_tilt - by)**2 + (z - bz)**2)
        # Гауссовский профиль сгустка
        blob = intensity * np.exp(-dist**2 / (2 * size**2))
        blobs += blob
    
    # Нормализуем сгустки, чтобы не превышать разумные значения
    blobs = np.clip(blobs, 1, 2)
    
    # ===== 7. ИТОГОВАЯ ИНТЕНСИВНОСТЬ =====
    emission = (axial_profile * radial_profile * angular_factor * 
               turbulence * blobs)
    
    # Добавляем случайные выбросы (spikes)
    if np.any(mask_inside):
        np.random.seed(43)
        spike_mask = np.random.random(len(emission[mask_inside])) < 0.02  # 2% точек
        emission[mask_inside][spike_mask] *= np.random.uniform(1.5, 2.5, np.sum(spike_mask))
    
    # Нормализуем так, чтобы максимум был равен 1
    max_val = np.max(emission)
    if max_val > 0:
        emission = emission / max_val
    
    return emission




# Альтернативная версия с большим количеством неоднородностей
def emission_model_turbulent(x, y, z, X, Y, Z, voxel_size, tilt_angle=5, turbulence_level=0.5):
    """
    Более турбулентная версия с большим количеством неоднородностей.
    
    Parameters:
    -----------
    turbulence_level: float (0-1)
        Уровень турбулентности/неоднородностей
    """
    # Инициализация
    emission = np.zeros_like(x)
    
    # Параметры струи
    x_start = 0
    x_end = 8000
    x_center = 130
    R_max = 50.0
    R_min = 10.0
    sigma_x = 70.0
    
    # Наклон
    tilt_rad = np.radians(tilt_angle)
    y_tilt = y - np.tan(tilt_rad) * (x - x_start)
    
    # Базовый осевой профиль
    axial_profile = np.exp(-(x - x_center)**2 / (2 * sigma_x**2))
    
    # Усиленная модуляция вдоль оси
    axial_mod_freq = np.linspace(0.02, 0.1, 5)  # Разные частоты
    axial_mod = np.ones_like(x)
    for freq in axial_mod_freq:
        axial_mod *= (1 + 0.15 * turbulence_level * np.sin(freq * x))
    axial_profile *= axial_mod
    
    # Радиальный профиль с флуктуациями
    x_norm = np.clip((x - x_start) / (x_end - x_start), 0, 1)
    R_current_base = R_max * (1 - x_norm) + R_min * x_norm
    
    # Сильная модуляция радиуса
    radius_mod = 1 + 0.3 * turbulence_level * (np.sin(0.08 * x) + 0.5 * np.sin(0.15 * x))
    R_current = R_current_base * radius_mod
    
    # Радиальное расстояние
    r = np.sqrt(y_tilt**2 + z**2)
    
    # Радиальный профиль
    radial_profile = np.zeros_like(r)
    mask_inside = r <= R_current
    radial_profile[mask_inside] = 1 - (r[mask_inside] / R_current[mask_inside])**2
    
    # Случайные флуктуации радиального профиля
    if np.any(mask_inside):
        np.random.seed(44)
        radial_fluct = 1 + 0.2 * turbulence_level * np.random.randn(np.sum(mask_inside))
        radial_fluct = np.clip(radial_fluct, 0.7, 1.3)
        radial_profile[mask_inside] *= radial_fluct
    
    # Угловая асимметрия
    theta = np.arctan2(z, y_tilt)
    angular_factor = np.ones_like(r)
    
    if np.any(mask_inside):
        # Сложная угловая зависимость
        angular_modes = [
            (1, 0.3),  # Основная гармоника
            (2, 0.2),  # Вторая гармоника
            (3, 0.15), # Третья гармоника
            (4, 0.1)   # Четвертая гармоника
        ]
        
        angular_factor[mask_inside] = 1
        for mode, strength in angular_modes:
            angular_factor[mask_inside] += (strength * turbulence_level * 
                                          np.cos(mode * theta[mask_inside] + 
                                                 np.random.random() * 2 * np.pi))
    
    # Турбулентность (3D шум Перлина)
    turbulence = np.ones_like(x)
    if np.any(mask_inside):
        # Простой 3D шум
        np.random.seed(45)
        noise_scale = 0.05
        
        # Генерируем 3D шум
        noise_x = np.sin(noise_scale * x[mask_inside] + 
                        0.5 * np.sin(noise_scale * 2 * x[mask_inside]))
        noise_y = np.cos(noise_scale * y_tilt[mask_inside] + 
                        0.3 * np.sin(noise_scale * 1.5 * y_tilt[mask_inside]))
        noise_z = np.sin(noise_scale * z[mask_inside] + 
                        0.7 * np.cos(noise_scale * 0.8 * z[mask_inside]))
        
        turbulence[mask_inside] = 0.8 + 0.4 * turbulence_level * (noise_x + noise_y + noise_z) / 3
    
    # Локальные сгустки (больше и разнообразнее)
    blobs = np.ones_like(x)
    n_blobs = int(15 * (1 + turbulence_level))
    
    blob_positions_x = np.random.uniform(x_start + 50, x_end - 50, n_blobs)
    blob_positions_y = -np.tan(tilt_rad) * (blob_positions_x - x_start) + \
                      np.random.uniform(-15, 15, n_blobs)
    blob_positions_z = np.random.uniform(-20, 20, n_blobs)
    blob_intensities = np.random.uniform(1.2, 2.0, n_blobs) * (1 + turbulence_level)
    blob_sizes = np.random.uniform(10, 40, n_blobs)
    
    for bx, by, bz, intensity, size in zip(blob_positions_x, blob_positions_y,
                                          blob_positions_z, blob_intensities, blob_sizes):
        dist = np.sqrt((x - bx)**2 + (y_tilt - by)**2 + (z - bz)**2)
        blob = intensity * np.exp(-dist**2 / (2 * size**2))
        blobs += blob
    
    # Итоговая интенсивность
    emission = (axial_profile * radial_profile * angular_factor * 
               turbulence * blobs)
    
    # Добавляем резкие градиенты (скачки интенсивности)
    if np.any(mask_inside):
        np.random.seed(46)
        # Создаем резкие границы
        for _ in range(5):
            boundary_x = np.random.uniform(x_start, x_end)
            boundary_strength = np.random.uniform(0.5, 1.5) * turbulence_level
            emission[mask_inside] *= (1 + boundary_strength * 
                                    np.tanh(0.1 * (x[mask_inside] - boundary_x)))
    
    # Нормализация
    max_val = np.max(emission)
    if max_val > 0:
        emission = emission / max_val
    
    return emission


    
def create_parallelepiped_model(x, y, z, X, Y, Z, voxel_size):
    """
    Простая модель параллелепипеда для отладки.
    Возвращает 1 внутри параллелепипеда, 0 снаружи.
    
    Parameters:
    -----------
    x, y, z : ndarrays
        Координаты точек (вокселей)
    X, Y, Z : float
        Размеры области реконструкции (в мм)
    voxel_size : float
        Размер вокселя (не используется)
    
    Returns:
    --------
    intensity : ndarray
        Интенсивность (1 внутри, 0 снаружи)
    """
    # Инициализация нулями
    intensity = np.zeros_like(x)
    
    # Параметры параллелепипеда (подогнаны под размеры струи)
    # Центрируем параллелепипед в области
    x_center = 0  # примерно 271 мм при X=658
    y_center = 0
    z_center = 0
    
    # Размеры параллелепипеда
    length_x = 400  # мм (вдоль оси X)
    width_y = 120   # мм (по оси Y) 
    height_z = 120  # мм (по оси Z)
    
    # Границы параллелепипеда
    x_min = x_center - length_x / 2
    x_max = x_center + length_x / 2
    y_min = y_center - width_y / 2
    y_max = y_center + width_y / 2
    z_min = z_center - height_z / 2
    z_max = z_center + height_z / 2
    
    # Маска для точек внутри параллелепипеда
    mask = (x >= x_min) & (x <= x_max) & \
           (y >= y_min) & (y <= y_max) & \
           (z >= z_min) & (z <= z_max)
    
    # Заполняем интенсивностью
    intensity[mask] = 1.0
    
    return intensity

# def emission_model(x, y, z, X, Y, Z, voxel_size):
#     """
#     Точная реализация модели излучения из статьи:
#     e(x, y, z) = 
#         (1 - y) * (1 - cos(2π*(x + 0.5)^(15/32))) * 
#         (1 - cos(2π*(z + 0.5)*(2.5y + 1)/(2.5y + 2)))
#     для |x|,|z| < 0.5 и 0 < y < 1, и 0 в противном случае
#     """
#     # Нормализация координат в точном соответствии с формулой
#     # x и z должны быть в диапазоне [-0.5, 0.5], y в [0, 1]
#     x_norm = x / (X/2) * 0.5  # x в [-0.5, 0.5]
#     z_norm = z / (Z/2) * 0.5  # z в [-0.5, 0.5]
#     y_norm = y / Y            # y в [0, 1]
    
#     # Инициализация поля нулями
#     emission = np.zeros_like(x)
    
#     # Точная маска для области определения как в статье
#     mask = (np.abs(x_norm) < 0.5) & (np.abs(z_norm) < 0.5) & (y_norm > 0) & (y_norm < 1)
    
#     # Вычисление только внутри области определения
#     # x_masked = x_norm[mask]
#     # y_masked = y_norm[mask]
#     # z_masked = z_norm[mask]
#     x_masked = x_norm
#     y_masked = y_norm
#     z_masked = z_norm
    
#     # Точная реализация формулы из статьи
#     term1 = 1 - y_masked
#     term2 = 1 - np.cos(2 * np.pi * (x_masked + 0.5)**(15/32))
#     term3_coeff = (2.5 * y_masked + 1) / (2.5 * y_masked + 2)
#     term3 = 1 - np.cos(2 * np.pi * (z_masked + 0.5) * term3_coeff)
    
#     # emission[mask] = term1 * term2 * term3
#     emission = term1 * term2 * term3
#     return emission

import numpy as np

def random_heterogeneous_model(x, y, z, X, Y, Z, voxel_size):
    """
    Создает случайное, неоднородное и асимметричное распределение точек в 3D пространстве.
    Генерирует несколько случайных кластеров с различными свойствами.
    """
    # Инициализация поля нулями
    emission = np.zeros_like(x)
    
    # Фиксируем seed для воспроизводимости
    np.random.seed(42)
    
    # Параметры модели
    n_clusters = np.random.randint(5, 15)  # Количество случайных кластеров
    max_intensity = 1.0  # Максимальная интенсивность
    
    # Границы области
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)
    z_min, z_max = np.min(z), np.max(z)
    
    # Создаем несколько случайных кластеров
    for _ in range(n_clusters):
        # Случайный центр кластера
        center_x = np.random.uniform(x_min, x_max)
        center_y = np.random.uniform(y_min, y_max)
        center_z = np.random.uniform(z_min, z_max)
        
        # Случайные размеры (анизотропные, чтобы создать асимметрию)
        sigma_x = np.random.uniform(20, 200)
        sigma_y = np.random.uniform(20, 200)
        sigma_z = np.random.uniform(20, 200)
        
        # Случайный коэффициент интенсивности
        intensity = np.random.uniform(0.1, 0.8)
        
        # Случайный тип распределения
        dist_type = np.random.choice(['gaussian', 'exponential', 'step', 'plateau'])
        
        # Расстояние от центра кластера с учетом анизотропии
        r_sq = ((x - center_x) / sigma_x)**2 + \
               ((y - center_y) / sigma_y)**2 + \
               ((z - center_z) / sigma_z)**2
        
        # Добавляем кластер в зависимости от типа распределения
        if dist_type == 'gaussian':
            cluster = intensity * np.exp(-r_sq / 2)
        elif dist_type == 'exponential':
            cluster = intensity * np.exp(-np.sqrt(r_sq))
        elif dist_type == 'step':
            cluster = intensity * (r_sq < np.random.uniform(0.5, 3))
        elif dist_type == 'plateau':
            r = np.sqrt(r_sq)
            plateau_width = np.random.uniform(0.1, 0.5)
            cluster = intensity * np.where(r < plateau_width, 1, 
                                          np.exp(-(r - plateau_width)**2 / 0.5))
        
        # Добавляем шум внутри кластера
        noise_mask = r_sq < np.random.uniform(1, 4)
        if np.any(noise_mask):
            # Случайные колебания интенсивности внутри кластера
            local_noise = np.random.randn(*x.shape) * 0.2 * intensity
            local_noise = np.maximum(local_noise, -0.1 * intensity)  # Ограничиваем отрицательные значения
            cluster = np.where(noise_mask, cluster * (1 + local_noise), cluster)
        
        # Добавляем этот кластер к общему распределению
        emission += cluster
    
    # Добавляем фоновый шум (очень неоднородный)
    # Создаем случайный 3D шум с разной интенсивностью в разных областях
    noise_grid_x = np.linspace(x_min, x_max, 10)
    noise_grid_y = np.linspace(y_min, y_max, 10)
    noise_grid_z = np.linspace(z_min, z_max, 10)
    
    # Случайные значения интенсивности фона в узлах сетки
    background_noise = np.random.rand(10, 10, 10) * 0.3
    
    # Интерполируем на наши координаты (простая ближайшая точка для скорости)
    idx_x = np.clip(((x - x_min) / (x_max - x_min) * 9).astype(int), 0, 9)
    idx_y = np.clip(((y - y_min) / (y_max - y_min) * 9).astype(int), 0, 9)
    idx_z = np.clip(((z - z_min) / (z_max - z_min) * 9).astype(int), 0, 9)
    
    background = background_noise[idx_x, idx_y, idx_z]
    
    # Добавляем фоновый шум
    emission += background
    
    # Добавляем несколько очень интенсивных точечных источников
    n_points = np.random.randint(3, 8)
    for _ in range(n_points):
        point_x = np.random.uniform(x_min, x_max)
        point_y = np.random.uniform(y_min, y_max)
        point_z = np.random.uniform(z_min, z_max)
        point_intensity = np.random.uniform(0.5, 1.5)
        point_sigma = np.random.uniform(5, 20)
        
        # Точечный источник как узкий гауссиан
        point_source = point_intensity * np.exp(
            -((x - point_x)**2 + (y - point_y)**2 + (z - point_z)**2) / (2 * point_sigma**2)
        )
        emission += point_source
    
    # Добавляем случайные линейные структуры (нитевидные неоднородности)
    n_filaments = np.random.randint(2, 6)
    for _ in range(n_filaments):
        # Случайное направление и положение
        start_x = np.random.uniform(x_min, x_max)
        start_y = np.random.uniform(y_min, y_max)
        start_z = np.random.uniform(z_min, z_max)
        
        # Случайный вектор направления
        dir_x, dir_y, dir_z = np.random.randn(3)
        dir_norm = np.sqrt(dir_x**2 + dir_y**2 + dir_z**2)
        dir_x, dir_y, dir_z = dir_x/dir_norm, dir_y/dir_norm, dir_z/dir_norm
        
        # Длина нити
        length = np.random.uniform(100, 500)
        
        # Проекция точки на линию
        dx, dy, dz = x - start_x, y - start_y, z - start_z
        projection = dx*dir_x + dy*dir_y + dz*dir_z
        
        # Ближайшая точка на линии
        closest_x = start_x + projection * dir_x
        closest_y = start_y + projection * dir_y
        closest_z = start_z + projection * dir_z
        
        # Расстояние до линии
        dist_to_line = np.sqrt((x - closest_x)**2 + (y - closest_y)**2 + (z - closest_z)**2)
        
        # Интенсивность вдоль линии (меняется случайным образом)
        t = np.clip(projection / length, 0, 1)
        line_intensity = np.random.uniform(0.3, 0.7) * (1 + 0.5 * np.sin(10 * t))
        
        # Радиус нити
        filament_radius = np.random.uniform(10, 40)
        
        # Нитевидная структура
        filament = line_intensity * np.exp(-dist_to_line**2 / (2 * filament_radius**2)) * (t >= 0) * (t <= 1)
        emission += filament
    
    # Добавляем крупномасштабные неоднородности
    large_scale = 0.2 * np.sin(0.01 * x + np.random.rand()) * \
                  np.cos(0.015 * y + np.random.rand()) * \
                  np.sin(0.02 * z + np.random.rand())
    emission += large_scale
    
    # Обрезаем отрицательные значения (если есть)
    emission = np.maximum(emission, 0)
    
    # Нормализуем так, чтобы максимум был равен 1
    max_val = np.max(emission)
    if max_val > 0:
        emission = emission / max_val
    
    return emission

def create_tube_model(x, y, z, X, Y, Z, voxel_size):
    """
    Модель трубы конечной толщины, вытянутой вдоль оси X.
    
    Parameters:
    -----------
    x, y, z : ndarrays
        Координаты точек (вокселей)
    X, Y, Z : float
        Размеры области реконструкции (в мм)
    voxel_size : float
        Размер вокселя (не используется)
    
    Returns:
    --------
    intensity : ndarray
        Интенсивность излучения трубы (1 в стенках, 0 снаружи)
    """
    # Инициализация нулями
    intensity = np.zeros_like(x)
    
    # Параметры трубы (подогнаны под размеры области)
    # Труба центрирована в области
    x_start = -X/10  # Начало трубы
    x_end = X/10  # Конец трубы
    x_center = 0    # Центр трубы
    
    # Радиусы трубы
    R_inner = 20    # Внутренний радиус (мм)
    R_outer = 25    # Внешний радиус (мм)
    
    # Параметры для создания неоднородностей
    noise_seed = 42
    wall_variation = 0.2  # Амплитуда неоднородностей стенок (0-1)
    
    # Радиальное расстояние от оси X (труба вытянута вдоль X)
    r = np.sqrt(y**2 + z**2)
    
    # Угол в плоскости YZ для создания угловых неоднородностей
    theta = np.arctan2(z, y)
    
    # Маска для области внутри трубы по длине
    mask_x = (x >= x_start) & (x <= x_end)
    
    # Маска для стенок трубы
    mask_walls = mask_x & (r >= R_inner) & (r <= R_outer)
    
    # Если есть точки в стенках, вычисляем для них интенсивность
    if np.any(mask_walls):
        # Нормализованный радиус внутри стенки (0 на внутренней границе, 1 на внешней)
        r_norm_wall = (r[mask_walls] - R_inner) / (R_outer - R_inner)
        
        # Профиль по толщине стенки: параболический (максимум в середине стенки)
        wall_profile = 4 * r_norm_wall * (1 - r_norm_wall)
        
        # Осевая модуляция: неоднородности вдоль трубы
        x_norm = (x[mask_walls] - x_start) / (x_end - x_start)
        axial_variation = 1 + 0.15 * np.sin(2 * np.pi * 2 * x_norm)  # 2 периода вдоль трубы
        
        # Угловые неоднородности: спиральная структура
        # Частота зависит от угла и координаты X
        angular_freq = 3  # 3 "лепестка" по окружности
        angular_variation = 1 + wall_variation * np.sin(angular_freq * theta[mask_walls] + 0.5 * x_norm)
        
        # Локальные неоднородности (шероховатость стенок)
        # Детерминированный шум для воспроизводимости
        np.random.seed(noise_seed)
        noise_phase = (0.03 * x[mask_walls] + 
                      0.05 * y[mask_walls] + 
                      0.04 * z[mask_walls])
        roughness = 0.85 + 0.3 * np.sin(noise_phase)
        
        # Комбинируем все компоненты
        intensity[mask_walls] = wall_profile * axial_variation * angular_variation * roughness
        
        # Нормализуем так, чтобы максимум был 1
        max_val_walls = np.max(intensity[mask_walls])
        if max_val_walls > 0:
            intensity[mask_walls] = intensity[mask_walls] / max_val_walls
    
    # Опционально: добавляем слабое свечение внутри трубы (для визуализации полости)
    # mask_inner = mask_x & (r <= R_inner)
    # if np.any(mask_inner):
    #     # Слабое излучение, уменьшающееся к оси
    #     r_norm_inner = r[mask_inner] / R_inner
    #     intensity[mask_inner] = 0.05 * (1 - r_norm_inner**2)
    
    # Опционально: добавляем плавные края на концах трубы
    # (чтобы избегать резких границ)
    edge_length = 20  # Длина плавного перехода на концах (мм)
    
    # Плавный переход в начале трубы
    mask_start = (x >= x_start) & (x < x_start + edge_length)
    if np.any(mask_start):
        start_factor = (x[mask_start] - x_start) / edge_length
        intensity[mask_start] = intensity[mask_start] * start_factor
    
    # Плавный переход в конце трубы
    mask_end = (x <= x_end) & (x > x_end - edge_length)
    if np.any(mask_end):
        end_factor = (x_end - x[mask_end]) / edge_lengths
        intensity[mask_end] = intensity[mask_end] * end_factor
    
    return intensity
def create_simple_tube_model(x, y, z, X, Y, Z, voxel_size):
    intensity = np.zeros_like(x)
    
    # Параметры трубы
    length_x = 600  # Длина трубы
    x_center = 300
    x_start =0
    print(x_start)
    x_end =  x_center 
    print(x_end)
    
    # Радиусы (делаем полую трубу)
    R_inner = 50   # Внутренний радиус
    R_outer = 60   # Внешний радиус
    
    # Радиус от оси трубы (ось X)
    r = np.sqrt(y**2 + z**2)
    
    # Условие: точка внутри стенок трубы
    mask = (x >= x_start) & (x <= x_end) & (r >= R_inner) & (r <= R_outer)
    
    intensity[mask] = 1.0
    
    return intensity
# def create_hollow_tube_model(x, y, z, X, Y, Z, voxel_size):
#     intensity = np.zeros_like(x)
    
#     # Труба вдоль оси X с центром в 0
#     length_x = 30
#     x_start = 1*length_x  
#     x_end = 10*length_x   
    
#     # Радиусы для полой трубы
#     R_inner = 50   # Внутренний радиус
#     R_outer = 60   # Внешний радиус
    
#     # Радиус от оси (ось X - ось трубы)
#     r = np.sqrt(y**2 + z**2)
    
#     # Условие: внутри стенок трубы
#     mask = (x >= x_start) & (x <= x_end) & (r >= R_inner) & (r <= R_outer)
    
#     intensity[mask] = 1.0
    
#     return intensity
import numpy as np

def create_hollow_tube_model(x, y, z, X, Y, Z, voxel_size, visible_points):
    intensity = np.zeros_like(x)
    # Труба вдоль оси X с центром в 0
    x_min = np.min(visible_points[:,0])  
    x_max = np.max(visible_points[:,0])  
    x_len = x_max - x_min

    x_start = x_min + x_len/4
    x_end = x_max
    
    y_min = np.min(visible_points[:,1])  
    y_max = np.max(visible_points[:,1])  
    y_len = y_max - y_min
    
    z_min = np.min(visible_points[:,2])  
    z_max = np.max(visible_points[:,2]) 
    z_len = z_max - z_min

    R_max = np.min([y_len, z_len])
    
    # Радиусы для полой трубы
    R_inner = R_max/10   # Внутренний радиус
    R_outer = R_max/7   # Внешний радиус
    
    # Радиус от оси (ось X - ось трубы)
    r = np.sqrt(y**2 + z**2)
    # Условие: внутри стенок трубы И только половина (y >= 0)
    mask = (x >= x_start) & (x <= x_end) & (r >= R_inner) & (r <= R_outer) & (z>0)
    
    intensity[mask] = 1.0
    
    return intensity
# def create_hollow_tube_model(x, y, z, X, Y, Z, voxel_size):
#     """
#     Создает полую трубу с менее интенсивным заполнением внутри
    
#     Параметры:
#     x, y, z - координаты точек
#     X, Y, Z - размеры области
#     voxel_size - размер вокселя
    
#     Возвращает:
#     intensity - массив интенсивностей:
#       - 0.0 снаружи трубы
#       - 0.3 внутри трубы (менее интенсивное заполнение)
#       - 1.0 в стенках трубы
#     """
#     intensity = np.zeros_like(x)
    
#     # Параметры трубы
#     length_x = 30
#     x_start = 1*length_x  # -300
#     x_end = 10*length_x    # 300
    
#     # Радиусы для полой трубы
#     R_inner = 50   # Внутренний радиус
#     R_outer = 60   # Внешний радиус
    
#     # Радиус от оси (ось X - ось трубы)
#     r = np.sqrt(y**2 + z**2)
    
#     # Маска для внутренней части трубы (заполнение)
#     mask_interior = (x >= x_start) & (x <= x_end) & (r < R_inner)
    
#     # Маска для стенок трубы
#     mask_walls = (x >= x_start) & (x <= x_end) & (r >= R_inner) & (r <= R_outer)
    
#     # Присваиваем интенсивности
#     intensity[mask_interior] = 0.3  # Менее интенсивное заполнение
#     intensity[mask_walls] = 1.0     # Стенки трубы
    
#     return intensity