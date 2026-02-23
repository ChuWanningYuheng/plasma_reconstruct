import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from math import pi
import sys
import os
import matplotlib.ticker as ticker

class mesh:
    def __init__(self, X, Y, Z, x_shift, y_shift, voxel_size):
        self.X = X
        self.Y = Y
        self.Z = Z
        self.voxel_size = voxel_size
        self.nx = int(round(self.X / voxel_size))
        self.ny = int(round(self.Y / voxel_size))
        self.nz = int(round(self.Z / voxel_size))
        self.sx = (np.arange(self.nx) + 0.5) * voxel_size - x_shift
        self.sy = (np.arange(self.ny) + 0.5) * voxel_size - y_shift
        self.sz = (np.arange(self.nz) + 0.5) * voxel_size - Z/2
        self.Xc, self.Yc, self.Zc = np.meshgrid(self.sx, self.sy, self.sz, indexing='xy')
        self.vox_centers = np.vstack([self.Xc.ravel(), self.Yc.ravel(), self.Zc.ravel()]).T
        self.Nvox = self.vox_centers.shape[0]
    
    def init_s(self, all_min_corners, all_max_corners):
        min_X = np.min(all_min_corners[:, 0])
        min_Y = np.min(all_min_corners[:, 1])
        min_Z = np.min(all_min_corners[:, 2])
        max_X = np.max(all_max_corners[:, 0])
        max_Y = np.max(all_max_corners[:, 1])
        max_Z = np.max(all_max_corners[:, 2])
        
        self.sx = np.arange(min_X, max_X + self.voxel_size, self.voxel_size)
        self.sy = np.arange(min_Y, max_Y + self.voxel_size, self.voxel_size)
        self.sz = np.arange(min_Z, max_Z + self.voxel_size, self.voxel_size)
        
        self.Xc, self.Yc, self.Zc = np.meshgrid(self.sx, self.sy, self.sz, indexing='xy')
        self.vox_centers = np.vstack([self.Xc.ravel(), self.Yc.ravel(), self.Zc.ravel()]).T
        self.Nvox = self.vox_centers.shape[0]

def project_3d_to_2d_vectorized(points_3d, K, R, t):
    """Векторизованное проецирование массива 3D точек в 2D координаты"""
    # points_3d: (n_points, 3) или (3, n_points)
    if points_3d.ndim == 1:
        points_3d = points_3d.reshape(1, 3)
    
    # Транспонируем, если точки представлены как (n_points, 3)
    if points_3d.shape[0] != 3 and points_3d.shape[1] == 3:
        points_3d = points_3d.T  # Теперь (3, n_points)
    
    n_points = points_3d.shape[1]
    
    # Добавляем однородную координату
    points_homo = np.vstack([points_3d, np.ones((1, n_points))])
    
    # Проекционная матрица P = K[R|t]
    P = K @ np.hstack([R, t.reshape(3, 1)])
    
    # Проецируем все точки
    points_2d_homo = P @ points_homo
    u = points_2d_homo[0] / points_2d_homo[2]
    v = points_2d_homo[1] / points_2d_homo[2]
    
    return u, v

def is_points_plasma_vectorized(points_3d, P_obs_loaded, cams, img_width, img_height):
    """Векторизованная проверка принадлежности массива точек плазме"""
    n_points = points_3d.shape[0]
    n_cams = len(cams)
    
    # Инициализируем маску для всех точек как True
    mask = np.ones(n_points, dtype=bool)
    
    for i, cam in enumerate(cams):
        # Получаем проекцию для текущей камеры
        proj = P_obs_loaded[i*(img_width*img_height):(i+1)*(img_width*img_height)].reshape(img_height, img_width)
        threshold = np.median(proj) / 10
        
        # Проецируем все точки на текущую камеру
        u, v = project_3d_to_2d_vectorized(points_3d, cam['K'], cam['R'], cam['t'])
        
        # Проверяем границы изображения
        in_bounds = (u >= 0) & (u < img_width) & (v >= 0) & (v < img_height)
        
        # Округляем координаты для индексации
        u_int = np.round(u).astype(int)
        v_int = np.round(v).astype(int)
        
        # Корректируем координаты для точек вне границ (чтобы избежать ошибок индексации)
        u_int = np.clip(u_int, 0, img_width - 1)
        v_int = np.clip(v_int, 0, img_height - 1)
        
        # Получаем интенсивности для всех точек
        intensities = proj[v_int, u_int]
        
        # Проверяем интенсивности
        above_threshold = intensities >= threshold
        
        # Обновляем маску: точка должна быть в границах И иметь достаточную интенсивность
        mask = mask & (in_bounds & above_threshold)
        
        # Если ни одна точка не прошла проверку, выходим раньше
        if not mask.any():
            return mask
    
    return mask

def calc_borders_vectorized(points_level, voxel_size):
    """Векторизованное вычисление границ для массива точек"""
    half_size = voxel_size / 2
    all_min_corners = points_level - half_size
    all_max_corners = points_level + half_size
    return all_min_corners, all_max_corners

def filter_points_by_bounding_boxes_vectorized(points_3d, all_min_corners, all_max_corners):
    """Векторизованная фильтрация точек по ограничивающим параллелепипедам"""
    n_points = points_3d.shape[0]
    n_boxes = all_min_corners.shape[0]
    
    # Создаем маску для точек
    mask = np.zeros(n_points, dtype=bool)
    
    # Для эффективности можно обрабатывать батчи bounding box'ов
    # Но для наглядности и если количество box'ов не огромное, можно так:
    for i in range(n_boxes):
        min_corner = all_min_corners[i]
        max_corner = all_max_corners[i]
        
        # Проверяем все точки для текущего box'а
        in_box = np.all((points_3d >= min_corner) & (points_3d <= max_corner), axis=1)
        mask = mask | in_box  # Объединяем с предыдущими результатами
    
    return mask
# Оптимизированная версия для больших данных (обработка батчами)
def is_points_plasma_batched(points_3d, P_obs_loaded, cams, img_width, img_height, batch_size=10000):
    """Проверка принадлежности точкек плазме с обработкой батчами для больших данных"""
    n_points = points_3d.shape[0]
    mask = np.ones(n_points, dtype=bool)
    
    # Разделяем точки на батчи
    for start_idx in range(0, n_points, batch_size):
        end_idx = min(start_idx + batch_size, n_points)
        batch_points = points_3d[start_idx:end_idx]
        
        # Проверяем батч
        batch_mask = is_points_plasma_vectorized(batch_points, P_obs_loaded, cams, img_width, img_height)
        mask[start_idx:end_idx] = batch_mask
    
    return mask

def calc_points_next_level_vectorized(points_3d, all_min_corners, all_max_corners, 
                                     P_obs_loaded, cams, img_width, img_height):
    """Векторизованное вычисление точек следующего уровня"""
    # Сначала фильтруем по bounding box'ам
    bbox_mask = filter_points_by_bounding_boxes_vectorized(points_3d, all_min_corners, all_max_corners)
    
    # Если ни одна точка не попала в bounding box'ы, возвращаем пустой массив
    if not bbox_mask.any():
        return np.array([])
    
    # Берем только точки, попавшие в bounding box'ы
    points_in_bbox = points_3d[bbox_mask]
    
    # Проверяем эти точки на принадлежность плазме
    plasma_mask = is_points_plasma_batched(points_in_bbox, P_obs_loaded, cams, img_width, img_height)
    
    # Возвращаем точки, которые прошли обе проверки
    return points_in_bbox[plasma_mask]

