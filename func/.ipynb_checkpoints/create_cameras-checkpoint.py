import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from math import pi
import sys
import os
import matplotlib.ticker as ticker

def get_camera_position(R, t):
    """
    Вычисляет положение камеры в мировой системе координат из R и t
    """
    return (-R @ t).flatten()

def create_rotation_x(angle_deg):
    """Создает матрицу поворота вокруг оси X"""
    angle_rad = np.radians(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    return np.array([
        [1, 0, 0],
        [0, cos_a, -sin_a],
        [0, sin_a, cos_a]
    ])

# def look_at_matrix(cam_pos, target=None, up=np.array([0.0, 1.0, 0.0])):
#     """
#     Вычисляет матрицу поворота (R) и вектор переноса (t) для камеры, смотрящей на target
#     В строках матрицы R стоят координаты направления осей камеры в мировой ск
#     """
#     if target is None:
#         target = np.array([0.0, 0.0, 0.0])
    
#     # Вектор от камеры к цели (ось Z камеры)
#     z_axis = (target - cam_pos)
#     z_axis /= np.linalg.norm(z_axis)
    
#     # Вектор "вправо" (ось X камеры)
#     x_axis = np.cross(up, z_axis)
#     if np.linalg.norm(x_axis) < 1e-8:
#         x_axis = np.cross(np.array([0.0, 0.0, 1.0]), z_axis)
#     x_axis /= np.linalg.norm(x_axis)
    
#     # Вектор "вверх" камеры (ось Y камеры)
#     y_axis = np.cross(z_axis, x_axis)
#     y_axis /= np.linalg.norm(y_axis)
    
#     # Матрица поворота
#     R = np.column_stack([x_axis, y_axis, z_axis])
#     # Вектор смещения
#     t = -R.T @ cam_pos
    
#     return R, t
# def look_at_matrix(cam_pos, target=None, up=np.array([1, 0.0, 0.0])):
#     """
#     Правильная реализация: ось Y камеры точно совпадает с вектором up после проецирования на плоскость, перпендикулярную Z
#     """
#     if target is None:
#         target = np.array([0.0, 0.0, 0.0])
    
#     # 1. Ось Z камеры: от камеры к цели
#     z_axis = (target - cam_pos)
#     z_axis /= np.linalg.norm(z_axis)
    
#     # 2. Проецируем up на плоскость, перпендикулярную Z
#     # Это дает направление, максимально близкое к up, но перпендикулярное Z. Т.е. делаем ox сонаправленной с мировой ox 
#     up_proj = up - np.dot(up, z_axis) * z_axis
#     up_proj /= np.linalg.norm(up_proj)
    
#     # 3. Ось X камеры = нормализованный up_proj
#     x_axis = up_proj
    
#     # 4. Ось Y камеры = перпендикуляр к Y и Z
#     y_axis = np.cross(z_axis, x_axis)
#     y_axis /= np.linalg.norm(y_axis)
    
#     # 5. Матрица поворота: столбцы - оси камеры в мировой СК
#     R = np.column_stack([x_axis, y_axis, z_axis])
    
#     # 6. Вектор смещения
#     t = -R.T @ cam_pos
    
#     return R, t

def look_at_matrix(cam_pos, target=None, reference_R=None):
    """
    Создает камеру, смотрящую на центр, но старается сохранить 
    ориентацию, близкую к исходной (чтобы t_x был постоянным)
    """
    if target is None:
        target = np.array([0.0, 0.0, 0.0])
    
    # 1. Ось Z: к цели
    z_axis = (target - cam_pos)
    z_axis /= np.linalg.norm(z_axis)
    
    # 2. Хотим, чтобы ось X камеры была как можно ближе к [1,0,0]
    # Но она должна быть перпендикулярна Z
    
    # Если Z не параллелен [1,0,0], можем попробовать [1,0,0]
    world_x = np.array([1.0, 0.0, 0.0])
    
    # Проверяем, не параллельны ли Z и X
    if abs(np.dot(z_axis, world_x)) > 0.99:
        # Почти параллельны - используем [0,1,0] как основу
        world_x = np.array([0.0, 1.0, 0.0])
    
    # Проецируем world_x на плоскость ⊥ Z
    x_axis = world_x - np.dot(world_x, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    
    # 3. Ось Y
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    
    # 4. Если есть reference_R, делаем дополнительную корректировку
    if reference_R is not None:
        # Проверяем знак оси X (чтобы не было инверсии)
        ref_x = reference_R[:, 0]
        if np.dot(x_axis, ref_x) < 0:
            x_axis = -x_axis
            y_axis = -y_axis
    
    R = np.column_stack([x_axis, y_axis, z_axis])
    t = -R.T @ cam_pos
    return R, t
    
def plot_coordinate_system(ax, R, t, label, color, scale=500):
    """Рисует систему координат камеры"""
    origin = get_camera_position(R, t)
    
    # Оси камеры (в мировой системе координат)
    x_axis = R[:, 0] * scale
    y_axis = R[:, 1] * scale  
    z_axis = R[:, 2] * scale
    
    ax.quiver(*origin, *x_axis, color='r', arrow_length_ratio=0.1, linewidth=2)
    ax.quiver(*origin, *y_axis, color='g', arrow_length_ratio=0.1, linewidth=2)
    ax.quiver(*origin, *z_axis, color='b', arrow_length_ratio=0.1, linewidth=2)
    ax.text(origin[0], origin[1], origin[2], label, color=color, fontsize=10)

def create_virtual_cameras_direct(base_R, base_t, K, angles=[90, 180, 270]):
    """
    Создает виртуальные камеры прямым поворотом позиции камеры вокруг оси X
    
    Parameters:
    - base_R, base_t: параметры исходной камеры
    - angles: список углов поворота в градусах
    
    Returns:
    - virtual_cameras: список словарей с параметрами камер
    """
    # ups = [[0, 0, -1], [0, -1, 0], [0, 0, 1]]
    virtual_cameras = []
    
    # 1. Вычисляем позицию исходной камеры
    base_cam_pos = get_camera_position(base_R, base_t)
    
    # 2. Добавляем исходную камеру (угол 0°)
    virtual_cameras.append({
        'R': base_R,
        't': base_t,
        'pos': base_cam_pos,
        'K': K,
        'angle': 0
    })
    
    print(f"Исходная камера:")
    print(f"  Позиция: {base_cam_pos}")
    print(f"  R =")
    for row in base_R:
        print(f"    {row}")
    print(f"  t = {base_t}")
    
    # 3. Создаем виртуальные камеры для каждого угла
    for angle in angles:
        # Матрица поворота вокруг оси X
        R_x = create_rotation_x(angle)
        
        # Поворачиваем позицию камеры вокруг центра мира
        new_cam_pos = R_x @ base_cam_pos
        
        # Вычисляем новые параметры камеры, чтобы она смотрела на центр
        R_new =  R_x @ base_R
        t_new = -R_new.T @ new_cam_pos
        virtual_cameras.append({
            'R': R_new,
            't': t_new,
            'pos': new_cam_pos,
            'K': K,
            'angle': angle
        })
        
        print(f"\nВиртуальная камера {angle}°:")
        print(f"  Позиция: {new_cam_pos}")
        print(f"  R =")
        for row in R_new:
            print(f"    {row}")
        print(f"  t = {t_new}")
    
    return virtual_cameras

