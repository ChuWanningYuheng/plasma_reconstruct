import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import matplotlib.patches as mpatches
def get_points_visible_by_all_cameras(cams, points_3d):
    """
    Возвращает точки, которые видны ВСЕМИ камерами одновременно.
    
    Parameters:
    -----------
    cams : list of dict
        Список словарей с параметрами камер (R, t, K, pos, angle)
    points_3d : numpy.ndarray
        Массив 3D точек формы (3, N) или (N, 3)
    image_width : int, optional
        Ширина изображения в пикселях (по умолчанию 5470)
    image_height : int, optional
        Высота изображения в пикселях (по умолчанию 3647)
    
    Returns:
    --------
    visible_points : numpy.ndarray
        Точки, видимые всеми камерами (форма (M, 3))
    visible_mask : numpy.ndarray
        Булева маска формы (N,), где True - точка видна всеми камерами
    """
    K = cams[0]['K']
    image_width = K[0][2]*2
    image_height = K[1][2]*2
    # Проверяем и преобразуем форму points_3d
    if points_3d.shape[0] != 3:
        points_3d = points_3d.T  # Преобразуем из (N, 3) в (3, N)
    
    n_points = points_3d.shape[1]
    
    # Создаем массив для подсчета видимости
    visibility = np.zeros((len(cams), n_points), dtype=bool)
    
    # Проверяем видимость для каждой камеры
    for i, cam in enumerate(cams):
        # Проецируем точки на эту камеру
        points_homo = np.vstack([points_3d, np.ones((1, n_points))])
        
        # Вычисляем проекционную матрицу P = K[R|t]
        P = cam['K'] @ np.hstack([cam['R'], cam['t'].reshape(3, 1)])
        
        # Проецируем
        points_2d_homo = P @ points_homo
        
        # Делим на z-компоненту для получения 2D координат
        points_2d = points_2d_homo[:2, :] / points_2d_homo[2, :]
        
        # Проверяем, попадают ли точки в поле зрения
        visible_mask = (
            (points_2d[0, :] >= 0) & (points_2d[0, :] < image_width) &
            (points_2d[1, :] >= 0) & (points_2d[1, :] < image_height)
        )
        
        # Также проверяем, что точка находится перед камерой (z > 0)
        # Для этого преобразуем точку в систему координат камеры
        points_cam = cam['R'] @ points_3d + cam['t'].reshape(3, 1)
        in_front = points_cam[2, :] > 0
        
        visibility[i, :] = visible_mask & in_front
    
    # Точки, видимые ВСЕМИ камерами
    visible_by_all = np.all(visibility, axis=0)
    
    # Возвращаем видимые точки в формате (M, 3)
    visible_points = points_3d[:, visible_by_all].T
    
    return visible_points, visible_by_all