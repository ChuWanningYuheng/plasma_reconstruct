"""
Функции, отвечающие за основную математику для проекций и решения уравнения P = WF
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from math import pi
from scipy.spatial import cKDTree
import scipy.sparse as sp

def look_at_matrix(cam_pos, Y, target=None, up=np.array([0.0,1.0,0.0])):
    """
    Вычисляет матрицу поворота (R) и вектор переноса (t)
    """
    if target is None:
        target = np.array([0.0, Y/2.0, 0.0])
    zc = (target - cam_pos)  # Вектор от камеры к объекту 
    zc /= np.linalg.norm(zc)
    xc = np.cross(up, zc)
    xc /= np.linalg.norm(xc)  # Нормализация!
    yc = np.cross(zc, xc)
    yc /= np.linalg.norm(yc)  # Нормализация!
    """
    Формула (4) из статьи:
    (x_cm, y_cm, z_cm)' = R*(x_w, y_w, z_w)' + t
    где (x_cm, y_cm, z_cm)' - координаты точки M в с.к. камеры, (x_w, y_w, z_w)' - координаты точки M в мировых координатах.
    Если точка M - точка, где находится камера, то (x_cm, y_cm, z_cm)' = 0
    Тогда 
    0 = R@campos + t
    """
    R = np.vstack([xc, yc, zc])
    t = -R @ cam_pos
    return R, t

def get_camera_position_from_look_at(R, t):
    """
    Вычисляет положение камеры из матриц R и t, созданных функцией look_at_matrix
    
    Parameters:
    - R: матрица поворота 3x3
    - t: вектор смещения 3x1
    
    Returns:
    - cam_pos: положение камеры в мировой СК (3,)
    """
    return (-R.T @ t).flatten()

def project_points(world_pts, cam):
    """
    Проекция точек на камеру
    """
    R, t = cam['R'], cam['t']
    Xc = (R @ world_pts.T) + t[:,None] #Формула (4)
    zc = Xc[2,:]
    """
    Имеем из формулы (5):
    x_cm' = f * x_cm/z_cm
    y_cm' = f * y_cm/z_cm
    z_cm' = f
    M - точка в пространстве, M' точка в плоскости изображения, проекция M. Всё в СК камеры
    Для изображения введём координаты (u, v) 
    По формуле (6): 
    [u, v]' = [[1/dx, 0], * [x_cm', y_cm']' + [u_0, v_0]'
                0, 1/dy]] 
    Подставим выражения для x_cm', y_cm', распишем по координатам
    u = (f/dx) * x_cm/z_cm + u_0
    v = (f/dy) * y_cm/z_cm + v_0
    В матричном виде:
    [u, v, 1]' = [[f/dx, 0, u0],  * [x_cm/z_cm, y_cm/z_cm, 1]' 
                 [0, f/dy, v0],
                 [0,   0,   1]]

    [u, v, 1]' =  K @ [x_cm/z_cm, y_cm/z_cm, 1]' 
    [u, v, 1]' =  K @ (Xc / zc)
             
    """
    uvw = cam['K'] @ (Xc / (zc + 1e-12))
    return uvw[0,:], uvw[1,:], zc

def build_projection_matrix_MC(vox_centers, cams, n_cameras, img_w, img_h, 
                              samples_per_voxel, voxel_size, M = None, verbose=True):
    """
    Формирует матрицу проекции W методом Монте-Карло
    
    Parameters:
    -----------
    vox_centers : ndarray
        Центры вокселей, форма (Nvox, 3)
    cams : list
        Список объектов камер
    n_cameras : int
        Количество камер
    img_w, img_h : int
        Ширина и высота изображения
    samples_per_voxel : int
        Количество сэмплов на воксель
    voxel_size : float
        Размер вокселя
    verbose : bool
        Флаг вывода прогресса
    
    Returns:
    --------
    W : csr_matrix
        Разреженная матрица проекции формата CSR
    """
    if M == None:
        M = n_cameras * img_w * img_h  # Полное кол-во пикселей
    Nvox = len(vox_centers)
    rows, cols, data = [], [], []

    for i, c in enumerate(vox_centers):
        # Генерируем случайные точки в каждом вокселе
        pts = c + (np.random.rand(samples_per_voxel, 3) - 0.5) * voxel_size
        
        for cam_idx, cam in enumerate(cams):
            u, v, zc = project_points(pts, cam)
            # Отсекаем точки, которые находятся вне поля зрения или позади камеры
            valid = (zc > 0) & (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
            if not np.any(valid):
                continue
            
            u_valid = np.floor(u[valid]).astype(int)
            v_valid = np.floor(v[valid]).astype(int)
            pix_idx = cam_idx * (img_w * img_h) + (v_valid * img_w + u_valid)
            
            # Считаем, сколько точек попало в каждый уникальный пиксель
            unique, counts = np.unique(pix_idx, return_counts=True)
            for j, cnt in zip(unique, counts):
                rows.append(j)
                cols.append(i)
                data.append(cnt / samples_per_voxel)
        
        if verbose and (i + 1) % 500 == 0:
            print(f"Вокселей обработано: {i + 1}/{Nvox}")

    W = sp.coo_matrix((data, (rows, cols)), shape=(M, Nvox)).tocsr()
    
    if verbose:
        print(f"W построена, плотность = {W.nnz / (M * Nvox):.2e}")
        # Проверьте размерности
    print(f"Размер W: {W.shape}")  # Должно быть M × N
    print(f"Число уравнений M: {W.shape[0]}")
    print(f"Число переменных N: {W.shape[1]}")
    print(f"Соотношение M/N: {W.shape[0]/W.shape[1]:.3f}")
    if W.shape[0]/W.shape[1] < 1:
        print('Система неустойчива')
    return W


#Регуляризация Тихонова
def tikhonov_reconstruct(W, P, L, alpha):
    # sqrt_a = np.sqrt(alpha)
    A_top = W
    A_bottom = alpha * L
    A = sp.vstack([A_top, A_bottom]).tocsr()
    b = np.hstack([P, np.zeros(L.shape[0])])
    print(b)
    res = spla.lsqr(A, b, atol=1e-5, btol=1e-5, iter_lim=1000)
    return res[0]



def build_smoothness_matrix(vox_centers, voxel_size, radius_factor=1.01):
    """
    Строит матрицу гладкости L на основе центров вокселей.
    
    Parameters:
    -----------
    vox_centers : ndarray
        Массив центров вокселей формы (Nvox, 3)
    voxel_size : float
        Размер вокселя
    radius_factor : float, optional
        Множитель радиуса для поиска соседей (по умолчанию 1.01)
    
    Returns:
    --------
    L : csr_matrix
        Матрица гладкости формы (Nvox, Nvox) в формате CSR
    """
    Nvox = vox_centers.shape[0]
    
    # Построение KD-дерева для поиска соседей
    tree = cKDTree(vox_centers)
    pairs = tree.query_pairs(r=voxel_size * radius_factor)
    
    # Инициализация списков для построения разреженной матрицы
    row, col, dat = [], [], []
    diag = np.zeros(Nvox)
    
    # Добавление недиагональных элементов (соседние воксели)
    for (i, j) in pairs:
        row += [i, j]
        col += [j, i] 
        dat += [-1, -1]
        diag[i] += 1
        diag[j] += 1
    
    # Добавление диагональных элементов
    row += list(range(Nvox))
    col += list(range(Nvox))
    dat += list(diag)
    
    # Создание матрицы в формате COO и преобразование в CSR
    L = sp.coo_matrix((dat, (row, col)), shape=(Nvox, Nvox)).tocsr()
    
    return L



