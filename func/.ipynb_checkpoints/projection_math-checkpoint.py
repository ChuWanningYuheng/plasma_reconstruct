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

    W = sp.coo_matrix((data, (rows, cols)), shape=(M, Nvox), dtype=np.float32).tocsr()
    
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

import numpy as np
from scipy import sparse as sp
import multiprocessing as mp
from multiprocessing import Process, Manager, cpu_count
from collections import defaultdict
import time

def build_projection_matrix_MC_parallel(vox_centers, cams, n_cameras, img_w, img_h, global_seed,
                                       samples_per_voxel=1000, voxel_size=5.0,
                                       n_workers=None, batch_size=200,
                                       verbose=True):
    """
    Распараллеленная версия построения матрицы проекции с shared memory.
    
    Parameters:
    -----------
    vox_centers : ndarray, shape (Nvox, 3)
        Центры вокселей
    cams : list of dict
        Список словарей с параметрами камер:
        - 'R': матрица вращения (3x3)
        - 't': вектор смещения (3,)
        - 'K': матрица внутренних параметров (3x3)
    img_w, img_h : int
        Разрешение изображения
    samples_per_voxel : int
        Количество сэмплов Монте-Карло на воксель
    voxel_size : float
        Размер вокселя (куба)
    n_workers : int or None
        Количество процессов (по умолчанию = cpu_count() - 1)
    batch_size : int
        Количество вокселей в одном батче для обработки
    verbose : bool
        Флаг вывода прогресса
    
    Returns:
    --------
    W : csr_matrix
        Разреженная матрица проекции формата CSR
    """
    
    if n_workers is None:
        n_workers = 64
    
    # n_cameras = len(cams)
    M = n_cameras * img_w * img_h
    Nvox = len(vox_centers)
    
    if verbose:
        print(f"Параллельное построение матрицы:")
        print(f"  Вокселей: {Nvox:,}")
        print(f"  Камер: {n_cameras}")
        print(f"  Процессов: {n_workers}")
        print(f"  Батч: {batch_size} вокселей")
        print(f"  Матрица: {M:,} x {Nvox:,}")
        print(f"  Seed: {global_seed}")
    
    # Разбиваем воксели на батчи для обработки
    n_batches = (Nvox + batch_size - 1) // batch_size
    batch_ranges = []
    for i in range(n_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, Nvox)
        batch_ranges.append((i, start, end))
    
    if verbose:
        print(f"  Всего батчей: {n_batches}")
    
    # Менеджер для shared memory
    manager = Manager()
    result_dict = manager.dict()
    
    # Создаем и запускаем процессы
    processes = []
    for proc_id in range(n_workers):
        # Распределяем батчи между процессами (round-robin)
        proc_batches = [batch_ranges[i] for i in range(proc_id, n_batches, n_workers)]
        
        if not proc_batches:
            continue
            
        p = Process(
            target=_worker_process,
            args=(
                proc_id,
                vox_centers,
                cams,
                proc_batches,
                samples_per_voxel,
                voxel_size,
                img_w,
                img_h,
                result_dict,
                verbose,
                global_seed
            )
        )
        processes.append(p)
        p.start()
    
    # Ждем завершения всех процессов
    for p in processes:
        p.join()
    
    # Собираем результаты из всех процессов
    all_rows, all_cols, all_data = [], [], []
    for proc_id in result_dict:
        rows, cols, data = result_dict[proc_id]
        all_rows.extend(rows)
        all_cols.extend(cols)
        all_data.extend(data)
    
    if verbose:
        print(f"  Всего ненулевых элементов: {len(all_data):,}")
    
    # Создаем разреженную матрицу
    return _create_sparse_matrix_fast(all_rows, all_cols, all_data, M, Nvox, verbose)


def _worker_process(proc_id, vox_centers, cams, batch_ranges,
                    samples_per_voxel, voxel_size, img_w, img_h,
                    result_dict, verbose, global_seed):
    """
    Рабочий процесс для обработки батчей вокселей.
    """
    process_seed = global_seed + proc_id * 7919
    rng = np.random.RandomState(seed=process_seed)
    rows, cols, data = [], [], []
    n_cameras = len(cams)
    img_size = img_w * img_h
    
    # Локальный словарь для агрегации попаданий в пиксели
    # Это уменьшает количество записей и ускоряет работу
    local_counts = defaultdict(lambda: defaultdict(float))
    
    for batch_id, start_idx, end_idx in batch_ranges:
        batch_voxels = vox_centers[start_idx:end_idx]
        
        for local_idx, center in enumerate(batch_voxels):
            voxel_idx = start_idx + local_idx
            
            # Генерация случайных точек в вокселе
            rand_offsets = rng.rand(samples_per_voxel, 3) - 0.5
            pts = center + rand_offsets * voxel_size
            
            for cam_idx, cam in enumerate(cams):
                # Проекция точек (используем вашу функцию project_points)
                u, v, zc = project_points(pts, cam)
                
                # Отбираем точки перед камерой и в поле зрения
                valid_mask = (zc > 0) & (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
                if not np.any(valid_mask):
                    continue
                
                # Целочисленные координаты пикселей
                u_valid = np.floor(u[valid_mask]).astype(np.int32)
                v_valid = np.floor(v[valid_mask]).astype(np.int32)
                
                # Вычисляем индексы пикселей
                pix_idx = cam_idx * img_size + v_valid * img_w + u_valid
                
                # Подсчет попаданий с использованием словаря
                for idx in pix_idx:
                    local_counts[voxel_idx][idx] += 1.0 / samples_per_voxel
        
        if verbose and (batch_id + 1) % max(1, len(batch_ranges) // 10) == 0:
            print(f"    Процесс {proc_id}: батч {batch_id+1}/{len(batch_ranges)}")
    
    # Преобразуем локальные счетчики в списки для результата
    for voxel_idx, pixel_dict in local_counts.items():
        for pixel_idx, weight in pixel_dict.items():
            rows.append(pixel_idx)
            cols.append(voxel_idx)
            data.append(weight)
    
    # Сохраняем результаты процесса
    result_dict[proc_id] = (rows, cols, data)
    
    if verbose:
        print(f"  Процесс {proc_id} завершен: {len(rows):,} элементов")


def _create_sparse_matrix_fast(rows, cols, data, M, Nvox, verbose=True):
    """
    Ускоренное создание разреженной матрицы CSR.
    
    Оптимизации:
    1. Использование int32 вместо int64 для индексов
    2. Использование float32 вместо float64 для данных
    3. Предварительная сортировка индексов
    4. Прямое создание CSR для отсортированных данных
    """
    if not rows:
        if verbose:
            print("  Предупреждение: матрица пустая")
        return sp.csr_matrix((M, Nvox), dtype=np.float32)
    
    if verbose:
        print(f"  Создание матрицы из {len(rows):,} элементов...")
        start_time = time.time()
    
    # Конвертируем в numpy массивы с оптимизированными типами
    rows_np = np.array(rows, dtype=np.int32)
    cols_np = np.array(cols, dtype=np.int32)
    data_np = np.array(data, dtype=np.float32)
    
    # Шаг 1: Сортируем индексы по строкам, затем по столбцам
    # Это критически важно для быстрой конвертации в CSR
    if verbose:
        print("    Сортировка данных...")
    
    # Используем lexsort для сортировки по (rows, cols)
    # Это быстрее, чем сортировать отдельно
    sort_indices = np.lexsort((cols_np, rows_np))
    
    rows_sorted = rows_np[sort_indices]
    cols_sorted = cols_np[sort_indices]
    data_sorted = data_np[sort_indices]
    
    # Шаг 2: Создаем COO матрицу с отсортированными данными
    # Для отсортированных данных конвертация в CSR значительно быстрее
    if verbose:
        print("    Создание COO матрицы...")
    
    W_coo = sp.coo_matrix(
        (data_sorted, (rows_sorted, cols_sorted)),
        shape=(M, Nvox),
        dtype=np.float32
    )
    
    # Шаг 3: Конвертируем в CSR формат
    # Для отсортированных COO матриц эта операция оптимизирована
    if verbose:
        print("    Конвертация COO -> CSR...")
    
    W_csr = W_coo.tocsr()
    
    # Шаг 4: Опционально: удаляем возможные дубликаты (на всякий случай)
    # Хотя при использовании словаря в _worker_process дубликатов быть не должно
    W_csr.sum_duplicates()
    
    if verbose:
        elapsed = time.time() - start_time
        print(f"  Матрица создана за {elapsed:.2f} сек")
        print(f"    Форма: {W_csr.shape}")
        print(f"    Ненулевых: {W_csr.nnz:,}")
        print(f"    Заполненность: {W_csr.nnz / (M * Nvox) * 100:.6f}%")
        print(f"    Тип данных: {W_csr.dtype}")
        print(f"\nРезультат:")
        print(f"  Матрица W: {W_csr.shape[0]:,} x {W_csr.shape[1]:,}")
        print(f"  Ненулевых элементов: {W_csr.nnz:,}")
        print(f"  Плотность: {W_csr.nnz / (W_csr.shape[0] * W_csr.shape[1]) * 100:.6f}%")
    return W_csr



import concurrent.futures
import numpy as np
from tqdm import tqdm  # для прогресс-бара

def process_single_alpha(a, W, P_obs, L):
    """Обрабатывает одно значение alpha"""
    f_rec = tikhonov_reconstruct(W, P_obs, L, a)
    r = np.linalg.norm(W.dot(f_rec) - P_obs)
    s = np.linalg.norm(L.dot(f_rec))
    return r, s, f_rec

def parallel_alpha_computation(alphas, W, P_obs, L, max_workers=None):
    """
    Параллельно вычисляет для всех alpha
    
    max_workers: количество одновременных процессов (None = auto)
    """
    r_norms, s_norms, solutions = [], [], []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Подготавливаем задачи
        future_to_alpha = {
            executor.submit(process_single_alpha, a, W, P_obs, L): a 
            for a in alphas
        }
        
        # Собираем результаты по мере готовности
        for future in tqdm(concurrent.futures.as_completed(future_to_alpha), 
                          total=len(alphas), desc="Обработка alpha"):
            r, s, f_rec = future.result()
            r_norms.append(r)
            s_norms.append(s)
            solutions.append(f_rec)
    
    return r_norms, s_norms, solutions

    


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



