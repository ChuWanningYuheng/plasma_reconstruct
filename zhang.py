#!/usr/bin/env python3
"""
calibrate_full.py
Полный практический pipeline калибровки камеры (Zhang) на Python + OpenCV.
"""
import os
import glob
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
import sys
def get_file_names(folder_name):
    folder_path = os.path.join(os.getcwd(), folder_name)
    pathes = set()
    
    if not os.path.exists(folder_path):
        print(f"Папка '{folder_name}' не найдена.")
        return list(pathes)
    
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            filepath = os.path.join(folder_path, filename)
            pathes.add(filepath)
    
    return list(pathes)

def draw_coordinate_axes(image, K, rvec, tvec, axis_length, pattern_size, square_size):
    """
    Рисует оси координат на изображении, начиная от первого угла шахматной доски
    """
    # Точки осей в мировой системе координат (от первого угла доски)
    points_3d = np.float32([
        [0, 0, 0],           # начало координат - первый угол доски
        [axis_length, 0, 0], # ось X
        [0, axis_length, 0], # ось Y  
        [0, 0, -axis_length]  # ось Z (направлена от камеры)
    ])
    
    # Проецируем 3D точки на изображение
    points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, K, None)
    points_2d = points_2d.reshape(-1, 2)
    
    # Рисуем оси
    origin = tuple(points_2d[0].astype(int))
    x_axis = tuple(points_2d[1].astype(int))
    y_axis = tuple(points_2d[2].astype(int))
    z_axis = tuple(points_2d[3].astype(int))
    
    # Рисуем линии осей
    cv2.arrowedLine(image, origin, x_axis, (0, 0, 255), 4)  # X - красный
    cv2.arrowedLine(image, origin, y_axis, (0, 255, 0), 4)  # Y - зеленый
    cv2.arrowedLine(image, origin, z_axis, (255, 0, 0), 4)  # Z - синий
    
    # Подписи осей
    cv2.putText(image, "X", x_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(image, "Y", y_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(image, "Z", z_axis, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # Подпись начала координат
    cv2.putText(image, "Origin (0,0,0)", 
               (origin[0] + 10, origin[1] - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return image

def visualize_calibration_results(fnames, objpoints, imgpoints, K, rvecs, tvecs, pattern_size, square_size, camera):
    """
    Визуализирует результаты калибровки с осями координат
    """
    output_dir = f"calibration_visualization_{camera}"
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n=== ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ КАЛИБРОВКИ ===")
    
    # Создаем список окон для последующего закрытия
    windows = []
    
    for i, fname in enumerate(fnames):
        if i >= len(rvecs):
            continue
            
        # Загружаем изображение
        img = cv2.imread(fname)
        if img is None:
            continue
            
        # Создаем копию для рисования
        vis_img = img.copy()
        
        # Рисуем найденные углы шахматной доски
        cv2.drawChessboardCorners(vis_img, pattern_size, imgpoints[i], True)
        
        # Рисуем оси координат
        axis_length = 3 * square_size  # 3 квадрата в длину
        vis_img = draw_coordinate_axes(vis_img, K, rvecs[i], tvecs[i], 
                                     axis_length, pattern_size, square_size)
        
        # Добавляем информацию о кадре
        cv2.putText(vis_img, f"Frame {i+1}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Сохраняем результат
        output_path = os.path.join(output_dir, f"calib_result_{i+1}.jpg")
        cv2.imwrite(output_path, vis_img)
        
        # Показываем в уменьшенном размере
        h, w = vis_img.shape[:2]
        scale = 1 # min(800 / w, 600 / h)
        if scale < 1:
            small_img = cv2.resize(vis_img, (int(w * scale), int(h * scale)))
        else:
            small_img = vis_img
            
        window_name = f"Calibration Result - Frame {i+1}"
        cv2.imshow(window_name, small_img)
        windows.append(window_name)  # Запоминаем имя окна
        
        # Ждем 0.5 секунды, но не закрываем окно сразу
        cv2.waitKey(500)
    
    # Даем пользователю возможность просмотреть все окна
    print("\nВсе окна открыты. Нажмите любую клавишу в любом окне, чтобы закрыть ВСЕ окна...")
    cv2.waitKey(0)
    
    # Закрываем все созданные окна аккуратно
    for window in windows:
        cv2.destroyWindow(window)
    
    # На всякий случай делаем финальную очистку
    cv2.destroyAllWindows()
    
    print(f"\nРезультаты визуализации сохранены в папку: {output_dir}")

def collect_corners(img_folder, pattern, square_size=1.0, show=False):
    """
    Собирает углы шахматной доски из изображений.
    Аргумент 'show' управляет отображением промежуточных результатов.
    """
    nx, ny = int(pattern[0]), int(pattern[1])
    objp = np.zeros((nx*ny, 3), np.float32)
    objp[:, :2] = np.indices((nx, ny)).T.reshape(-1, 2) * square_size
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objpoints = []
    imgpoints = []
    fnames = []

    pathes = get_file_names(img_folder)
    pathes = sorted(pathes)
    
    if len(pathes) == 0:
        raise RuntimeError("Не найдено изображений в папке: " + img_folder)
    
    # Список для отслеживания открытых окон
    windows_opened = []
    
    for f in pathes:
        img = cv2.imread(f)

        if img is None:
            print(f"Ошибка в загрузке изображения {f} проверьте путь")
            continue
       
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
                # 1. ЛЁГКОЕ УМЕНЬШЕНИЕ ШУМА (если он есть)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # 2. АДАПТИВНОЕ УСИЛЕНИЕ КОНТРАСТА (CLAHE) - лучше, чем глобальная эквализация
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
        gray_clahe = clahe.apply(gray)
        
        # 3. ЦЕЛЕВОЕ УСИЛЕНИЕ РЕЗКОСТИ КРАЁВ (Ядро повышения резкости)
        kernel_sharpen = np.array([[-1, -1, -1],
                                   [-1,  9, -1],
                                   [-1, -1, -1]])
        gray_sharp = cv2.filter2D(gray_clahe, -1, kernel_sharpen)
        
        # 4. ПОПРОБУЙТЕ ОБА ВАРИАНТА: с усилением резкости и без
        # Просто закомментируйте одну из строк ниже для теста
        gray_processed = gray_sharp  # Вариант А: с усилением краёв
        # gray_processed = gray_clahe  # Вариант Б: только контраст, без резкости
        # 1. Адаптивное усиление контраста (работает с неравномерным светом)
        
        if show:
            print(f"\nОбработка файла: {os.path.basename(f)}")
            height, width = gray.shape[:2]
            scale_factor = 0.1
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            gray_resized = cv2.resize(gray, (new_width, new_height))
            
            window_name = 'Filled cells'
            cv2.imshow(window_name, gray_resized)
            windows_opened.append(window_name)
            
            print("Нажмите любую клавишу для продолжения...")
            cv2.waitKey(0)
            cv2.destroyWindow(window_name)  # Закрываем конкретное окно
            windows_opened.remove(window_name)
        
        found, corners = cv2.findChessboardCornersSB(gray, (nx, ny))
                
        if not found:
            print(f"[WARN] Углы не найдены: {os.path.basename(f)}")
            
            # --- ВСТРОЕННАЯ ФУНКЦИЯ РУЧНОЙ РАЗМЕТКИ ---
            def manual_mark_corners(display_img):
                """
                Локальная функция для ручной разметки углов.
                Возвращает (success, corners_array) или (False, None)
                """
                print("  Ручная разметка: кликайте на углы ПО ПОРЯДКУ (слева-направо, сверху-вниз)")
                print("  'c' - сохранить, 'z' - отменить последнюю точку, 'q' - отмена")
                
                img_copy = display_img.copy()
                points = []
                
                def mouse_callback(event, x, y, flags, param):
                    nonlocal img_copy, points
                    if event == cv2.EVENT_LBUTTONDOWN:
                        points.append((float(x), float(y)))
                        cv2.circle(img_copy, (x, y), 7, (0, 0, 255), -1)
                        cv2.putText(img_copy, str(len(points)), (x+10, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                        cv2.imshow('Manual Marking', img_copy)
                        print(f"    Точка {len(points)}: ({x}, {y})")
                
                cv2.namedWindow('Manual Marking', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Manual Marking', 1200, 900)
                cv2.setMouseCallback('Manual Marking', mouse_callback)
                cv2.imshow('Manual Marking', img_copy)
                
                while True:
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('c'):  # Сохранить
                        if len(points) == nx * ny:
                            # Формируем corners в правильном формате (N, 1, 2)
                            corners_array = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
                            cv2.destroyWindow('Manual Marking')
                            return True, corners_array
                        else:
                            print(f"    Нужно {nx*ny} точек, отмечено {len(points)}. Продолжайте.")
                    
                    elif key == ord('z'):  # Отменить последнюю точку
                        if points:
                            points.pop()
                            img_copy = display_img.copy()
                            for i, (px, py) in enumerate(points):
                                cv2.circle(img_copy, (int(px), int(py)), 7, (0, 0, 255), -1)
                                cv2.putText(img_copy, str(i+1), (int(px)+10, int(py)-10),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                            cv2.imshow('Manual Marking', img_copy)
                            print(f"    Отменена точка. Осталось: {len(points)}")
                    
                    elif key == ord('q') or key == 27:  # Отмена
                        cv2.destroyWindow('Manual Marking')
                        return False, None
            
            # Вызываем ручную разметку
            success, manual_corners = manual_mark_corners(img)
            
            if success:
                found = True
                corners = manual_corners
                print(f"    Углы размечены вручную!")
            else:
                print(f"    Ручная разметка отменена, пропускаю изображение.")
                continue


        
        cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgp = corners.reshape(-1, 2)
        imgpoints.append(imgp)
        objpoints.append(objp.copy())
        fnames.append(f)
        
        if show:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, (nx, ny), corners, found)
            height, width = vis.shape[:2]
            scale_factor = 0.1
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            vis_resized = cv2.resize(vis, (new_width, new_height))
            
            window_name = 'corners'
            cv2.imshow(window_name, vis_resized)
            windows_opened.append(window_name)
            
            cv2.waitKey(0)
            cv2.destroyWindow(window_name)  # Закрываем конкретное окно
            windows_opened.remove(window_name)
    
    # Финальная очистка всех окон (на всякий случай)
    if windows_opened:
        for window in windows_opened:
            try:
                cv2.destroyWindow(window)
            except:
                pass
    
    # И окончательная очистка
    cv2.destroyAllWindows()
    
    print(f"\nСобрано {len(objpoints)} изображений с углами.")
    return objpoints, imgpoints, fnames

# ---------- Zhang linear method helpers ----------
def homography_from_correspondences(obj2d, img2d):
    H, mask = cv2.findHomography(obj2d, img2d, 0)
    if H is not None and abs(H[2,2]) > 1e-12:
        H = H / H[2,2]
    return H

def v_ij(H, i, j):
    return np.array([
        H[0,i]*H[0,j],
        H[0,i]*H[1,j] + H[1,i]*H[0,j],
        H[1,i]*H[1,j],
        H[2,i]*H[0,j] + H[0,i]*H[2,j],
        H[2,i]*H[1,j] + H[1,i]*H[2,j],
        H[2,i]*H[2,j]
    ])

def estimate_K_from_H_list(H_list):
    V_rows = []
    for H in H_list:
        H = H / (H[2,2] if abs(H[2,2]) > 1e-12 else 1.0)
        V_rows.append(v_ij(H,0,1))
        V_rows.append((v_ij(H,0,0) - v_ij(H,1,1)))
    V = np.vstack(V_rows)
    _, _, vt = np.linalg.svd(V)
    b = vt[-1, :]
    B11, B12, B22, B13, B23, B33 = b
    
    v0 = (B12*B13 - B11*B23) / (B11*B22 - B12**2)
    lam = B33 - (B13**2 + v0*(B12*B13 - B11*B23)) / B11
    
    if B11 == 0 or lam/B11 < 0 or lam*(B11)/(B11*B22 - B12**2) < 0:
        raise RuntimeError("Получились невалидные параметры при восстановлении K (неположительный дискриминант).")
    
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / (B11*B22 - B12**2))
    gamma = -B12 * (alpha**2) * beta / lam
    u0 = gamma * v0 / beta - B13 * (alpha**2) / lam
    
    K = np.array([[alpha, gamma, u0],
                  [0.0,   beta,  v0],
                  [0.0,   0.0,   1.0]])
    return K

def extract_extrinsics_from_H(H, K):
    Kinv = np.linalg.inv(K)
    h1 = H[:,0]; h2 = H[:,1]; h3 = H[:,2]
    
    lam = 1.0 / np.linalg.norm(Kinv @ h1)
    r1 = lam * (Kinv @ h1)
    r2 = lam * (Kinv @ h2)
    r3 = np.cross(r1, r2)
    t = lam * (Kinv @ h3)
    
    R = np.column_stack((r1, r2, r3))
    u, s, vt = np.linalg.svd(R)
    R_ortho = u @ vt
    
    rvec, _ = cv2.Rodrigues(R_ortho)
    return rvec.reshape(3,), t.reshape(3,), R_ortho

# ---------- Refinement with OpenCV ----------
def refine_with_opencv(objpoints, imgpoints, img_shape, K_init=None):
    objp_cv = [op.reshape(-1,1,3).astype(np.float32) for op in objpoints]
    imgp_cv = [ip.reshape(-1,1,2).astype(np.float32) for ip in imgpoints]
    
    flags = cv2.CALIB_RATIONAL_MODEL
    
    if K_init is not None:
        K_init_fixed = K_init.copy()
        K_init_fixed[0, 1] = 0.0
        
        width, height = img_shape
        u0 = K_init_fixed[0, 2]
        v0 = K_init_fixed[1, 2]
        
        if u0 < 0 or u0 > width or v0 < 0 or v0 > height:
            print(f"Предупреждение: Главная точка ({u0:.1f}, {v0:.1f}) выходит за пределы изображения {img_shape}")
            print("Устанавливаю главную точку в центр изображения")
            K_init_fixed[0, 2] = width / 2.0
            K_init_fixed[1, 2] = height / 2.0
        
        dist_init = np.zeros((5,1))
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
        
        try:
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objp_cv, imgp_cv, img_shape, 
                K_init_fixed.astype(np.float64), dist_init, 
                flags=flags
            )
        except cv2.error as e:
            print(f"Ошибка калибровки OpenCV: {e}")
            print("Пробую калибровку без начального приближения...")
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objp_cv, imgp_cv, img_shape, None, None, 
                flags=flags
            )
    else:
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            objp_cv, imgp_cv, img_shape, None, None, 
            flags=flags
        )
    
    total_err = 0.0
    total_pts = 0
    for i in range(len(objp_cv)):
        imgproj, _ = cv2.projectPoints(objp_cv[i], rvecs[i], tvecs[i], mtx, dist)
        err = cv2.norm(imgp_cv[i], imgproj, cv2.NORM_L2)
        total_err += err**2
        total_pts += objp_cv[i].shape[0]
    
    rmse = np.sqrt(total_err / total_pts) if total_pts > 0 else None
    
    return dict(ret=ret, camera_matrix=mtx, dist_coeffs=dist, rvecs=rvecs, tvecs=tvecs, rmse=rmse)

# ---------- Main pipeline ----------
def main():
    print("Сбор углов...")
    all_images_folder = 'cameras_calib'
    camera_name = 'Alena'
    images_folder = os.path.join(all_images_folder, camera_name)
    pattern = (7, 7)
    square_size = 6
    output_file = f'camera_result_{camera_name}.npz'
    show_corners = True
    no_refine = False

    objpoints, imgpoints, fnames = collect_corners(images_folder, pattern, square_size, show_corners)
    n_views = len(objpoints)
    
    if n_views < 3:
        print("Нужно >=3 изображений с найденными углами. Найдено:", n_views)
        return
    
    print(f"Найдено удачных видов: {n_views}")

    obj2d_list = [op[:, :2] for op in objpoints]
    imshape = cv2.imread(fnames[0]).shape
    img_shape = (imshape[1], imshape[0])

    Hs = []
    for i, (obj2d, img2d) in enumerate(zip(obj2d_list, imgpoints)):
        H = homography_from_correspondences(obj2d, img2d)
        if H is None:
            raise RuntimeError(f"Не удалось вычислить гомографию для {fnames[i]}")
        Hs.append(H)
    
    print("Гомографии вычислены.")
    print("Линейная оценка внутренних параметров (Zhang)...")
    
    K_lin = estimate_K_from_H_list(Hs)
    print("K (линейно):\n", K_lin)

    extrinsics = []
    for H in Hs:
        rvec, tvec, Rmat = extract_extrinsics_from_H(H, K_lin)
        extrinsics.append(dict(rvec=rvec, tvec=tvec, R=Rmat))
    
    print("Экстринсики извлечены (по линейной K).")

    refined = None
    if not no_refine:
        print("Уточняю параметры через cv2.calibrateCamera (начальное K = линейное)...")
        refined = refine_with_opencv(objpoints, imgpoints, img_shape, K_init=K_lin)
        print("Refined K:\n", refined['camera_matrix'])
        print("Distortion coeffs:\n", refined['dist_coeffs'].ravel())
        print(f"RMSE: {refined['rmse']}")
        
        # Создаем списки для R и t отдельно
        R_list = []
        t_list = []
        for rv, tv in zip(refined['rvecs'], refined['tvecs']):
            R, _ = cv2.Rodrigues(rv)
            R_list.append(R)
            t_list.append(tv.reshape(3,))
    else:
        print("Пропускаю уточнение. Возвращаю линейные K и экстинсики.")
        refined = {
            'camera_matrix': K_lin, 
            'dist_coeffs': np.zeros((5,1)), 
            'rvecs': [e['rvec'] for e in extrinsics], 
            'tvecs': [e['tvec'] for e in extrinsics], 
            'rmse': None
        }
        # Создаем списки для R и t отдельно
        R_list = []
        t_list = []
        for e in extrinsics:
            R_list.append(e['R'])
            t_list.append(e['tvec'])

    print("\n=== ВИЗУАЛИЗАЦИЯ ОСЕЙ КООРДИНАТ ===")
    
    if not no_refine:
        K_final = refined['camera_matrix']
        rvecs_final = refined['rvecs']
        tvecs_final = refined['tvecs']
    else:
        K_final = K_lin
        rvecs_final = [e['rvec'] for e in extrinsics]
        tvecs_final = [e['tvec'] for e in extrinsics]
    
    visualize_calibration_results(fnames, objpoints, imgpoints, K_final, 
                                rvecs_final, tvecs_final, pattern, square_size, camera_name)

    print("Сохранение результатов в", output_file)
    
    # Преобразуем списки в numpy массивы
    R_array = np.array(R_list)  # Размер: (N, 3, 3)
    t_array = np.array(t_list)  # Размер: (N, 3)
    
    # Также сохраняем Rt для обратной совместимости
    Rt_array = np.array([np.hstack([R, t.reshape(3,1)]) for R, t in zip(R_list, t_list)])
    
    np.savez(output_file,
             K_initial=K_lin,
             K_refined=refined['camera_matrix'],
             dist_coeffs=refined['dist_coeffs'],
             rvecs=np.array([r.reshape(3,) for r in refined['rvecs']]),
             tvecs=np.array([t.reshape(3,) for t in refined['tvecs']]),
             R_matrices=R_array,          # Отдельно матрицы вращения
             t_vectors=t_array,           # Отдельно векторы трансляции
             Rt=Rt_array,                  # Также сохраняем Rt для обратной совместимости
             filenames=np.array(fnames),
             rmse=refined['rmse'])
    
    print("Готово. Выходные параметры:")
    print("K_refined:\n", refined['camera_matrix'])
    print("Отдельно сохранены R_matrices (N,3,3) и t_vectors (N,3)")
    print("Пример загрузки в Python:")
    print(f"  data = np.load('{output_file}', allow_pickle=True)")
    print("  K = data['K_refined']")
    print("  R0 = data['R_matrices'][0]  # первая матрица вращения 3x3")
    print("  t0 = data['t_vectors'][0]   # первый вектор трансляции 3x1")
    print("  # Также можно получить Rt: data['Rt'][0]  # первая матрица 3x4")

if __name__ == '__main__':
    main()