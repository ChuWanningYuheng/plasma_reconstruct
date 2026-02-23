"""
Все фукнции для загрузки и выгрузки данных симуляции для иммитации обработки реальных измерений 
"""
import re
def load_P_obs_from_png(folder_name):
    """Загружает PNG проекции и восстанавливает P_obs с правильным размером"""
    from PIL import Image
    
    # Загружаем информацию о размерах
    filename = os.path.join(folder_name, 'projection_info.npz')
    projection_info = np.load(filename, allow_pickle=True)
    n_cameras = projection_info['n_cameras']
    img_w = projection_info['img_w']
    img_h = projection_info['img_h']
    
    P_obs_loaded = []
    
    for cam_idx in range(n_cameras):
        # Загружаем PNG изображение
        img_path = os.path.join(folder_name, f"camera_1_projection.png")
        img = Image.open(img_path)
        img_array = np.array(img)
        
        # Убеждаемся, что изображение правильного размера
        if img_array.shape[:2] != (img_h, img_w):
            print(f"Предупреждение: размер изображения камеры {cam_idx+1} не совпадает")
            print(f"Ожидалось: {(img_h, img_w)}, получено: {img_array.shape[:2]}")
            # Изменяем размер к ожидаемому
            img = img.resize((img_w, img_h))
            img_array = np.array(img)
        
        # Если изображение RGB, преобразуем по формуле 1/3R + 1/3G + 1/3B
        if len(img_array.shape) == 3:
            img_gray = img_array[:,:,0]/3 + img_array[:,:,1]/3 + img_array[:,:,2]/3
        else:
            img_gray = img_array
        
        # Загружаем информацию для денормализации
        info = projection_info['projection_info'][cam_idx]
        
        # Денормализуем обратно к оригинальным значениям
        if info['max'] > info['min']:
            img_denormalized = img_gray * (info['max'] - info['min']) + info['min']
        else:
            img_denormalized = img_gray
        
        # Добавляем в общий массив
        P_obs_loaded.extend(img_denormalized.flatten())
    
    P_obs_loaded = np.array(P_obs_loaded)
    
    # Проверяем размер
    expected_size = n_cameras * img_w * img_h
    if P_obs_loaded.size != expected_size:
        print(f"Предупреждение: размер P_obs_loaded ({P_obs_loaded.size}) не совпадает с ожидаемым ({expected_size})")
        # Обрезаем или дополняем до нужного размера
        if P_obs_loaded.size > expected_size:
            P_obs_loaded = P_obs_loaded[:expected_size]
        else:
            padding = np.zeros(expected_size - P_obs_loaded.size)
            P_obs_loaded = np.concatenate([P_obs_loaded, padding])
    
    return P_obs_loaded, img_w, img_h

def load_real_photo(folder_path, img_h, img_w, n_cameras):
    from PIL import Image
    image_pathes = [os.path.join(folder_path, f) for f in os.listdir(folder_path) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_pathes.sort(key=lambda x: int(re.search(r'(\d+)', os.path.basename(x)).group(1)))
    print(image_pathes)
    P_obs_loaded = []
    
    for i, path in enumerate(image_pathes):
        # Загружаем PNG изображение
        img = Image.open(path)
        img_array = np.array(img)
        
        # Убеждаемся, что изображение правильного размера
        if img_array.shape[:2] != (img_h, img_w):
            print(f"Предупреждение: размер изображения камеры {i+1} не совпадает")
            print(f"Ожидалось: {(img_h, img_w)}, получено: {img_array.shape[:2]}")
            # Изменяем размер к ожидаемому
            img = img.resize((img_w, img_h))
            img_array = np.array(img)
        
        # Если изображение RGB, преобразуем по формуле 1/3R + 1/3G + 1/3B
        if len(img_array.shape) == 3:
            img_gray = img_array[:,:,0]/3 + img_array[:,:,1]/3 + img_array[:,:,2]/3
        else:
            img_gray = img_array
        

        # Добавляем в общий массив
        P_obs_loaded.extend(img_gray.flatten())
    
    P_obs_loaded = np.array(P_obs_loaded)
    
    # Проверяем размер
    expected_size = n_cameras * img_w * img_h
    if P_obs_loaded.size != expected_size:
        print(f"Предупреждение: размер P_obs_loaded ({P_obs_loaded.size}) не совпадает с ожидаемым ({expected_size})")
        # Обрезаем или дополняем до нужного размера
        if P_obs_loaded.size > expected_size:
            P_obs_loaded = P_obs_loaded[:expected_size]
        else:
            padding = np.zeros(expected_size - P_obs_loaded.size)
            P_obs_loaded = np.concatenate([P_obs_loaded, padding])
    
    return P_obs_loaded


def load_cam_positions(filename = 'projection_data/cameras.npz'):
    """Загружает cam_positions и параметры камер"""
    cameras_data = np.load(filename, allow_pickle=True)
    
    camera_data_loaded = cameras_data['cameras']
    try:
        center =  cameras_data['center']
        pixel_to_real_scale = cameras_data['pixel_to_real_scale']
    except:
        print('Данных по центру не обнаружено')
        center = None
        pixel_to_real_scale = None
    # Восстанавливаем структуру cams
    cams_loaded = []
    for i, cam_data in enumerate(camera_data_loaded):
        cams_loaded.append({
            'pos': np.array(cam_data['position']),
            'R': np.array(cam_data['rotation']),
            't': np.array(cam_data['translation']),
            'K': np.array(cam_data['intrinsic'])
        })
    
    return  cams_loaded, center, pixel_to_real_scale

import os
import numpy as np
import matplotlib.pyplot as plt

def save_projections_as_png(P_obs, cams, cam_positions, F_true, n_cameras, img_w, img_h, 
                           output_dir='projection_data', save_F_true=True):
    """
    Сохраняет проекции как PNG изображения и параметры камер в файлы.
    
    Parameters:
    -----------
    P_obs : ndarray
        Вектор наблюдаемых проекций формы (n_cameras * img_w * img_h,)
    cams : list
        Список словарей с параметрами камер
    cam_positions : ndarray
        Массив позиций камер формы (n_cameras, 3)
    F_true : ndarray
        Истинное поле излучения
    n_cameras : int
        Количество камер
    img_w : int
        Ширина изображения в пикселях
    img_h : int
        Высота изображения в пикселях
    output_dir : str, optional
        Папка для сохранения данных (по умолчанию 'projection_data')
    save_F_true : bool, optional
        Сохранять ли массив F_true (по умолчанию True)
    
    Returns:
    --------
    projection_info : list
        Список с информацией о проекциях для восстановления
    """
    
    # Создаем папку для сохранения данных
    os.makedirs(output_dir, exist_ok=True)
    
    # Сохраняем параметры камер
    camera_data = []
    for i, cam in enumerate(cams):
        camera_data.append({
            'position': cam['pos'].tolist(),
            'rotation': cam['R'].tolist(),
            'translation': cam['t'].tolist(),
            'intrinsic': cam['K'].tolist()
        })
    
    np.savez(f'{output_dir}/cameras.npz', 
             cameras=camera_data,
             cam_positions=cam_positions,
             image_res=(img_w, img_h),
             n_cameras=n_cameras)
    
    print(f"Сохранены данные {n_cameras} камер")
    
    # Сохраняем проекции как PNG с правильным размером
    projection_info = []
    for cam_idx in range(n_cameras):
        # Извлекаем проекцию для текущей камеры
        start_idx = cam_idx * img_w * img_h
        end_idx = (cam_idx + 1) * img_w * img_h
        projection_cam = P_obs[start_idx:end_idx].reshape(img_h, img_w)
        
        # Сохраняем оригинальные значения для нормализации
        min_val = projection_cam.min()
        max_val = projection_cam.max()
        
        # Нормализуем для сохранения как изображение
        if max_val > min_val:
            projection_normalized = (projection_cam - min_val) / (max_val - min_val)
        else:
            projection_normalized = projection_cam
        
        # Сохраняем как PNG с ПРАВИЛЬНЫМ РАЗМЕРОМ
        plt.figure(figsize=(img_w/100, img_h/100), dpi=100)
        plt.imshow(projection_normalized, cmap='hot', aspect='auto')
        plt.axis('off')
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(f'{output_dir}/camera_{cam_idx+1}_projection.png', 
                    dpi=100,
                    bbox_inches='tight', 
                    pad_inches=0)
        plt.close()
        
        # Сохраняем информацию для восстановления P_obs
        projection_info.append({
            'min': min_val,
            'max': max_val,
            'shape': (img_h, img_w)
        })
        
        print(f"Камера {cam_idx+1}: PNG проекция сохранена (размер: {img_w}x{img_h})")
    
    # Сохраняем информацию для восстановления
    np.savez(f'{output_dir}/projection_info.npz', 
             projection_info=projection_info,
             img_w=img_w, 
             img_h=img_h,
             n_cameras=n_cameras)
    
    # Сохраняем массив с истинными значениями (опционально)
    if save_F_true:
        np.savez(f'{output_dir}/F_true.npz', F_true=F_true)
        print("Массив с истинными значениями сохранён")
    
    print(f"Все данные сохранены в папку '{output_dir}'")
    
    return projection_info
