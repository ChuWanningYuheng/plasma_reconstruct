import numpy as np
import os

def save_reconstruction_data(F_recon_3d_filtered, xs, ys, zs, ny, nx, nz, vox_centers,
                            filename='reconstruction_data.npz', 
                            save_dir='reconstruction_results'):
    """
    Сохраняет данные реконструкции в npz-файл
    
    Parameters:
    -----------
    F_recon_3d_filtered : np.ndarray
        Отфильтрованный 3D массив реконструкции
    xs, ys, zs : np.ndarray
        Координаты по осям X, Y, Z (в мм)
    ny, nx, nz : int
        Размеры 3D сетки
    filename : str
        Имя файла для сохранения
    save_dir : str
        Папка для сохранения
    """
    # Создаем папку, если не существует
    os.makedirs(save_dir, exist_ok=True)
    
    # Полный путь к файлу
    filepath = os.path.join(save_dir, filename)
    
    # Сохраняем данные
    np.savez_compressed(
        filepath,
        F_recon_3d_filtered=F_recon_3d_filtered,
        xs=xs,
        ys=ys,
        zs=zs,
        ny=np.array([ny]),
        nx=np.array([nx]),
        nz=np.array([nz]),
        vox_centers = np.array([vox_centers])
    )
    
    print(f"✅ Данные сохранены: {filepath}")
    print(f"   Размер данных: {F_recon_3d_filtered.shape}")
    print(f"   Координаты X: [{xs[0]:.1f}, {xs[-1]:.1f}] мм")
    print(f"   Координаты Y: [{ys[0]:.1f}, {ys[-1]:.1f}] мм")
    print(f"   Координаты Z: [{zs[0]:.1f}, {zs[-1]:.1f}] мм")

def load_reconstruction_data(filename='reconstruction_data.npz', 
                           save_dir='reconstruction_results'):
    """
    Загружает данные реконструкции из npz-файла
    
    Parameters:
    -----------
    filename : str
        Имя файла для загрузки
    save_dir : str
        Папка с сохраненными данными
    
    Returns:
    --------
    dict : Словарь со всеми загруженными данными
    """
    # Полный путь к файлу
    filepath = os.path.join(save_dir, filename)
    
    # Проверяем существование файла
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"❌ Файл не найден: {filepath}")
    
    # Загружаем данные
    data = np.load(filepath, allow_pickle=True)
    
    # Извлекаем данные
    result = {
        'F_recon_3d_filtered': data['F_recon_3d_filtered'],
        'xs': data['xs'],
        'ys': data['ys'],
        'zs': data['zs'],
        'ny': int(data['ny'][0]),
        'nx': int(data['nx'][0]),
        'nz': int(data['nz'][0]),
        'vox_centers': data['vox_centers']
    }
    
    print(f"✅ Данные загружены: {filepath}")
    print(f"   Размер данных: {result['F_recon_3d_filtered'].shape}")
    print(f"   Размер сетки: {result['ny']}x{result['nx']}x{result['nz']}")
    
    return result
