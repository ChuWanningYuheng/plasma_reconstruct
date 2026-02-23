"""
Все функции для визуализации распределений в струе
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from math import pi
import os
from scipy.spatial import cKDTree
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap

def plot_3d_slices(f_best, xs, ys, zs, ny, nx, nz, F_true=None, idx = 'Data'):
    """
    Визуализация 3D данных через сечения по трем осям
    
    Parameters:
    f_best: array_like 
        Восстановленный 3D массив (в виде плоского вектора)
    xs, ys, zs: array_like
        Координаты по осям X, Y, Z в мм
    ny, nx, nz: int
        Размеры 3D сетки
    F_true: array_like, optional
        Исходный 3D массив (в виде плоского вектора)
    """
    dirname = f"Slices_{nx}_{idx}"
    os.makedirs(dirname, exist_ok = True)
    # Преобразуем в 3D массивы с правильным порядком осей
    f_best_3d = f_best.reshape(ny, nx, nz)
    
    if F_true is not None:
        F_true_3d = F_true.reshape(ny, nx, nz)

    print(f"Форма 3D массива: {f_best_3d.shape}")
    print(f"Ожидаем: Y={ny}, X={nx}, Z={nz}")

    # Вычисляем индексы средних сечений
    mid_y_idx = np.argmin(np.abs(ys)) + 3
    mid_x_idx =  np.argmin(np.abs(xs - 160)) 
    mid_z_idx = nz // 2

    # Определяем количество столбцов в зависимости от наличия F_true
    ncols = 2 if F_true is not None else 1

    # ФИГУРА 1: СРЕЗ ПО Y (средний) - ГОРИЗОНТАЛЬНЫЙ СРЕЗ
    plt.figure(figsize=(4 * ncols, 3))
    
    if F_true is not None:
        plt.subplot(1, ncols, 1)
        plt.imshow(F_true_3d[mid_y_idx, :, :].T, origin='lower', 
                   extent=[xs[0], xs[-1], zs[0], zs[-1]], cmap='hot', aspect='auto')
        plt.title(f'Истинный срез (Y={ys[mid_y_idx]:.1f} мм)')
        plt.xlabel('X (мм)')
        plt.ylabel('Z (мм)')
        plt.colorbar()

    plt.subplot(1, ncols, ncols)
    plt.imshow(f_best_3d[mid_y_idx, :, :].T, origin='lower', 
               extent=[xs[0], xs[-1], zs[0], zs[-1]], cmap='hot', aspect='auto')
    title = 'Восстановленный срез' if F_true is not None else f'Срез (Y={ys[mid_y_idx]:.1f} мм)'
    plt.title(f'{title} (Y={ys[mid_y_idx]:.1f} мм)')
    plt.xlabel('X (мм)')
    plt.ylabel('Z (мм)')
    plt.colorbar()

    plt.tight_layout()
    filename = os.path.join(dirname, "XZ.png")
    plt.savefig(filename)
    plt.show()

    # ФИГУРА 2: СРЕЗ ПО X (средний) - ФРОНТАЛЬНЫЙ СРЕЗ
    plt.figure(figsize=(4 * ncols, 3))
    
    if F_true is not None:
        plt.subplot(1, ncols, 1)
        plt.imshow(F_true_3d[:, mid_x_idx, :].T, origin='lower', 
                   extent=[ys[0], ys[-1], zs[0], zs[-1]], cmap='hot', aspect='auto')
        plt.title(f'Истинный срез (X={xs[mid_x_idx]:.1f} мм)')
        plt.xlabel('Y (мм)')
        plt.ylabel('Z (мм)')
        plt.colorbar()

    plt.subplot(1, ncols, ncols)
    plt.imshow(f_best_3d[:, mid_x_idx, :].T, origin='lower', 
               extent=[ys[0], ys[-1], zs[0], zs[-1]], cmap='hot', aspect='auto')
    title = 'Восстановленный срез' if F_true is not None else f'Срез (X={xs[mid_x_idx]:.1f} мм)'
    plt.title(f'{title} (X={xs[mid_x_idx]:.1f} мм)')
    plt.xlabel('Y (мм)')
    plt.ylabel('Z (мм)')
    plt.colorbar()

    plt.tight_layout()
    filename = os.path.join(dirname, "YZ.png")
    plt.savefig(filename)
    plt.show()

    # ФИГУРА 3: СРЕЗ ПО Z (средний) - ВЕРТИКАЛЬНЫЙ СРЕЗ
    plt.figure(figsize=(4 * ncols, 3))
    
    if F_true is not None:
        plt.subplot(1, ncols, 1)
        plt.imshow(F_true_3d[:, :, mid_z_idx], origin='lower', 
                   extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap='hot', aspect='auto')
        plt.title(f'Истинный срез (Z={zs[mid_z_idx]:.1f} мм)')
        plt.xlabel('X (мм)')
        plt.ylabel('Y (мм)')
        plt.colorbar()

    plt.subplot(1, ncols, ncols)
    plt.imshow(f_best_3d[:, :, mid_z_idx], origin='lower', 
               extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap='hot', aspect='auto')
    title = 'Восстановленный срез' if F_true is not None else f'Срез (Z={zs[mid_z_idx]:.1f} мм)'
    plt.title(f'{title} (Z={zs[mid_z_idx]:.1f} мм)')
    plt.xlabel('X (мм)')
    plt.ylabel('Y (мм)')
    plt.colorbar()
    filename = os.path.join(dirname, "XY.png")
    plt.savefig(filename)
    plt.tight_layout()
    plt.show()
   


# ------------------------------------------------------------
# 3D ВИЗУАЛИЗАЦИЯ С ПОВОРОТОМ КАМЕРЫ ДЛЯ ВИДА СБОКУ
# ------------------------------------------------------------

def plot_3d_isosurface_side(vox_centers, F_true, nx, ny, nz, xs, ys, zs, threshold=0.2):
    """3D визуализация с видом сбоку на струю"""
    try:
        from skimage import measure
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError:
        print("skimage не доступна, будет использован 3D scatter.")
        return False

    # Преобразуем в 3D массив с правильным порядком осей (ny, nx, nz)
    vol = F_true.reshape((ny, nx, nz))
    
    # Для marching_cubes нужно переставить оси в порядок (nx, ny, nz)
    vol_transposed = vol.transpose(1, 0, 2)  # теперь (nx, ny, nz)
    
    try:
        verts, faces, normals, values = measure.marching_cubes(vol_transposed, level=threshold)
        
        # Преобразуем индексы в координаты
        verts_xyz = np.empty_like(verts)
        verts_xyz[:, 0] = np.interp(verts[:, 0], np.arange(nx), xs)  # X
        verts_xyz[:, 1] = np.interp(verts[:, 1], np.arange(ny), ys)  # Y  
        verts_xyz[:, 2] = np.interp(verts[:, 2], np.arange(nz), zs)  # Z

        # СОЗДАЕМ ДВА ГРАФИКА РЯДОМ
        fig = plt.figure(figsize=(18, 8))  # Увеличиваем ширину для двух графиков
        
        # ПЕРВЫЙ ГРАФИК: вид сбоку (ось Z вертикально, Y горизонтально)
        ax1 = fig.add_subplot(121, projection='3d')
        
        mesh1 = Poly3DCollection(verts_xyz[faces], alpha=0.7)
        mesh1.set_edgecolor('none')
        mesh1.set_facecolor((1.0, 0.5, 0.0, 0.7))  # оранжевый цвет
        
        ax1.add_collection3d(mesh1)
        
        ax1.set_xlim(xs[0], xs[-1])
        ax1.set_ylim(ys[0], ys[-1])
        ax1.set_zlim(zs[0], zs[-1])
        
        ax1.set_xlabel('X (мм)')    # горизонталь вправо
        ax1.set_ylabel('Y (мм)')    # вглубь
        ax1.set_zlabel('Z (мм)')    # вертикаль
        ax1.set_title('Вид 1: X вправо, Y вглубь, Z вверх')
        
        # Настраиваем вид для первого графика
        # elev - наклон вверх/вниз, azim - вращение вокруг вертикали
        ax1.view_init(elev=20, azim=45)  # диагональный вид
        
        # ВТОРОЙ ГРАФИК: ось X смотрит строго вправо
        ax2 = fig.add_subplot(122, projection='3d')
        
        mesh2 = Poly3DCollection(verts_xyz[faces], alpha=0.7)
        mesh2.set_edgecolor('none')
        mesh2.set_facecolor((0.0, 0.5, 1.0, 0.7))  # синий цвет для различия
        
        ax2.add_collection3d(mesh2)
        
        ax2.set_xlim(xs[0], xs[-1])
        ax2.set_ylim(ys[0], ys[-1])
        ax2.set_zlim(zs[0], zs[-1])
        
        ax2.set_xlabel('X (мм)')    # горизонталь строго вправо
        ax2.set_ylabel('Y (мм)')    # вертикаль
        ax2.set_zlabel('Z (мм)')    # вглубь
        
        ax2.set_title('Вид 2: X строго вправо, Y вверх, Z вглубь')
        
        # ДЛЯ ТОГО, ЧТОБЫ X СМОТРЕЛ ВПРАВО:
        # Смотрим вдоль оси Z (она уходит вглубь)
        # Ось X становится горизонталью, Y - вертикалью
        ax2.view_init(elev=0, azim=90)  # elev=0 (не наклоняем), azim=90 (смотрим сбоку)
        
        # Или альтернативно - поворачиваем на 90 градусов вокруг Z:
        # ax2.view_init(elev=0, azim=0)   # X вправо, Y вверх, Z на нас
        
        plt.tight_layout()
        plt.show()
        return True
        
    except Exception as e:
        print(f"Ошибка при построении изоповерхности: {e}")
        return False
def plot_3d_isosurface_with_cameras(vox_centers, F_true, nx, ny, nz, xs, ys, zs, 
                                   cams, threshold=0.2, camera_scale=100):
    """3D визуализация струи и камер с их ориентацией"""
    try:
        from skimage import measure
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError:
        print("skimage не доступна, будет использован 3D scatter.")
        return False

    # Преобразуем в 3D массив с правильным порядком осей
    vol = F_true.reshape((ny, nx, nz))
    vol_transposed = vol.transpose(1, 0, 2)  # теперь (nx, ny, nz)
    
    try:
        verts, faces, normals, values = measure.marching_cubes(vol_transposed, level=threshold)
        
        # Преобразуем индексы в координаты
        verts_xyz = np.empty_like(verts)
        verts_xyz[:, 0] = np.interp(verts[:, 0], np.arange(nx), xs)  # X
        verts_xyz[:, 1] = np.interp(verts[:, 1], np.arange(ny), ys)  # Y  
        verts_xyz[:, 2] = np.interp(verts[:, 2], np.arange(nz), zs)  # Z

        # СОЗДАЕМ ГРАФИК
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Рисуем изоповерхность плазмы
        mesh = Poly3DCollection(verts_xyz[faces], alpha=0.7)
        mesh.set_edgecolor('none')
        mesh.set_facecolor((1.0, 0.5, 0.0, 0.5))  # оранжевый цвет плазмы
        ax.add_collection3d(mesh)
        
        # РИСУЕМ КАМЕРЫ И ИХ ОРИЕНТАЦИЮ
        for i, cam in enumerate(cams):
            # Позиция камеры
            cam_pos = cam['pos']
            
            # Вектор зрения камеры
            # Матрица вращения R задает ориентацию камеры
            # Обычно камера смотрит вдоль оси Z в своей системе координат
            # В мировой системе координат это направление задается третьим столбцом R
            view_direction = cam['R'][:, 2]  # ось Z камеры в мировой системе
            
            # Вектор смещения t (часто это положение камеры в ее системе координат)
            tvec = cam['t']
            
            # 1. Точка положения камеры
            ax.scatter(cam_pos[0], cam_pos[1], cam_pos[2], 
                      color='red', s=100, label=f'Camera {i}' if i == 0 else "")
            
            # 2. Вектор зрения (синий)
            # Масштабируем вектор для лучшей видимости
            view_end = cam_pos + view_direction * camera_scale
            ax.quiver(cam_pos[0], cam_pos[1], cam_pos[2],
                     view_direction[0] * camera_scale,
                     view_direction[1] * camera_scale,
                     view_direction[2] * camera_scale,
                     color='blue', alpha=0.8, arrow_length_ratio=0.1,
                     label=f'View dir {i}' if i == 0 else "")
            
            # 3. Оси камеры (X - красный, Y - зеленый, Z - синий)
            # Получаем оси камеры из матрицы вращения
            cam_x_axis = cam['R'][:, 0]  # ось X камеры
            cam_y_axis = cam['R'][:, 1]  # ось Y камеры
            cam_z_axis = cam['R'][:, 2]  # ось Z камеры (вектор зрения)
            
            # Масштаб для осей
            axis_scale = camera_scale * 0.5
            
            # Ось X (красная)
            ax.quiver(cam_pos[0], cam_pos[1], cam_pos[2],
                     cam_x_axis[0] * axis_scale,
                     cam_x_axis[1] * axis_scale,
                     cam_x_axis[2] * axis_scale,
                     color='red', alpha=0.6, arrow_length_ratio=0.1)
            
            # Ось Y (зеленая)
            ax.quiver(cam_pos[0], cam_pos[1], cam_pos[2],
                     cam_y_axis[0] * axis_scale,
                     cam_y_axis[1] * axis_scale,
                     cam_y_axis[2] * axis_scale,
                     color='green', alpha=0.6, arrow_length_ratio=0.1)
            
            # Ось Z (синяя, уже нарисована как вектор зрения)
            
            # 4. Текст с номером камеры
            ax.text(cam_pos[0], cam_pos[1], cam_pos[2], 
                   f'Cam {i}', color='black', fontsize=9,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))
        
        # Устанавливаем правильные пределы осей
        # ax.set_xlim(xs[0], xs[-1])
        # ax.set_ylim(ys[0], ys[-1])
        # ax.set_zlim(zs[0], zs[-1])
        
        ax.set_xlabel('X (мм)')
        ax.set_ylabel('Y (мм)')
        ax.set_zlabel('Z (мм)')
        ax.set_title(f'3D визуализация струи и камер (threshold={threshold})')
        
        # Создаем легенду
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=(1.0, 0.5, 0.0, 0.5), edgecolor='none', label='Плазма'),
            Patch(facecolor='red', edgecolor='none', label='Камеры'),
            Patch(facecolor='blue', edgecolor='none', label='Векторы зрения'),
            Patch(facecolor='green', edgecolor='none', label='Ось Y камер'),
            Patch(facecolor='red', edgecolor='none', label='Ось X камер')
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        
        # Выбираем хороший угол обзора
        ax.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        plt.show()
        
        # ВТОРОЙ ГРАФИК: вид сверху (для лучшего понимания расположения камер)
        fig2 = plt.figure(figsize=(12, 8))
        ax2 = fig2.add_subplot(111, projection='3d')
        
        # Рисуем плазму снова
        mesh2 = Poly3DCollection(verts_xyz[faces], alpha=0.7)
        mesh2.set_edgecolor('none')
        mesh2.set_facecolor((1.0, 0.5, 0.0, 0.5))
        ax2.add_collection3d(mesh2)
        
        # Рисуем камеры (только позиции и векторы зрения)
        for i, cam in enumerate(cams):
            cam_pos = cam['pos']
            view_direction = cam['R'][:, 2]
            
            # Точка камеры
            ax2.scatter(cam_pos[0], cam_pos[1], cam_pos[2], 
                       color='red', s=100)
            
            # Вектор зрения
            view_end = cam_pos + view_direction * camera_scale
            ax2.quiver(cam_pos[0], cam_pos[1], cam_pos[2],
                      view_direction[0] * camera_scale,
                      view_direction[1] * camera_scale,
                      view_direction[2] * camera_scale,
                      color='blue', alpha=0.8, arrow_length_ratio=0.1)
            
            # Номер камеры
            ax2.text(cam_pos[0], cam_pos[1], cam_pos[2], 
                    f'Cam {i}', color='black', fontsize=8)
        
        # Настраиваем оси
        ax2.set_xlim(xs[0], xs[-1])
        ax2.set_ylim(ys[0], ys[-1])
        ax2.set_zlim(zs[0], zs[-1])
        
        ax2.set_xlabel('X (мм)')
        ax2.set_ylabel('Y (мм)')
        ax2.set_zlabel('Z (мм)')
        ax2.set_title('Вид сверху на струю и камеры')
        
        # Вид сверху
        ax2.view_init(elev=90, azim=0)
        
        plt.tight_layout()
        plt.show()
        
        # ТРЕТИЙ ГРАФИК: информация о камерах в табличном виде
        print("\n" + "="*80)
        print("ИНФОРМАЦИЯ О КАМЕРАХ:")
        print("="*80)
        
        for i, cam in enumerate(cams):
            print(f"\nКАМЕРА {i}:")
            print(f"  Позиция (pos): [{cam['pos'][0]:.1f}, {cam['pos'][1]:.1f}, {cam['pos'][2]:.1f}] мм")
            print(f"  Смещение (t):  [{cam['t'][0]:.1f}, {cam['t'][1]:.1f}, {cam['t'][2]:.1f}]")
            print(f"  Направление зрения (R[:,2]): [{cam['R'][0,2]:.3f}, {cam['R'][1,2]:.3f}, {cam['R'][2,2]:.3f}]")
            
            # Рассчитываем, куда смотрит камера (примерно)
            # Камера смотрит вдоль своей оси Z
            view_target = cam['pos'] + cam['R'][:, 2] * 1000  # на 1 метр вперед
            print(f"  Примерная цель (pos + R[:,2]*1000): [{view_target[0]:.1f}, {view_target[1]:.1f}, {view_target[2]:.1f}] мм")
            
            # Расстояние до центра струи (примерно в центре области)
            center = np.array([(xs[0] + xs[-1])/2, (ys[0] + ys[-1])/2, (zs[0] + zs[-1])/2])
            distance = np.linalg.norm(cam['pos'] - center)
            print(f"  Расстояние до центра области: {distance:.1f} мм")
        
        # Создаем простую 2D проекцию положения камер
        fig3, axs3 = plt.subplots(1, 3, figsize=(15, 5))
        
        # Проекция XY
        axs3[0].scatter([cam['pos'][0] for cam in cams], 
                       [cam['pos'][1] for cam in cams], 
                       c=range(len(cams)), cmap='tab10', s=100)
        for i, cam in enumerate(cams):
            axs3[0].annotate(f'{i}', (cam['pos'][0], cam['pos'][1]), 
                           xytext=(5, 5), textcoords='offset points')
        axs3[0].set_xlabel('X (мм)')
        axs3[0].set_ylabel('Y (мм)')
        axs3[0].set_title('Проекция XY (вид сверху)')
        axs3[0].grid(True, alpha=0.3)
        
        # Проекция XZ
        axs3[1].scatter([cam['pos'][0] for cam in cams], 
                       [cam['pos'][2] for cam in cams], 
                       c=range(len(cams)), cmap='tab10', s=100)
        for i, cam in enumerate(cams):
            axs3[1].annotate(f'{i}', (cam['pos'][0], cam['pos'][2]), 
                           xytext=(5, 5), textcoords='offset points')
        axs3[1].set_xlabel('X (мм)')
        axs3[1].set_ylabel('Z (мм)')
        axs3[1].set_title('Проекция XZ (вид сбоку)')
        axs3[1].grid(True, alpha=0.3)
        
        # Проекция YZ
        axs3[2].scatter([cam['pos'][1] for cam in cams], 
                       [cam['pos'][2] for cam in cams], 
                       c=range(len(cams)), cmap='tab10', s=100)
        for i, cam in enumerate(cams):
            axs3[2].annotate(f'{i}', (cam['pos'][1], cam['pos'][2]), 
                           xytext=(5, 5), textcoords='offset points')
        axs3[2].set_xlabel('Y (мм)')
        axs3[2].set_ylabel('Z (мм)')
        axs3[2].set_title('Проекция YZ (вид спереди)')
        axs3[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"Ошибка при построении изоповерхности: {e}")
        import traceback
        traceback.print_exc()
        return False
def plot_3d_scatter_side(vox_centers, F_true, xs, ys, zs, max_points=5000):
    """3D визуализация с помощью облака точек с видом сбоку"""
    # Уменьшение числа точек для производительности
    N = vox_centers.shape[0]
    if N > max_points:
        # Выбираем случайные точки, но предпочтительно с высокой интенсивностью
        prob = F_true / np.sum(F_true)
        idx = np.random.choice(N, size=max_points, p=prob, replace=False)
    else:
        idx = np.arange(N)

    pts = vox_centers[idx]
    vals = F_true[idx]
    
    # Создаем оранжевую цветовую карту
    from matplotlib.colors import LinearSegmentedColormap
    colors = [(0.0, 0.0, 0.0), (0.4, 0.1, 0.0), (0.8, 0.3, 0.0), 
              (1.0, 0.5, 0.0), (1.0, 0.7, 0.2), (1.0, 0.9, 0.6)]
    cmap_orange = LinearSegmentedColormap.from_list('orange_fire', colors)
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], 
                   c=vals, cmap=cmap_orange, s=20, alpha=0.6, depthshade=True)
    
    plt.colorbar(sc, label='Интенсивность')
    ax.set_xlabel('X (мм)')
    ax.set_ylabel('Y (мм)')
    ax.set_zlabel('Z (мм)')
    ax.set_title('3D визуализация струи - вид сбоку')
    
    # Устанавливаем правильные пределы
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(ys[0], ys[-1]) 
    ax.set_zlim(zs[0], zs[-1])
    
    # ПОВОРАЧИВАЕМ КАМЕРУ ДЛЯ ВИДА СБОКУ:
    # Струя направлена вдоль Y, поэтому для вида сбоку поворачиваем на 90 градусов
    ax.view_init(elev=15, azim=0)  # azim=0 - смотрим вдоль оси X
    
    plt.tight_layout()
    plt.show()

def plot_3d_volume_comparison(vox_centers, F_true, f_best, nx, ny, nz, xs, ys, zs,
                              threshold=0.05, alpha_scale=2.0, elev=20, azim=-60):
    """
    Сравнительная объемная визуализация истинного и восстановленного распределения
    с градиентной цветовой картой и фильтрацией нулевых значений.
    """
    # Создаем оранжевую градиентную цветовую карту
    colors_orange = [(0.0, 0.0, 0.0, 0.0),      # полностью прозрачный для низких значений
                    (0.4, 0.1, 0.0, 0.3),      # темно-оранжевый
                    (0.8, 0.3, 0.0, 0.6),      # оранжевый
                    (1.0, 0.5, 0.0, 0.8),      # ярко-оранжевый
                    (1.0, 0.7, 0.2, 0.9),      # светло-оранжевый
                    (1.0, 0.9, 0.6, 1.0)]      # желто-оранжевый
    
    cmap_orange = LinearSegmentedColormap.from_list('orange_gradient', colors_orange)
    
    # Преобразуем данные в 3D массивы с правильным порядком осей
    vol_true = F_true.reshape((ny, nx, nz))
    vol_best = f_best.reshape((ny, nx, nz))
    
    # Создаем сетку координат с правильной ориентацией
    Yv, Xv, Zv = np.meshgrid(ys, xs, zs, indexing='ij')
    
    # Создаем маски для отсечения нулевых и слабых значений
    mask_true = vol_true > threshold
    mask_best = vol_best > threshold
    
    # Подготовка данных для истинного распределения
    x_true, y_true, z_true = Xv[mask_true], Yv[mask_true], Zv[mask_true]
    c_true = vol_true[mask_true]
    
    # Подготовка данных для восстановленного распределения
    x_best, y_best, z_best = Xv[mask_best], Yv[mask_best], Zv[mask_best]
    c_best = vol_best[mask_best]
    
    # Создаем фигуру с двумя подграфиками
    fig = plt.figure(figsize=(16, 7))
    
    # 1. Истинное распределение
    ax1 = fig.add_subplot(121, projection='3d')
    
    # Нормализуем интенсивности для цветовой карты
    norm_true = plt.Normalize(vmin=c_true.min(), vmax=c_true.max())
    colors_true = cmap_orange(norm_true(c_true))
    colors_true[:, 3] = np.clip(c_true * alpha_scale, 0.1, 0.9)  # прозрачность от интенсивности
    
    # Визуализируем истинное распределение
    scatter1 = ax1.scatter(y_true, z_true, x_true, 
                          c=colors_true, s=15, marker='o', 
                          linewidths=0, depthshade=True)
    
    # Настройки для истинного распределения
    ax1.set_xlabel('Y (мм) →')
    ax1.set_ylabel('Z (мм) ↑')
    ax1.set_zlabel('X (мм) ⊙')
    ax1.set_xlim(ys[0], ys[-1])
    ax1.set_ylim(zs[0], zs[-1])
    ax1.set_zlim(xs[0], xs[-1])
    ax1.view_init(elev=elev, azim=azim)
    ax1.set_box_aspect((1.8, 1, 0.7))
    ax1.set_title('Истинное распределение струи')
    
    # Добавляем цветовую шкалу
    cbar1 = plt.colorbar(plt.cm.ScalarMappable(norm=norm_true, cmap=cmap_orange), 
                        ax=ax1, shrink=0.6, aspect=20)
    cbar1.set_label('Интенсивность')
    
    # 2. Восстановленное распределение
    ax2 = fig.add_subplot(122, projection='3d')
    
    # Нормализуем интенсивности для цветовой карты
    norm_best = plt.Normalize(vmin=c_best.min(), vmax=c_best.max())
    colors_best = cmap_orange(norm_best(c_best))
    colors_best[:, 3] = np.clip(c_best * alpha_scale, 0.1, 0.9)  # прозрачность от интенсивности
    
    # Визуализируем восстановленное распределение
    scatter2 = ax2.scatter(y_best, z_best, x_best, 
                          c=colors_best, s=15, marker='o', 
                          linewidths=0, depthshade=True)
    
    # Настройки для восстановленного распределения
    ax2.set_xlabel('Y (мм) →')
    ax2.set_ylabel('Z (мм) ↑')
    ax2.set_zlabel('X (мм) ⊙')
    ax2.set_xlim(ys[0], ys[-1])
    ax2.set_ylim(zs[0], zs[-1])
    ax2.set_zlim(xs[0], xs[-1])
    ax2.view_init(elev=elev, azim=azim)
    ax2.set_box_aspect((1.8, 1, 0.7))
    ax2.set_title('Восстановленное распределение струи')
    
    # Добавляем цветовую шкалу
    cbar2 = plt.colorbar(plt.cm.ScalarMappable(norm=norm_best, cmap=cmap_orange), 
                        ax=ax2, shrink=0.6, aspect=20)
    cbar2.set_label('Интенсивность')
    
    plt.tight_layout()
    plt.show()
    
    # Статистика для информации
    print(f"Истинное распределение: {np.sum(mask_true)} вокселей выше порога {threshold}")
    print(f"Восстановленное распределение: {np.sum(mask_best)} вокселей выше порога {threshold}")

# Функция для отдельной визуализации восстановленного распределения
def plot_3d_reconstructed_volume(vox_centers, f_best, nx, ny, nz, xs, ys, zs,
                                 threshold=0.05, alpha_scale=2.0, elev=20, azim=-60):
    """
    Объемная визуализация только восстановленного распределения
    с градиентной цветовой картой и фильтрацией нулевых значений.
    """
    # Создаем оранжевую градиентную цветовую карту
    colors_orange = [(0.0, 0.0, 0.0, 0.0),
                    (0.4, 0.1, 0.0, 0.3),
                    (0.8, 0.3, 0.0, 0.6),
                    (1.0, 0.5, 0.0, 0.8),
                    (1.0, 0.7, 0.2, 0.9),
                    (1.0, 0.9, 0.6, 1.0)]
    
    cmap_orange = LinearSegmentedColormap.from_list('orange_gradient', colors_orange)
    
    # Преобразуем данные в 3D массив с правильным порядком осей
    vol_best = f_best.reshape((ny, nx, nz))
    
    # Создаем сетку координат с правильной ориентацией
    Yv, Xv, Zv = np.meshgrid(ys, xs, zs, indexing='ij')
    
    # Создаем маску для отсечения нулевых и слабых значений
    mask_best = vol_best > threshold
    
    # Подготовка данных для восстановленного распределения
    x_best, y_best, z_best = Xv[mask_best], Yv[mask_best], Zv[mask_best]
    c_best = vol_best[mask_best]
    
    # Создаем фигуру
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Нормализуем интенсивности для цветовой карты
    norm_best = plt.Normalize(vmin=c_best.min(), vmax=c_best.max())
    colors_best = cmap_orange(norm_best(c_best))
    colors_best[:, 3] = np.clip(c_best * alpha_scale, 0.1, 0.9)
    
    # Визуализируем восстановленное распределение
    scatter = ax.scatter(y_best, z_best, x_best, 
                        c=colors_best, s=15, marker='o', 
                        linewidths=0, depthshade=True)
    
    # Настройки графика
    ax.set_xlabel('Y (мм) →')
    ax.set_ylabel('Z (мм) ↑')
    ax.set_zlabel('X (мм) ⊙')
    ax.set_xlim(ys[0], ys[-1])
    ax.set_ylim(zs[0], zs[-1])
    ax.set_zlim(xs[0], xs[-1])
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.8, 1, 0.7))
    ax.set_title('Восстановленное распределение струи')
    
    # Добавляем цветовую шкалу
    cbar = plt.colorbar(plt.cm.ScalarMappable(norm=norm_best, cmap=cmap_orange), 
                       ax=ax, shrink=0.6, aspect=20)
    cbar.set_label('Интенсивность')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Восстановленное распределение: {np.sum(mask_best)} вокселей выше порога {threshold}")
def visualize_real_geometry(cam_positions, angles=[0, 90, 180, 270]):
    """
    Визуализирует реальную геометрию установки с камерами относительно струи
    Струя направлена вдоль оси X, длина 250 мм
    """
    fig = plt.figure(figsize=(15, 12))
    
    # Длина струи
    jet_length = cam_positions[0][0]
    
    # 3D вид
    ax1 = fig.add_subplot(211, projection='3d')
    
    # Струя в начале координат и направлена вдоль оси X (длина 250 мм)
    ax1.quiver(0, 0, 0, jet_length, 0, 0, color='red', linewidth=4, 
               arrow_length_ratio=0.1, label=f'Плазменная струя ({jet_length} мм)')
    ax1.scatter(0, 0, 0, c='red', s=100, marker='o')
    
    # Позиции камер
    colors = ['blue', 'green', 'orange', 'purple']
    labels = [f'Камера {angle}°' for angle in angles]
    
    for i, (pos, color, label) in enumerate(zip(cam_positions, colors, labels)):
        # Позиция камеры
        ax1.scatter(pos[0], pos[1], pos[2], c=color, s=100, label=label)
        
        # Линии от камер к струе
        ax1.plot([pos[0], 0], [pos[1], 0], [pos[2], 0], 
                color=color, linestyle='--', alpha=0.3)
    
    ax1.set_xlabel('X (мм) - Направление струи')
    ax1.set_ylabel('Y (мм)') 
    ax1.set_zlabel('Z (мм)')
    ax1.set_title(f'3D вид: Расположение камер относительно струи\n(Струя {jet_length} мм по оси X)')
    ax1.legend()
    
    # Вид спереди (YZ плоскость) - смотрим вдоль оси X (по направлению струи)
    ax4 = fig.add_subplot(212)
    for i, (pos, color, label) in enumerate(zip(cam_positions, colors, labels)):
        ax4.scatter(pos[1], pos[2], c=color, s=100, label=label)
        ax4.plot([pos[1], 0], [pos[2], 0], color=color, linestyle='--', alpha=0.5)
    
    ax4.scatter(0, 0, c='red', s=100, label='Начало струи')
    ax4.set_xlabel('Y (мм)')
    ax4.set_ylabel('Z (мм)')
    ax4.set_title('Вид по направлению струи (YZ плоскость)\nСтруя перпендикулярна плоскости')
    ax4.legend()
    ax4.grid(True)
    ax4.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()
    
    # Вывод информации о геометрии
    print("\n=== РЕАЛЬНАЯ ГЕОМЕТРИЯ УСТАНОВКИ ===")
    print(f"Ориентация: Струя направлена вдоль оси X, длина {jet_length} мм")
    for i, (pos, angle) in enumerate(zip(cam_positions, angles)):
        distance = np.linalg.norm(pos)
        print(f"Камера {angle}°:")
        print(f"  Позиция: X={pos[0]:.1f}мм, Y={pos[1]:.1f}мм, Z={pos[2]:.1f}мм")
        print(f"  Расстояние до струи: {distance:.1f}мм")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def plot_3d_jet(f_best, xs, ys, zs, ny, nx, nz, 
                threshold=0.05, alpha_scale=2.0, 
                angles=[0, 45, 90, 135, 180, 225, 270, 315]):
    """
    3D визуализация струи с разных ракурсов с нормализацией данных.
    
    Parameters:
    -----------
    f_best : array_like
        Восстановленный 3D массив (в виде плоского вектора)
    xs, ys, zs : array_like
        Координаты по осям X, Y, Z в мм
    ny, nx, nz : int
        Размеры 3D сетки
    threshold : float
        Порог отсечения слабых значений (от 0 до 1)
    alpha_scale : float
        Коэффициент масштабирования прозрачности
    angles : list
        Список азимутальных углов обзора (в градусах)
    """
    # Преобразуем в 3D массив
    volume = f_best.reshape(ny, nx, nz)
    
    # Нормализуем данные
    vmin, vmax = volume.min(), volume.max()
    if vmax > vmin:
        volume_norm = (volume - vmin) / (vmax - vmin)
    else:
        volume_norm = volume
    
    # Создаем градиентную цветовую карту (оранжевая гамма)
    colors = [
        (0.0, 0.0, 0.0, 0.0),      # полностью прозрачный
        (0.3, 0.1, 0.0, 0.3),      # темный оранжевый
        (0.7, 0.3, 0.0, 0.7),      # оранжевый
        (1.0, 0.5, 0.0, 0.9),      # ярко-оранжевый
        (1.0, 0.8, 0.4, 1.0)       # светло-оранжевый
    ]
    cmap = LinearSegmentedColormap.from_list('jet_gradient', colors)
    
    # Создаем сетку координат
    Yg, Xg, Zg = np.meshgrid(ys, xs, zs, indexing='ij')
    
    # Применяем порог
    mask = volume_norm > threshold
    points = volume_norm[mask]
    
    # Подготавливаем координаты точек
    x_pts, y_pts, z_pts = Xg[mask], Yg[mask], Zg[mask]
    
    # Создаем фигуру с несколькими ракурсами
    n_angles = len(angles)
    cols = min(4, n_angles)
    rows = (n_angles + cols - 1) // cols
    
    fig = plt.figure(figsize=(cols * 5, rows * 4))
    
    for i, angle in enumerate(angles):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
        
        # Настраиваем цвета точек
        colors = cmap(points)
        colors[:, 3] = np.clip(points * alpha_scale, 0.1, 0.9)
        
        # Визуализируем точки
        ax.scatter(y_pts, z_pts, x_pts,  # Переупорядочиваем оси для правильного вида
                  c=colors, s=15, marker='o', 
                  linewidths=0, depthshade=True)
        
        # Настраиваем оси
        ax.set_xlabel('Y (мм)')
        ax.set_ylabel('Z (мм)')
        ax.set_zlabel('X (мм)')
        
        # Устанавливаем равные масштабы
        max_range = np.array([
            xs[-1] - xs[0], 
            ys[-1] - ys[0], 
            zs[-1] - zs[0]
        ]).max() / 2.0
        
        mid_x, mid_y, mid_z = (xs[0] + xs[-1])/2, (ys[0] + ys[-1])/2, (zs[0] + zs[-1])/2
        
        ax.set_xlim(mid_y - max_range, mid_y + max_range)
        ax.set_ylim(mid_z - max_range, mid_z + max_range)
        ax.set_zlim(mid_x - max_range, mid_x + max_range)
        
        # Устанавливаем угол обзора
        ax.view_init(elev=20, azim=angle)
        
        ax.set_title(f'Азимут: {angle}°')
    
    plt.suptitle('3D распределение интенсивности в струе', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # Дополнительный вид сбоку (полезный ракурс)
    fig2 = plt.figure(figsize=(10, 8))
    ax2 = fig2.add_subplot(111, projection='3d')
    
    # Визуализируем точки
    colors = cmap(points)
    colors[:, 3] = np.clip(points * alpha_scale, 0.1, 0.9)
    
    ax2.scatter(y_pts, z_pts, x_pts, 
               c=colors, s=20, marker='o', 
               linewidths=0, depthshade=True)
    
    ax2.set_xlabel('Y (мм)', fontsize=12)
    ax2.set_ylabel('Z (мм)', fontsize=12)
    ax2.set_zlabel('X (мм)', fontsize=12)
    
    # Для вида сбоку смотрим вдоль оси Y
    ax2.view_init(elev=15, azim=0)
    ax2.set_title('Вид сбоку на струю', fontsize=14)
    
    plt.tight_layout()
    plt.show()
    
    # Вывод статистики
    print(f"Всего точек: {len(points)}")
    print(f"Максимальная интенсивность: {vmax:.4f}")
    print(f"Минимальная интенсивность: {vmin:.4f}")
    print(f"Порог отсечения: {threshold}")
    print(f"Точек выше порога: {len(points)} ({100*len(points)/(ny*nx*nz):.1f}%)")