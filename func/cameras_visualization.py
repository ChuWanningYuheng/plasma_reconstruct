import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import matplotlib.patches as mpatches

class Arrow3D(FancyArrowPatch):
    """Класс для отрисовки 3D стрелок с метками"""
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs
    
    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)

def create_parallelepiped_model(x, y, z, X, Y, Z, voxel_size):
    """
    Простая модель параллелепипеда для отладки.
    Возвращает 1 внутри параллелепипеда, 0 снаружи.
    """
    intensity = np.zeros_like(x)
    x_center = (X) / 2
    y_center = 0
    z_center = 0
    length_x = 400
    width_y = 120
    height_z = 120
    
    x_min = x_center - length_x / 2
    x_max = x_center + length_x / 2
    y_min = y_center - width_y / 2
    y_max = y_center + width_y / 2
    z_min = z_center - height_z / 2
    z_max = z_center + height_z / 2
    
    mask = (x >= x_min) & (x <= x_max) & \
           (y >= y_min) & (y <= y_max) & \
           (z >= z_min) & (z <= z_max)
    intensity[mask] = 1.0
    
    return intensity

def project_3d_to_2d(points_3d, K, R, t):
    """Проецирует 3D точки в 2D координаты изображения"""
    # Преобразуем точки в однородные координаты
    if points_3d.shape[0] != 3:
        points_3d = points_3d.T
    n_points = points_3d.shape[1]
    points_homo = np.vstack([points_3d, np.ones((1, n_points))])
    
    # Проекционная матрица P = K[R|t]
    P = K @ np.hstack([R, t.reshape(3, 1)])
    
    # Проецируем точки
    points_2d_homo = P @ points_homo
    points_2d = points_2d_homo[:2, :] / points_2d_homo[2, :]
    
    return points_2d.T  # Возвращаем в форме (n_points, 2)

def get_visible_points(points_3d, K, R, t, image_width=5470, image_height=3647):
    """Определяет, какие точки видны камере"""
    # Проецируем точки
    points_2d = project_3d_to_2d(points_3d, K, R, t)
    
    # Проверяем, находятся ли точки в пределах изображения
    visible_mask = (points_2d[:, 0] >= 0) & (points_2d[:, 0] <= image_width) & \
                   (points_2d[:, 1] >= 0) & (points_2d[:, 1] <= image_height)
    
    return visible_mask, points_2d

def visualize_visible_points_per_camera(virtual_cameras, points_3d):
    """Визуализирует, какие точки видны с каждой камеры в 3D"""
    # Параметры изображения
    image_width = int(virtual_cameras[0]['K'][0, 2] * 2)
    image_height = int(virtual_cameras[0]['K'][1, 2] * 2)
    
    fig = plt.figure(figsize=(20, 15))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFA500']
    camera_names = ['Камера 0 (0°)', 'Камера 1 (24°)', 'Камера 2 (48°)', 'Камера 3 (72°)', 'Камера 4 (96°)']
    
    # Создаем 6 графиков: 5 для отдельных камер + 1 общий (2x3 сетка)
    axes = []
    for i in range(5):
        ax = fig.add_subplot(2, 3, i+1, projection='3d')
        axes.append(ax)
    ax_combined = fig.add_subplot(2, 3, 6, projection='3d')
    axes.append(ax_combined)
    
    # Для каждой камеры определяем видимые точки
    all_visible_masks = []
    
    for i, (cam, color, name) in enumerate(zip(virtual_cameras, colors, camera_names)):
        ax = axes[i]
        
        # Определяем видимые точки
        visible_mask, _ = get_visible_points(
            points_3d, cam['K'], cam['R'], cam['t'], 
            image_width, image_height
        )
        all_visible_masks.append(visible_mask)
        
        # Все точки (серым)
        ax.scatter(points_3d[0, :], points_3d[1, :], points_3d[2, :],
                  c='gray', alpha=0.1, s=1, label='Все точки')
        
        # Видимые точки (цветом)
        ax.scatter(points_3d[0, visible_mask], points_3d[1, visible_mask], 
                  points_3d[2, visible_mask],
                  c=color, alpha=0.6, s=10, label=f'Видимые ({np.sum(visible_mask)} точек)')
        
        # Позиция камеры
        cam_pos = cam['pos']
        ax.scatter(*cam_pos, color=color, s=200, alpha=0.9, 
                  edgecolors='black', linewidth=1, marker='^', label='Камера')
        
        # Луч от камеры к центру
        ax.plot([cam_pos[0], 0], [cam_pos[1], 0], [cam_pos[2], 0],
               color=color, alpha=0.5, linestyle='--')
        
        # Настройки
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'{name}\nВидимость: {100*np.sum(visible_mask)/points_3d.shape[1]:.1f}%')
        ax.legend(fontsize=8)
        ax.view_init(elev=20, azim=45)
    
    # Общий график: какие точки видны хотя бы одной камерой
    ax_combined = axes[5]
    
    # Точки, видимые хотя бы одной камерой
    visible_any = np.zeros(points_3d.shape[1], dtype=bool)
    for mask in all_visible_masks:
        visible_any = visible_any | mask
    
    # Точки, не видимые ни одной камерой
    not_visible = ~visible_any
    
    # Визуализация
    if np.sum(not_visible) > 0:
        ax_combined.scatter(points_3d[0, not_visible], points_3d[1, not_visible], 
                           points_3d[2, not_visible],
                           c='gray', alpha=0.1, s=1, label='Не видимые')
    
    # Раскрашиваем по количеству камер, которые видят точку
    visibility_count = np.sum(all_visible_masks, axis=0)
    
    # Цветовая карта: от синего (1 камера) до красного (5 камер)
    for count in range(1, 6):
        mask = visibility_count == count
        if np.sum(mask) > 0:
            if count == 1:
                color = '#4ECDC4'  # голубой
            elif count == 2:
                color = '#45B7D1'  # синий
            elif count == 3:
                color = '#96CEB4'  # зеленый
            elif count == 4:
                color = '#FF6B6B'  # красный
            else:  # count == 5
                color = '#FF0000'  # ярко-красный
            
            ax_combined.scatter(points_3d[0, mask], points_3d[1, mask], 
                               points_3d[2, mask],
                               c=color, alpha=0.6, s=10, 
                               label=f'Видно {count} камерами ({np.sum(mask)} точек)')
    
    # Камеры на общем графике
    for i, (cam, color) in enumerate(zip(virtual_cameras, colors)):
        cam_pos = cam['pos']
        ax_combined.scatter(*cam_pos, color=color, s=100, alpha=0.7, 
                          edgecolors='black', linewidth=1, marker='^')
        ax_combined.text(cam_pos[0], cam_pos[1], cam_pos[2], 
                        f'Cam{i}', color=color, fontsize=9)
    
    # Статистика
    stats_text = f"Всего точек: {points_3d.shape[1]}\n"
    for count in range(1, 6):
        n_points = np.sum(visibility_count == count)
        percent = 100 * n_points / points_3d.shape[1]
        stats_text += f"Видно {count} камерами: {n_points} ({percent:.1f}%)\n"
    
    n_not_visible = np.sum(not_visible)
    percent_not_visible = 100 * n_not_visible / points_3d.shape[1]
    stats_text += f"Не видно ни одной: {n_not_visible} ({percent_not_visible:.1f}%)"
    
    ax_combined.text2D(0.02, 0.98, stats_text, transform=ax_combined.transAxes,
                      fontsize=9, verticalalignment='top',
                      bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8))
    
    ax_combined.set_xlabel('X')
    ax_combined.set_ylabel('Y')
    ax_combined.set_zlabel('Z')
    ax_combined.set_title('Общая видимость точек\n(цвет показывает количество камер, видящих точку)')
    ax_combined.legend(fontsize=8, loc='upper right')
    ax_combined.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    plt.show()
    
    # Вывод статистики
    print("\n" + "="*60)
    print("ДЕТАЛЬНАЯ СТАТИСТИКА ВИДИМОСТИ:")
    print("="*60)
    print(f"Всего точек в параллелепипеде: {points_3d.shape[1]}")
    print()
    
    for count in range(1, 6):
        n_points = np.sum(visibility_count == count)
        percent = 100 * n_points / points_3d.shape[1]
        print(f"Точек, видимых {count} камерами: {n_points:4d} ({percent:6.1f}%)")
    
    n_not_visible = np.sum(not_visible)
    percent_not_visible = 100 * n_not_visible / points_3d.shape[1]
    print(f"Точек, не видимых ни одной камерой: {n_not_visible:4d} ({percent_not_visible:6.1f}%)")
    
    # Среднее количество камер, видящих каждую точку
    avg_cam_per_point = np.mean(visibility_count)
    print(f"\nВ среднем каждая точка видна {avg_cam_per_point:.2f} камерам")
    
    # Процент точек, видимых хотя бы N камерами
    print("\nКумулятивная статистика:")
    for n in range(1, 6):
        n_points = np.sum(visibility_count >= n)
        percent = 100 * n_points / points_3d.shape[1]
        print(f"Точек, видимых хотя бы {n} камерами: {n_points:4d} ({percent:6.1f}%)")


def visualize_cameras_with_fov(virtual_cameras, F_true=None, vox_centers=None, 
                               xs=None, ys=None, zs=None, Xc=None, Yc=None, Zc=None,
                               show_3d=True, show_2d_projection=True):
    """
    Визуализирует камеры с областью зрения и проверяет видимость параллелепипеда
    
    Parameters:
    -----------
    virtual_cameras : list of dict
        Список словарей с параметрами камер
    F_true : numpy.ndarray, optional
        Массив интенсивности параллелепипеда (1 внутри, 0 снаружи)
    vox_centers : numpy.ndarray, optional
        Центры вокселей в форме (n_voxels, 3)
    xs, ys, zs : numpy.ndarray, optional
        1D массивы координат
    Xc, Yc, Zc : numpy.ndarray, optional
        3D массивы координат сетки
    show_3d : bool
        Показывать 3D визуализацию
    show_2d_projection : bool
        Показывать 2D проекции на изображения камер
    """
    
    # 1. Определяем точки внутри параллелепипеда
    if F_true is not None:
        # Если передан F_true, используем его для создания маски
        if vox_centers is not None:
            # vox_centers в форме (n_voxels, 3)
            mask = F_true.flatten() > 0
            points_3d = vox_centers[mask].T  # Форма (3, n_points)
        elif Xc is not None and Yc is not None and Zc is not None:
            # Имеем 3D сетку
            mask = F_true.flatten() > 0
            points_3d = np.array([
                Xc.flatten()[mask],
                Yc.flatten()[mask],
                Zc.flatten()[mask]
            ])
        else:
            raise ValueError("Для использования F_true необходим либо vox_centers, либо Xc,Yc,Zc")
    else:
        # Если F_true не передан, создаем параллелепипед из существующей сетки
        if vox_centers is not None:
            # Создаем модель на основе центров вокселей
            F_true = create_parallelepiped_model(
                vox_centers[:, 0], vox_centers[:, 1], vox_centers[:, 2],
                X=658, Y=400, Z=400, voxel_size=20
            )
            mask = F_true > 0
            points_3d = vox_centers[mask].T
        elif Xc is not None:
            # Создаем модель на основе 3D сетки
            F_true = create_parallelepiped_model(
                Xc.flatten(), Yc.flatten(), Zc.flatten(),
                X=658, Y=400, Z=400, voxel_size=20
            )
            mask = F_true.flatten() > 0
            points_3d = np.array([
                Xc.flatten()[mask],
                Yc.flatten()[mask],
                Zc.flatten()[mask]
            ])
        else:
            # Создаем новую сетку
            X, Y, Z = 658, 400, 400
            voxel_size = 20
            xs = np.arange(-X/2, X/2, voxel_size)
            ys = np.arange(-Y/2, Y/2, voxel_size)
            zs = np.arange(-Z/2, Z/2, voxel_size)
            Xc, Yc, Zc = np.meshgrid(xs, ys, zs, indexing='ij')
            
            F_true = create_parallelepiped_model(
                Xc.flatten(), Yc.flatten(), Zc.flatten(),
                X, Y, Z, voxel_size
            )
            mask = F_true.flatten() > 0
            points_3d = np.array([
                Xc.flatten()[mask],
                Yc.flatten()[mask],
                Zc.flatten()[mask]
            ])
    
    print(f"Всего точек в параллелепипеде: {points_3d.shape[1]}")
    visualize_visible_points_per_camera(virtual_cameras, points_3d)
    
    if show_3d:
        # 3D визуализация
        fig_3d = plt.figure(figsize=(16, 12))
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        
        # Параллелепипед
        ax_3d.scatter(points_3d[0, ::10], points_3d[1, ::10], points_3d[2, ::10], 
                     c='blue', alpha=0.1, s=1, label='Параллелепипед')
        
        # Камеры
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFA500']
        for i, cam in enumerate(virtual_cameras):
            color = colors[i]
            cam_pos = cam['pos']
            
            # Позиция камеры
            ax_3d.scatter(*cam_pos, color=color, s=200, alpha=0.9, 
                         edgecolors='black', linewidth=1)
            
            # Метка камеры
            angle = cam.get('angle', 0)
            ax_3d.text(cam_pos[0], cam_pos[1], cam_pos[2], 
                      f"Cam {i} ({angle}°)", color=color, fontsize=10)
            
            # Луч к центру
            ax_3d.plot([cam_pos[0], 0], [cam_pos[1], 0], [cam_pos[2], 0],
                      color=color, alpha=0.3, linestyle='--')
        
        # Центр системы координат
        ax_3d.scatter(0, 0, 0, color='red', s=100, marker='*', label='Центр')
        
        # Настройки 3D графика
        ax_3d.set_xlabel('X (mm)')
        ax_3d.set_ylabel('Y (mm)')
        ax_3d.set_zlabel('Z (mm)')
        ax_3d.set_title('3D: Камеры и параллелепипед')
        ax_3d.legend()
        ax_3d.view_init(elev=20, azim=45)
        ax_3d.grid(True, alpha=0.3)
    
    if show_2d_projection:
        # 2D проекции на каждую камеру
        n_cams = len(virtual_cameras)
        fig_2d, axes_2d = plt.subplots(2, 3, figsize=(20, 12))
        axes_2d = axes_2d.flatten()
        
        # Параметры изображения из калибровочной матрицы
        image_width = int(virtual_cameras[0]['K'][0, 2] * 2)  # 2 * cx
        image_height = int(virtual_cameras[0]['K'][1, 2] * 2)  # 2 * cy
        
        # Статистика видимости
        visibility_stats = []
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFA500']
        
        for i, (cam, ax) in enumerate(zip(virtual_cameras, axes_2d[:n_cams])):
            color = colors[i]
            angle = cam.get('angle', 0)
            
            # Определяем видимые точки
            visible_mask, points_2d = get_visible_points(
                points_3d, cam['K'], cam['R'], cam['t'], 
                image_width, image_height
            )
            
            # Статистика
            n_visible = np.sum(visible_mask)
            n_total = points_3d.shape[1]
            visibility_percent = 100 * n_visible / n_total if n_total > 0 else 0
            
            visibility_stats.append({
                'camera': f'Cam {i} ({angle}°)',
                'visible': n_visible,
                'total': n_total,
                'percent': visibility_percent
            })
            
            # Визуализация 2D проекции
            # Границы изображения
            ax.add_patch(mpatches.Rectangle((0, 0), image_width, image_height,
                                           fill=False, color='black', linewidth=2,
                                           label='Границы изображения'))
            
            # Все точки (серым)
            if np.sum(~visible_mask) > 0:
                ax.scatter(points_2d[~visible_mask, 0], points_2d[~visible_mask, 1],
                          c='gray', alpha=0.1, s=5, label='Вне поля зрения')
            
            # Видимые точки (цветом камеры)
            if np.sum(visible_mask) > 0:
                ax.scatter(points_2d[visible_mask, 0], points_2d[visible_mask, 1],
                          c=color, alpha=0.3, s=10, label=f'Видимые ({n_visible} точек)')
            
            # Центр изображения
            ax.scatter([image_width/2], [image_height/2], color='red', s=50, marker='+',
                      label='Центр изображения')
            
            # Настройки графика
            ax.set_xlabel('X пиксель')
            ax.set_ylabel('Y пиксель')
            ax.set_title(f'Камера {i} ({angle}°)\n'
                        f'Видно: {n_visible}/{n_total} точек ({visibility_percent:.1f}%)')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(-500, image_width + 500)
            ax.set_ylim(-500, image_height + 500)
            ax.invert_yaxis()  # Инвертируем ось Y (как в изображениях)
            ax.legend(loc='upper right', fontsize=8)
        
        # Скрываем лишние оси, если они есть
        for i in range(n_cams, len(axes_2d)):
            axes_2d[i].set_visible(False)
        
        plt.tight_layout()
        
        # Вывод статистики
        print("\n" + "="*60)
        print("СТАТИСТИКА ВИДИМОСТИ ПАРАЛЛЕЛЕПИПЕДА:")
        print("="*60)
        for stat in visibility_stats:
            print(f"{stat['camera']:20} | Видно: {stat['visible']:5d} / {stat['total']:5d} "
                  f"| {stat['percent']:6.1f}%")
        
        # Общая статистика
        total_visible = sum([s['visible'] for s in visibility_stats])
        total_points = visibility_stats[0]['total']  # одинаковое для всех камер
        overall_percent = 100 * total_visible / (total_points * n_cams) if total_points > 0 else 0
        
        print("-"*60)
        print(f"Средняя видимость: {overall_percent:.1f}%")
        
        # Визуализация видимости с разных сторон
        fig_summary, ax_summary = plt.subplots(figsize=(12, 6))
        
        cameras = [s['camera'] for s in visibility_stats]
        percents = [s['percent'] for s in visibility_stats]
        
        bars = ax_summary.bar(cameras, percents, color=colors[:len(cameras)])
        ax_summary.set_ylabel('Видимость (%)')
        ax_summary.set_title('Видимость параллелепипеда с разных камер')
        ax_summary.set_ylim(0, 100)
        ax_summary.grid(True, alpha=0.3, axis='y')
        
        # Добавляем значения на столбцы
        for bar, percent in zip(bars, percents):
            height = bar.get_height()
            ax_summary.text(bar.get_x() + bar.get_width()/2., height + 1,
                           f'{percent:.1f}%', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
    
    plt.show()