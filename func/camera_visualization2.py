import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

class Arrow3D(FancyArrowPatch):
    """Класс для отрисовки 3D стрелок с метками"""
    def __init__(self, xs, ys, zs, *args, **kwargs):
        FancyArrowPatch.__init__(self, (0,0), (0,0), *args, **kwargs)
        self._verts3d = xs, ys, zs
    
    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0],ys[0]),(xs[1],ys[1]))
        return np.min(zs)

def visualize_virtual_cameras(virtual_cameras, figsize=(16, 12), target_point=None, 
                             show_frustum=True, show_rays=True, show_stats=True):
    """
    Визуализирует все камеры из virtual_cameras в 3D пространстве
    
    Parameters:
    -----------
    virtual_cameras : list of dict
        Список словарей с параметрами камер (как в вашем примере)
    figsize : tuple
        Размер фигуры
    target_point : numpy.ndarray, optional
        Целевая точка (если None, вычисляется как центр масс позиций камер)
    show_frustum : bool
        Показывать пирамиды видимости камер
    show_rays : bool
        Показывать лучи от камер к целевой точке
    show_stats : bool
        Показывать статистическую информацию
    
    Returns:
    --------
    fig : matplotlib.figure.Figure
        Фигура matplotlib
    ax : matplotlib.axes._subplots.Axes3DSubplot
        Ось matplotlib
    """
    
    def get_camera_position(R, t):
        """Вычисляет положение камеры в мировой системе координат"""
        return (-R @ t).flatten()
    
    def plot_camera(ax, cam, idx, color, camera_scale=100):
        """Рисует одну камеру с системой координат"""
        # Позиция камеры
        cam_pos = cam['pos']
        
        # Оси камеры (в мировой системе)
        x_axis = cam['R'][:, 0] * camera_scale
        y_axis = cam['R'][:, 1] * camera_scale  
        z_axis = cam['R'][:, 2] * camera_scale
        
        # Цвета осей
        axis_colors = ['#FF0000', '#00FF00', '#0000FF']  # Красный, зеленый, синий
        
        # Рисуем оси камеры
        for i, (axis, axis_color) in enumerate(zip([x_axis, y_axis, z_axis], axis_colors)):
            arrow = Arrow3D([cam_pos[0], cam_pos[0] + axis[0]],
                           [cam_pos[1], cam_pos[1] + axis[1]],
                           [cam_pos[2], cam_pos[2] + axis[2]],
                           mutation_scale=20, lw=2, arrowstyle='-|>', color=axis_color, alpha=0.8)
            ax.add_artist(arrow)
        
        # Точка камеры
        ax.scatter(*cam_pos, color=color, s=200, alpha=0.9, edgecolors='black', linewidth=1)
        
        # Метка камеры
        angle = cam.get('angle', 0)
        label = f"Cam {idx} ({angle}°)"
        ax.text(cam_pos[0], cam_pos[1], cam_pos[2], label, 
                color=color, fontsize=11, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        return cam_pos
    
    def plot_frustum(ax, cam, cam_pos, color, scale=200):
        """Рисует пирамиду видимости камеры"""
        if 'K' not in cam:
            return
        
        K = cam['K']
        R = cam['R']
        
        # Углы пирамиды видимости (в координатах камеры)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        # Вершины пирамиды в нормализованных координатах камеры
        near = scale * 0.1
        far = scale
        
        # Углы поля зрения
        # Исправлено: используем половину ширины и высоты изображения
        fov_x = 2 * np.arctan(cx / fx)
        fov_y = 2 * np.arctan(cy / fy)
        
        # Вершины пирамиды в системе координат камеры
        # Исправлено: правильные индексы для дальней грани
        vertices_cam = np.array([
            [0, 0, 0],  # Камера (0)
            [near * np.tan(fov_x/2), near * np.tan(fov_y/2), near],  # 1
            [-near * np.tan(fov_x/2), near * np.tan(fov_y/2), near],  # 2
            [-near * np.tan(fov_x/2), -near * np.tan(fov_y/2), near],  # 3
            [near * np.tan(fov_x/2), -near * np.tan(fov_y/2), near],  # 4
            [far * np.tan(fov_x/2), far * np.tan(fov_y/2), far],  # 5
            [-far * np.tan(fov_x/2), far * np.tan(fov_y/2), far],  # 6
            [-far * np.tan(fov_x/2), -far * np.tan(fov_y/2), far],  # 7
            [far * np.tan(fov_x/2), -far * np.tan(fov_y/2), far]   # 8
        ])
        
        # Преобразуем в мировую систему координат
        vertices_world = []
        for v in vertices_cam:
            v_world = cam_pos + R @ v
            vertices_world.append(v_world)
        vertices_world = np.array(vertices_world)
        
        # Рисуем линии пирамиды
        lines = [
            (0, 1), (0, 2), (0, 3), (0, 4),  # Ближние ребра
            (1, 5), (2, 6), (3, 7), (4, 8),  # Боковые ребра
            (5, 6), (6, 7), (7, 8), (8, 5)   # Дальняя грань
        ]
        
        for i, j in lines:
            ax.plot([vertices_world[i, 0], vertices_world[j, 0]],
                   [vertices_world[i, 1], vertices_world[j, 1]],
                   [vertices_world[i, 2], vertices_world[j, 2]],
                   color=color, alpha=0.3, linewidth=1)
    
    # Создаем фигуру
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # Цвета для камер
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    # Если целевая точка не задана, вычисляем как центр масс позиций камер
    if target_point is None:
        positions = np.array([cam['pos'] for cam in virtual_cameras])
        target_point = positions.mean(axis=0)
    
    # Визуализируем каждую камеру
    all_positions = []
    for i, cam in enumerate(virtual_cameras):
        color = colors[i % len(colors)]
        
        # Рисуем камеру
        cam_pos = plot_camera(ax, cam, i, color, camera_scale=200)
        all_positions.append(cam_pos)
        
        # Рисуем пирамиду видимости
        if show_frustum and 'K' in cam:
            plot_frustum(ax, cam, cam_pos, color, scale=500)
        
        # Рисуем луч к целевой точке
        if show_rays:
            ax.plot([cam_pos[0], target_point[0]],
                   [cam_pos[1], target_point[1]],
                   [cam_pos[2], target_point[2]],
                   color=color, alpha=0.4, linestyle='--', linewidth=1)
    
    # Целевая точка
    ax.scatter(*target_point, color='black', s=300, marker='*', label='Target', alpha=0.9)
    ax.text(*target_point, 'Target', color='black', fontsize=12, fontweight='bold')
    
    # Мировая система координат
    world_scale = 500
    ax.quiver(0, 0, 0, world_scale, 0, 0, color='r', arrow_length_ratio=0.1, 
              linewidth=3, alpha=0.7, label='X World')
    ax.quiver(0, 0, 0, 0, world_scale, 0, color='g', arrow_length_ratio=0.1, 
              linewidth=3, alpha=0.7, label='Y World')
    ax.quiver(0, 0, 0, 0, 0, world_scale, color='b', arrow_length_ratio=0.1, 
              linewidth=3, alpha=0.7, label='Z World')
    
    # Траектория камер
    positions_array = np.array(all_positions)
    ax.plot(positions_array[:, 0], positions_array[:, 1], positions_array[:, 2],
           'k-', alpha=0.5, linewidth=2, label='Camera Path')
    
    # Настройка осей
    ax.set_xlabel('X (mm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (mm)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z (mm)', fontsize=12, fontweight='bold')
    
    # Устанавливаем равный масштаб
    all_points = np.vstack([positions_array, target_point.reshape(1, -1)])
    max_range = np.ptp(all_points, axis=0).max() * 1.2
    mid_x = np.mean(all_points[:, 0])
    mid_y = np.mean(all_points[:, 1])
    mid_z = np.mean(all_points[:, 2])
    
    ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
    ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
    ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
    
    # Угол обзора
    ax.view_init(elev=25, azim=45)
    
    # Легенда
    ax.legend(loc='upper left', fontsize=10)
    
    # Заголовок
    ax.set_title('3D Visualization of Virtual Cameras', fontsize=16, fontweight='bold', pad=20)
    
    # Статистическая информация
    if show_stats:
        # Вычисляем статистику
        positions = np.array([cam['pos'] for cam in virtual_cameras])
        mean_pos = positions.mean(axis=0)
        distances = np.linalg.norm(positions - target_point, axis=1)
        
        stats_text = f"Total cameras: {len(virtual_cameras)}\n"
        stats_text += f"Mean position: [{mean_pos[0]:.1f}, {mean_pos[1]:.1f}, {mean_pos[2]:.1f}]\n"
        stats_text += f"Mean distance to target: {distances.mean():.1f} mm\n"
        stats_text += f"Distance range: {distances.min():.1f} - {distances.max():.1f} mm"
        
        ax.text2D(0.02, 0.98, stats_text, transform=ax.transAxes,
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8))
    
    # Подпись осей камер
    ax.text2D(0.02, 0.02, "Camera axes:\nRed: X (Right)\nGreen: Y (Up)\nBlue: Z (Forward)", 
             transform=ax.transAxes, fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
    
    plt.tight_layout()
    return fig, ax

