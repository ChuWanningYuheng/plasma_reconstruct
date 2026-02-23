import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.join(os.getcwd(), 'func'))
from projection_math import *
from find_ring_center import find_ring_center


    
    
def img_point_to_cam_sys(centers, R, t, K):
    """
    Перевод из системы координат изображения в систему координат камеры точки обозначающий центр двигателя.
    В мировой системе координат z = 0. 3 столбец матрицы R поэтому не используется. 
    tvec - это координаты ценра мировой ск в ск камеры. если центр мировой ск это центр двигателя, то эта функция возвращает tvec 
    R - матрциа 3x3
    """
    u = centers[0]
    v = centers[1]
    img_coords = np.array([u, v, 1])
    r1  = R[:, 0]
    r2 = R[:, 1]
    H = np.column_stack([r1, r2, t.reshape(3)])     
    KH = K@H
    KH_inv = np.linalg.inv(KH)
    vec_world_not_norm = KH_inv @ img_coords
    vec_world_3 = vec_world_not_norm/vec_world_not_norm[2]
    vec_world = vec_world_3[0:2]
    vec_world = np.hstack([vec_world, [0]])
    vec_cam = R@vec_world + t.reshape(3)
    return vec_cam
    