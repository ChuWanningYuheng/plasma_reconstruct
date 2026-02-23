"""
Функция, задающая модель излучения плазменной струи 
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from math import pi
import sys
import os
import matplotlib.ticker as ticker
def emission_model(x, y, z, X, Y, Z, voxel_size):
    """
    Точная реализация модели излучения из статьи:
    e(x, y, z) = 
        (1 - y) * (1 - cos(2π*(x + 0.5)^(15/32))) * 
        (1 - cos(2π*(z + 0.5)*(2.5y + 1)/(2.5y + 2)))
    для |x|,|z| < 0.5 и 0 < y < 1, и 0 в противном случае
    """
    # Нормализация координат в точном соответствии с формулой
    # x и z должны быть в диапазоне [-0.5, 0.5], y в [0, 1]
    x_norm = x / (X/2) * 0.5  # x в [-0.5, 0.5]
    z_norm = z / (Z/2) * 0.5  # z в [-0.5, 0.5]
    y_norm = y / Y            # y в [0, 1]
    
    # Инициализация поля нулями
    emission = np.zeros_like(x)
    
    # Точная маска для области определения как в статье
    mask = (np.abs(x_norm) < 0.5) & (np.abs(z_norm) < 0.5) & (y_norm > 0) & (y_norm < 1)
    
    # Вычисление только внутри области определения
    x_masked = x_norm[mask]
    y_masked = y_norm[mask]
    z_masked = z_norm[mask]
    
    # Точная реализация формулы из статьи
    term1 = 1 - y_masked
    term2 = 1 - np.cos(2 * np.pi * (x_masked + 0.5)**(15/32))
    term3_coeff = (2.5 * y_masked + 1) / (2.5 * y_masked + 2)
    term3 = 1 - np.cos(2 * np.pi * (z_masked + 0.5) * term3_coeff)
    
    emission[mask] = term1 * term2 * term3
    
    return emission