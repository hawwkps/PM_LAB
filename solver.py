"""Решение симметричной положительно определённой системы K u = F."""
import numpy as np


def cholesky(K, F):
    """Факторизация K = L Lᵀ и две треугольные подстановки."""
    n = len(F)
    L = np.zeros_like(K, dtype=float)
    y = np.zeros(n)
    u = np.zeros(n)
    for j in range(n):
        # Из столбца вычитаем вклад уже найденных столбцов L.
        col = K[j:, j] - L[j:, :j] @ L[j, :j]
        if col[0] <= np.finfo(float).eps * abs(K[j, j]) * n:
            raise ValueError(f"Проверьте связи и геометрию, уравнение {j+1}")
        L[j:, j] = col / np.sqrt(col[0])
        y[j] = (F[j] - L[j, :j] @ y[:j]) / L[j, j]
    for j in reversed(range(n)):
        u[j] = (y[j] - L[j+1:, j] @ u[j+1:]) / L[j, j]
    return u
