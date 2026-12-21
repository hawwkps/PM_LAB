"""Исследование высоты и подбор двух труб по двум критериям."""
from types import SimpleNamespace
import numpy as np
from model import Study


def depth_study(c, out):
    import matplotlib.pyplot as plt
    rows = []
    for h in np.arange(5., 15.1, 0.5):
        study = Study(SimpleNamespace(**{**vars(c), 'depth': h}))
        for i in np.argsort(study.A):
            r = study.calc(i)
            if min(r.n) > 1.5:
                rows.append([h, *c.sizes[i], r.mass, min(r.n), min(r.euler),
                             -1000*r.u[4, 1]])
                break
    if not rows:
        raise ValueError("Нет сечения для диапазона высот")
    np.savetxt(out/'depth.csv', rows, delimiter=';', fmt='%.10g',
               header='h_m;D_mm;t_mm;mass_kg;n_y;n_Euler;deflection_mm',
               comments='')
    data = np.array(rows)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout='constrained')
    for ax, col, label in zip(axes, [3, 6], ['Масса, кг', 'Прогиб, мм']):
        ax.plot(data[:, 0], data[:, col], 'o-', color='#124879')
        ax.set(xlabel='Высота у края h, м', ylabel=label)
        ax.grid(alpha=.3)
    fig.savefig(out/'depth.png', dpi=180)
    plt.close(fig)


def stable_pair(study, base):
    """Ранжирование по наибольшему использованию прочности или устойчивости."""
    demand = np.round(np.maximum(1/base.n, 1/base.euler), 8)
    order = np.argsort(study.A)
    best = None
    limit = base.mass
    for threshold in np.unique(demand)[:-1]:
        high = demand > threshold
        lengths = [study.mesh.L[~high].sum(), study.mesh.L[high].sum()]
        for j, large in enumerate(order):
            for small in order[:j]:
                mass = study.c.rho * (lengths @ study.A[[small, large]])
                if mass >= limit:
                    break
                r = study.calc(np.where(high, large, small))
                if min(r.n) > 1.5 and min(r.euler) > 1.5:
                    best, limit = r, r.mass
    return best
