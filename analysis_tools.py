"""Исследование высоты и подбор двух труб по двум критериям."""
from types import SimpleNamespace
import numpy as np
from model import Study

LIMIT = 1.5


def passes(r):
    """Запасы по текучести и по Эйлеру больше допустимого."""
    return min(r.n) > LIMIT and min(r.euler) > LIMIT


def fits(study, r, tube):
    """Стержни, которым при усилиях решения r достаточно трубы tube."""
    c = study.c
    force = np.maximum(abs(r.N), 1e-6)
    ok = c.yield_pa*study.A[tube]/force > LIMIT
    critical = np.pi**2*c.E*study.I[tube]/study.mesh.L**2
    return ok & ((r.N > -1e-6) | (critical/force > LIMIT))


def assign(study, small, large, steps=30):
    """Распределение пары труб с уточнением после изменения усилий."""
    ids = np.full(len(study.mesh.L), large)
    for _ in range(steps):
        r = study.calc(ids)
        new = np.where(fits(study, r, small), small, large)
        if np.array_equal(new, ids):
            return r if passes(r) else None
        ids = new
    return None


def stable_pair(study):
    """Самая лёгкая пара среди всех сочетаний труб каталога."""
    order = np.argsort(study.A)
    best = None
    for j, large in enumerate(order):
        for small in order[:j]:
            r = assign(study, small, large)
            if r is not None and (best is None or r.mass < best.mass):
                best = r
    return best


def depth_study(c, out):
    """Подбор труб при разной высоте фермы у края."""
    rows = []
    for h in np.arange(5., 15.1, 0.5):
        study = Study(SimpleNamespace(**{**vars(c), 'depth': h}))
        trials = [study.calc(i) for i in np.argsort(study.A)]
        r = next((r for r in trials if min(r.n) > LIMIT), None)
        stable = next((r for r in trials if passes(r)), None)
        pair = stable_pair(study)
        if r is None or stable is None or pair is None:
            raise ValueError(f"Нет сечения для высоты {h:g} м")
        rows.append([h, *c.sizes[r.ids[0]], r.mass, min(r.n), min(r.euler),
                     -1000*r.u[4, 1], *c.sizes[stable.ids[0]], stable.mass,
                     *c.sizes[min(pair.ids, key=lambda i: study.A[i])],
                     *c.sizes[max(pair.ids, key=lambda i: study.A[i])],
                     pair.mass, -1000*pair.u[4, 1]])
    np.savetxt(out/'depth.csv', rows, delimiter=';', fmt='%.10g', comments='',
               header='h_m;D_mm;t_mm;mass_kg;n_y;n_Euler;deflection_mm;'
                      'D_stable_mm;t_stable_mm;mass_stable_kg;'
                      'D_small_mm;t_small_mm;D_large_mm;t_large_mm;'
                      'mass_pair_kg;deflection_pair_mm')
    return np.array(rows)
