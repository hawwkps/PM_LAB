"""Таблицы, контроль равновесия и цветовые поля."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, LogNorm
from matplotlib.ticker import FuncFormatter
from schemes import BAR, FORCE, WIDTH, arrow, ru, save, support
from vtk_export import write_vtk

COMMA = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')
                      .replace('-', '−'))
TOP = 10        # запасы выше этого значения показаны одним цветом


def field(study, height=2.75):
    """Оси со стрелками и опорами, общие для всех полей."""
    m, c = study.mesh, study.c
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    for i in study.supports:
        support(ax, m.xy[i], 2.4)
    low, right = -7, c.B+c.width+9
    left, top = -c.width-6, c.H+c.depth+c.rise+7
    ax.set(aspect='equal', xlim=(left, right+2), ylim=(low, top+1))
    ax.set_xticks(np.arange(0, c.B+1, 20))
    ax.set_yticks(np.arange(0, top-6, 10))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    arrow(ax, (left, low), (right+2, low), 'black', lw=.8)
    arrow(ax, (left, low), (left, top+1), 'black', lw=.8)
    ax.set_xlabel('x, м', loc='right', labelpad=1)
    ax.set_ylabel('y, м', loc='top', rotation=0, labelpad=-2)
    return fig, ax


def note(ax, point, text, shift):
    ax.annotate(text, xy=point, xytext=np.array(point)+shift, fontsize=7.5,
                ha='center', va='center', zorder=9,
                bbox=dict(fc='white', ec='0.5', lw=.5, pad=2),
                arrowprops=dict(arrowstyle='-', lw=.6, color='0.3'))


def colorbar(fig, ax, obj, label):
    bar = fig.colorbar(obj, ax=ax, shrink=.85, pad=.02, aspect=18,
                       format=COMMA)
    bar.set_label(label)
    return bar


def plot_shape(study, r, path):
    m, c = study.mesh, study.c
    fig, ax = field(study)
    ax.add_collection(LineCollection(m.xy[m.bars], colors='0.55', lw=1,
                                     ls='--', label='исходная сетка'))
    ax.add_collection(LineCollection((m.xy+c.scale*r.u)[m.bars], colors=BAR,
                                     lw=1.8, label='деформированная сетка, '
                                     f'перемещения ×{c.scale:g}'))
    ax.legend(loc='lower center', bbox_to_anchor=(.47, .2), frameon=False)
    save(fig, path)


def plot_displacement(study, r, path):
    m, c = study.mesh, study.c
    size = np.linalg.norm(r.u, axis=1)*1000
    moved = m.xy+c.scale*r.u
    fig, ax = field(study)
    ax.add_collection(LineCollection(m.xy[m.bars], colors='0.7', lw=.8,
                                     ls='--'))
    ax.add_collection(LineCollection(moved[m.bars], colors='0.35', lw=.9))
    obj = ax.scatter(*moved.T, c=size, s=34, cmap='viridis', zorder=5,
                     ec='black', lw=.5)
    k = size.argmax()
    note(ax, moved[k], f'max {ru(size[k])} мм (узел {k+1})', (0, -10))
    colorbar(fig, ax, obj, '|u|, мм')
    save(fig, path)


def plot_bars(study, values, label, extremes=(), **style):
    m = study.mesh
    fig, ax = field(study)
    obj = ax.add_collection(LineCollection(m.xy[m.bars], array=values, lw=3,
                                           capstyle='round', **style))
    for k, text, shift in extremes:
        note(ax, m.xy[m.bars[k]].mean(0), text, shift)
    bar = colorbar(fig, ax, obj, label)
    return fig, bar


def plot_stress(study, r, path):
    v = r.stress/1e6
    # Из симметричной пары отмечается стержень с меньшим номером.
    high = np.flatnonzero(v > v.max()-1e-6)[0]
    low = np.flatnonzero(v < v.min()+1e-6)[0]
    limit = abs(v).max()
    side = 24 if study.mesh.xy[study.mesh.bars[high], 0].mean() < 15 else 4
    fig, _ = plot_bars(
        study, v, 'σ, МПа (+ растяжение)',
        [(high, f'max {ru(v[high])} (стержень {high+1})', (side, -17)),
         (low, f'min {ru(v[low])} (стержень {low+1})', (-14, 8))],
        cmap='coolwarm', norm=Normalize(-limit, limit))
    save(fig, path)


def plot_reserve(study, r, path):
    k = np.flatnonzero(r.n < min(r.n)+1e-6)[0]
    fig, bar = plot_bars(
        study, np.minimum(r.n, TOP), '$n_т$',
        [(k, f'min {ru(r.n[k], 3)} (стержень {k+1})', (4, -12))],
        cmap='RdYlBu', norm=LogNorm(1.5, TOP))
    bar.minorticks_off()
    bar.set_ticks([1.5, 2, 3, 5, TOP],
                  labels=['1,5', '2', '3', '5', f'≥{TOP}'])
    save(fig, path)


def plot_size(study, sizes, path):
    types, v = np.unique(sizes, axis=0, return_inverse=True)
    v = v.ravel()
    m = study.mesh
    fig, ax = field(study)
    for k, (d, t) in enumerate(types):
        ax.add_collection(LineCollection(
            m.xy[m.bars[v == k]], colors=('#5b9bd5', FORCE)[k], lw=(1.6, 3)[k],
            label=f'{d:g}×{t:g}'.replace('.', ',')
            + f' мм, {np.sum(v == k)} шт.'))
    ax.legend(loc='lower center', bbox_to_anchor=(.47, .2), frameon=False)
    save(fig, path)


def plot_depth(rows, path, chosen):
    """Масса и прогиб в зависимости от высоты у края."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    h = rows[:, 0]
    for ax, columns, label in (
            (axes[0], ((3, '1'), (9, '2'), (14, '3')), 'm, т'),
            (axes[1], ((6, '1'), (15, '3')), '|v|, мм')):
        for col, name in columns:
            y = rows[:, col]/(1000 if ax is axes[0] else 1)
            style = {'1': 'o-', '2': 's--', '3': '^-'}[name]
            color = {'1': BAR, '2': '#7f7f7f', '3': FORCE}[name]
            ax.plot(h, y, style, color=color, ms=3, lw=1.3)
            ax.text(h[-1]+.3, y[-1], name, color=color, va='center')
        ax.set_ylim(0)
        ax.set_xlim(h[0]-.5, h[-1]+1.4)
        ax.axvline(chosen, color='black', lw=.7, ls=':')
        ax.grid(lw=.4, alpha=.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.plot(1, 0, '>k', ms=4, transform=ax.transAxes, clip_on=False)
        ax.plot(0, 1, '^k', ms=4, transform=ax.transAxes, clip_on=False)
        ax.set_xlabel('h, м', loc='right')
        ax.set_ylabel(label, loc='top', rotation=0, labelpad=-8)
    fig.tight_layout(w_pad=2)
    save(fig, path)


def export(folder, study, r):
    folder.mkdir(exist_ok=True)
    m, c = study.mesh, study.c

    def table(name, header, rows):
        np.savetxt(folder/name, rows, delimiter=';', header=header,
                   comments='', fmt='%.10g')

    mag = np.linalg.norm(r.u, axis=1)*1000
    sizes = np.array(c.sizes)[r.ids]
    table('nodes.csv', 'id;x_m;y_m;ux_mm;uy_mm;total_mm;Rx_N;Ry_N',
          np.c_[1+np.arange(len(m.xy)), m.xy, r.u*1000, mag, r.R])
    table('bars.csv', 'id;i;j;L_m;D_mm;t_mm;N_kN;sigma_MPa;n_y;n_Euler',
          np.c_[1+np.arange(len(m.L)), m.bars+1, m.L, sizes, r.N/1000,
                r.stress/1e6, r.n, r.euler])
    write_vtk(folder/'mesh.vtk', m, r, sizes)
    np.savetxt(folder/'K.csv', r.K, delimiter=';')
    np.savetxt(folder/'F.csv', r.F, delimiter=';')
    info = dict(mass_kg=r.mass, cost_rub=r.cost, n_y=min(r.n),
                n_Euler=min(r.euler), max_mm=max(mag),
                node=int(mag.argmax()+1), bar=int(r.n.argmin()+1),
                residual_N=r.residual)
    info = {k: v if isinstance(v, int) else float(v) for k, v in info.items()}
    (folder/'summary.json').write_text(json.dumps(info, indent=2),
                                       encoding='utf8')
    print(folder, info, np.unique(sizes, axis=0).tolist())
    np.testing.assert_allclose(r.R.sum(axis=0), [0, (r.mass+c.mass)*c.g],
                               atol=1e-5)
    assert r.residual < 1e-5
    plot_shape(study, r, folder/'shape.png')
    plot_displacement(study, r, folder/'u.png')
    plot_stress(study, r, folder/'stress.png')
    plot_reserve(study, r, folder/'reserve.png')
    plot_size(study, sizes, folder/'size.png')
