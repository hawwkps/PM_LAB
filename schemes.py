"""Расчётные схемы для отчёта. Размеры и усилия берутся из модели."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Circle

BAR, FORCE, DIM = '#1f4e79', '#c00000', '#404040'
WIDTH = 6.46                       # ширина текстового поля, дюймы
plt.rcParams.update({'font.size': 8, 'axes.linewidth': .8,
                     'mathtext.default': 'it'})


def ru(value, digits=2):
    """Число с десятичной запятой и знаком минус."""
    return f'{value:.{digits}f}'.replace('.', ',').replace('-', '−')


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def arrow(ax, start, end, color=FORCE, style='-|>', lw=1.5):
    ax.annotate('', xy=end, xytext=start, zorder=6, arrowprops=dict(
        arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
        mutation_scale=9))


def dimension(ax, a, b, text, shift=(0, 0), size=8):
    """Размер между точками a и b с выносными линиями."""
    a, b, shift = (np.array(v, float) for v in (a, b, shift))
    p, q = a+shift, b+shift
    if shift.any():
        for s, e in ((a, p), (b, q)):
            ax.plot(*np.c_[s, e+.06*shift], color=DIM, lw=.5, zorder=1)
    arrow(ax, p, q, DIM, '<|-|>', .7)
    angle = np.degrees(np.arctan2(*(q-p)[::-1]))
    angle = (angle+90) % 180-90 if abs(angle) != 90 else 90
    ax.text(*(p+q)/2, text, color=DIM, rotation=angle, ha='center',
            va='center', rotation_mode='anchor', fontsize=size, zorder=8,
            bbox=dict(fc='white', ec='none', pad=1))


def support(ax, point, size, angle=0, roller=False):
    """Шарнирная опора. При angle=0 основание расположено снизу."""
    t = np.radians(angle)
    turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    def draw(points, **style):
        xy = np.array(point)+size*np.array(points, float)@turn.T
        ax.plot(*xy.T, color='black', solid_capstyle='butt', **style)

    draw([(0, 0), (-.6, -1), (.6, -1), (0, 0)], lw=1, zorder=4)
    base = -1.35 if roller else -1
    if roller:
        for x in (-.3, .3):
            center = np.array(point)+size*turn@np.array([x, -1.175])
            ax.add_patch(Circle(center, .17*size, fc='white', ec='black',
                                lw=.8, zorder=4))
    draw([(-1, base), (1, base)], lw=1.2, zorder=4)
    for x in np.linspace(-.75, 1, 6):
        draw([(x, base), (x-.25, base-.35)], lw=.6, zorder=3)


def hinge(ax, point, name='', offset=(0, 0)):
    ax.plot(*point, 'o', ms=5, mfc='white', mec='black', mew=1, zorder=7)
    if name:
        ax.text(point[0]+offset[0], point[1]+offset[1], name, ha='center',
                va='center', fontsize=9, style='italic', zorder=8,
                bbox=dict(fc='white', ec='none', pad=.6))


def bar(ax, a, b, number='', lw=2.4, at=.5):
    ax.plot(*np.c_[a, b], color=BAR, lw=lw, zorder=2)
    if number:
        p = np.array(a)+at*(np.array(b)-np.array(a))
        ax.text(*p, number, ha='center', va='center', fontsize=7, zorder=5,
                bbox=dict(boxstyle='circle,pad=.2', fc='white', ec=BAR, lw=.8))


def panel(ax, caption, xlim, ylim):
    ax.set(aspect='equal', xlim=xlim, ylim=ylim)
    ax.axis('off')
    ax.text(.5, -.02, caption, transform=ax.transAxes, ha='center', va='top')


def truss_scheme(study, path):
    """Расчётная схема с размерами, силой и опорами."""
    m, c = study.mesh, study.c
    xy, B, H = m.xy, c.B, c.H
    top = H+c.depth
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    ax.plot([-c.width-8, B+c.width+8], [0, 0], color='0.6', lw=.6, zorder=0)
    main = np.r_[0:16]
    legs = np.setdiff1d(np.arange(len(m.bars)), np.r_[main, 17:33])
    for ids, color, lw, label in (
            (main, BAR, 2.2, 'пояса'),
            (np.r_[17:24], '#7f7f7f', 1.2, 'стойки решётки'),
            (np.r_[25:33], '#c55a11', 1.2, 'раскосы'),
            (np.r_[16, 24, legs], '#2e8b57', 1.8, 'опорные части')):
        ax.add_collection(LineCollection(xy[m.bars[ids]], colors=color,
                                         linewidths=lw, label=label, zorder=2))
    ax.plot(*xy.T, 'o', ms=3.2, mfc='white', mec='black', mew=.7, zorder=5)
    for i in study.supports:
        support(ax, xy[i], 2.6)
    x, y = xy[4]
    arrow(ax, (x, y), (x, y-8), lw=2)
    ax.text(x+1.5, y-6.5, f'P = {ru(c.mass*c.g/1000)} кН', color=FORCE,
            fontsize=9)
    dimension(ax, (0, 0), (B, 0), f'B = {B:g} м', (0, -8))
    dimension(ax, (22, 0), (22, H), f'H = {H:g} м')
    left, right = -c.width, B+c.width
    dimension(ax, (left, H), (0, H), f'{c.width:g}', (0, -30), 7)
    dimension(ax, xy[0], xy[1], ru(B/8, 1), (0, -4), 7)
    dimension(ax, (0, H), (0, top), f'h = {c.depth:g} м', (-c.width-7, 0))
    dimension(ax, (B, H), (B, top+c.rise), f'{c.depth+c.rise:g} м',
              (c.width+7, 0))
    ax.plot([B/2, B+c.width+8], [top+c.rise]*2, color=DIM, lw=.5, zorder=1)
    dimension(ax, (B, 0), (B, H/2), ru(H/2, 1), (c.width+7, 0), 7)
    dimension(ax, (B, H/2), (B, H), ru(H/2, 1), (c.width+7, 0), 7)
    arrow(ax, (left-14, 0), (left-14, 9), 'black', lw=.9)
    arrow(ax, (left-14, 0), (left-5, 0), 'black', lw=.9)
    ax.text(left-16.5, 8, 'y', style='italic')
    ax.text(left-6, 1.2, 'x', style='italic')
    ax.set(aspect='equal', xlim=(left-18, right+12), ylim=(-11, top+c.rise+3))
    ax.axis('off')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 0), ncol=4,
              frameon=False)
    save(fig, path)


def numbering(study, path, right=False):
    """Номера узлов в кружках и номера стержней для половины фермы."""
    m, c = study.mesh, study.c
    xy, middle = m.xy, c.B/2
    fig, ax = plt.subplots(figsize=(WIDTH, 4.3))
    side = 1 if right else -1
    shown = [k for k, (i, j) in enumerate(m.bars)
             if min(side*(xy[[i, j], 0]-middle)) > -1e-6]
    ax.add_collection(LineCollection(xy[m.bars[shown]], colors=BAR,
                                     linewidths=1.5))
    for k in shown:
        ax.text(*xy[m.bars[k]].mean(0), str(k+1), color=FORCE, ha='center',
                va='center', fontsize=8.5, bbox=dict(fc='white', ec='none',
                                                    pad=1))
    for i in np.unique(m.bars[shown]):
        ax.text(*xy[i], str(i+1), ha='center', va='center', fontsize=8,
                zorder=6, bbox=dict(boxstyle='circle,pad=.25', fc='white',
                                    ec='black', lw=.9))
        if i in study.supports:
            support(ax, xy[i]-[0, 1.2], 1.8)
    ax.axvline(middle, color='0.4', lw=.7, ls=(0, (12, 3, 2, 3)))
    edge = middle+side*(middle+c.width)
    ax.set(aspect='equal', xlim=sorted((middle-side*3, edge+side*3)),
           ylim=(-4.5, c.H+c.depth+c.rise+3))
    ax.axis('off')
    save(fig, path)


def node_forces(ax, forces, size=1.):
    """Силы в вырезанном узле, список (направление, подпись, цвет)."""
    for direction, label, color in forces:
        v = np.array(direction, float)/np.linalg.norm(direction)*size
        arrow(ax, (0, 0), v, color)
        ax.text(*(1.23*v), label, color=color, ha='center', va='center')
    hinge(ax, (0, 0))


def tests(out):
    """Схемы пяти задач проверки и равновесие узлов."""
    def pair(ratio=(1.5, 1), height=2.6):
        return plt.subplots(1, 2, figsize=(WIDTH, height),
                            gridspec_kw=dict(width_ratios=ratio))

    fig, (a, b) = pair((1.7, 1), 1.8)
    bar(a, (0, 0), (2, 0), '1')
    support(a, (0, 0), .17)
    support(a, (2, 0), .17, roller=True)
    hinge(a, (0, 0), 'A', (-.1, .16))
    hinge(a, (2, 0), 'B', (-.1, .16))
    arrow(a, (2, 0), (2.6, 0))
    a.text(2.1, .12, 'P = 100 кН', color=FORCE)
    dimension(a, (0, 0), (2, 0), 'L = 2 м', (0, -.5))
    panel(a, 'а) расчётная схема', (-.35, 2.85), (-.65, .4))
    node_forces(b, [((-1, 0), 'N', BAR), ((1, 0), 'P', FORCE)])
    b.text(0, .18, 'B', style='italic', ha='center')
    panel(b, 'б) равновесие узла B', (-1.5, 1.5), (-.6, .5))
    save(fig, out/'test1.png')

    fig, (a, b) = pair()
    for x, n in ((-3, '1'), (3, '2')):
        bar(a, (x, 0), (0, 4), n)
        support(a, (x, 0), .42)
    hinge(a, (-3, 0), 'A', (-.5, .3))
    hinge(a, (3, 0), 'B', (.5, .3))
    hinge(a, (0, 4), 'C', (-.45, .25))
    arrow(a, (0, 5.5), (0, 4.12))
    a.text(.2, 5, 'P = 100 кН', color=FORCE)
    dimension(a, (-3, 0), (0, 0), '3 м', (0, -1.1))
    dimension(a, (0, 0), (3, 0), '3 м', (0, -1.1))
    dimension(a, (3, 0), (3, 4), '4 м', (1.4, 0))
    a.plot([0, 4.5], [4, 4], color=DIM, lw=.5, zorder=1)
    a.plot([0, 0], [-1.1, 4], color='0.6', lw=.6, ls='-.', zorder=1)
    panel(a, 'а) расчётная схема', (-4.2, 5), (-1.5, 5.6))
    node_forces(b, [((-3, -4), '$N_1$', BAR), ((3, -4), '$N_2$', BAR),
                    ((0, -1), 'P', FORCE)])
    b.text(0, .2, 'C', style='italic', ha='center')
    panel(b, 'б) равновесие узла C', (-1.2, 1.2), (-1.4, .4))
    save(fig, out/'test2.png')

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7))
    a, b, n = axes
    for ax in (a, b):
        bar(ax, (0, 0), (0, -1), lw=2.4)
        bar(ax, (0, -1), (0, -3), lw=5)
        support(ax, (0, 0), .22, 180)
        for y, name in ((0, 'A'), (-1, 'B'), (-3, 'C')):
            hinge(ax, (0, y), name, (-.25, 0))
    a.text(.14, -.5, '$A$, $G_1$ = 100 Н', va='center')
    a.text(.14, -2, '$2A$, $G_2$ = 400 Н', va='center')
    dimension(a, (0, 0), (0, -1), '1 м', (-.75, 0))
    dimension(a, (0, -1), (0, -3), '2 м', (-.75, 0))
    panel(a, 'а) расчётная схема', (-1.2, 1.5), (-3.6, .45))
    for y, f in ((0, 50), (-1, 250), (-3, 200)):
        arrow(b, (.3, y), (.3, y-.5))
        b.plot([0, .3], [y, y], color=FORCE, lw=.7, zorder=1)
        b.text(.42, y-.25, f'{f} Н', color=FORCE, va='center')
    panel(b, 'б) узловые силы', (-1, 1.4), (-3.6, .45))
    n.plot([0, 0], [0, -3], color='black', lw=1)
    for y0, y1, v in ((0, -1, .45), (-1, -3, .2)):
        n.fill([0, v, v, 0], [y0, y0, y1, y1], fc='#dbe5f1', ec=BAR, lw=1.2)
        for y in np.arange(y0-.2, y1, -.2):
            n.plot([0, v], [y, y], color=BAR, lw=.4)
        n.text(v+.08, (y0+y1)/2, f'{v*1000:.0f} Н', va='center')
    n.text(.2, .15, '+', ha='center')
    panel(n, 'в) эпюра N', (-.8, 1.4), (-3.6, .45))
    save(fig, out/'test3.png')

    fig, (a, b) = pair()
    bar(a, (0, 0), (3, 0), '1')
    bar(a, (0, 4), (3, 0), '2')
    support(a, (0, 0), .4, -90)
    support(a, (0, 4), .4, -90)
    hinge(a, (0, 0), 'A', (.15, .4))
    hinge(a, (0, 4), 'B', (.15, .4))
    hinge(a, (3, 0), 'C', (.35, .3))
    arrow(a, (3, 0), (3, -1.4))
    a.text(3.2, -1, 'P = 100 кН', color=FORCE)
    dimension(a, (0, 0), (0, 4), '4 м', (-1.4, 0))
    dimension(a, (0, 0), (3, 0), '3 м', (0, -2))
    panel(a, 'а) расчётная схема', (-2, 6), (-2.4, 4.8))
    b.add_patch(Arc((0, 0), .7, .7, theta1=126.87, theta2=180, color=DIM,
                    lw=.7))
    b.text(-.45, .22, 'α', color=DIM, ha='center', va='center')
    node_forces(b, [((-1, 0), '$N_{AC}$', BAR), ((-3, 4), '$N_{BC}$', BAR),
                    ((0, -1), 'P', FORCE)])
    b.text(.15, .15, 'C', style='italic')
    panel(b, 'б) равновесие узла C', (-1.5, .6), (-1.35, 1.2))
    save(fig, out/'test4.png')

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6),
                             gridspec_kw=dict(width_ratios=(1.6, 1, 1)))
    a, b, n = axes
    for x, num, name, dx in ((-3, '1', 'A', -.6), (0, '2', 'B', -.6),
                             (3, '3', 'C', .6)):
        bar(a, (x, 0), (0, 4), num, at=.42)
        support(a, (x, 0), .42)
        hinge(a, (x, 0), name, (dx, .3))
    hinge(a, (0, 4), 'D', (-.5, .25))
    arrow(a, (0, 5.6), (0, 4.12))
    a.text(.25, 5.1, 'P = 100 кН', color=FORCE)
    dimension(a, (-3, 0), (0, 0), '3 м', (0, -1.1))
    dimension(a, (0, 0), (3, 0), '3 м', (0, -1.1))
    dimension(a, (3, 0), (3, 4), '4 м', (1.4, 0))
    a.plot([0, 4.5], [4, 4], color=DIM, lw=.5, zorder=1)
    panel(a, 'а) расчётная схема', (-4.1, 5), (-1.5, 5.7))
    node_forces(b, [((-3, -4), '$N_1$', BAR), ((3, -4), '$N_1$', BAR),
                    ((0, -.62), '', BAR)])
    b.text(.1, -.66, '$N_2$', color=BAR, va='center')
    arrow(b, (0, .75), (0, .06))
    b.text(.12, .5, 'P', color=FORCE)
    b.text(-.2, .12, 'D', style='italic', ha='center')
    panel(b, 'б) равновесие узла D', (-1.1, 1.1), (-1.3, .8))
    old, new = np.array([0, 4.]), np.array([0, 2.9])
    for x in (-3, 0, 3):
        n.plot([x, 0], [0, 4], color='0.6', lw=1, ls='--')
        n.plot([x, 0], [0, 2.9], color=BAR, lw=1.5)
    unit = np.array([.6, .8])
    foot = old-unit*((old-new)@unit)
    n.plot(*np.c_[new, foot], color=DIM, lw=.7)
    n.plot(*np.c_[old, foot], color=FORCE, lw=2.2)
    n.text(-1.1, 3.95, '|$ΔL_1$|', color=FORCE, ha='center')
    dimension(n, old, new, '', (1.1, 0))
    n.text(1.3, 3.45, '|$v_D$|', color=DIM, va='center')
    hinge(n, old, 'D', (0, .45))
    hinge(n, new, 'D′', (.55, -.5))
    panel(n, 'в) план перемещений', (-3.2, 3.2), (-.3, 5))
    save(fig, out/'test5.png')


def pipes(sizes, path):
    """Сечения труб в одном масштабе."""
    fig, axes = plt.subplots(1, len(sizes), figsize=(WIDTH, 2.1), gridspec_kw=dict(
        width_ratios=[d+70 for d, _ in sizes]))
    for ax, (d, t) in zip(np.atleast_1d(axes), sizes):
        r = d/2
        ax.add_patch(Circle((0, 0), r, fc=BAR, ec='black', lw=.6))
        ax.add_patch(Circle((0, 0), r-t, fc='white', ec='black', lw=.6))
        ax.plot([-r-8, r+8], [0, 0], color='0.5', lw=.5, ls='-.')
        ax.plot([0, 0], [-r-8, r+8], color='0.5', lw=.5, ls='-.')
        dimension(ax, (-r, 0), (r, 0), '', (0, -r-22))
        ax.text(0, -r-29, f'D = {d:g}', ha='center', va='top', color=DIM)
        ax.text(0, r+14, f't = {t:g}'.replace('.', ','), ha='center',
                color=DIM)
        ax.set(aspect='equal', xlim=(-r-35, r+35), ylim=(-185, 170))
        ax.axis('off')
    save(fig, path)


def draw_all(study, sizes, out):
    out.mkdir(exist_ok=True)
    truss_scheme(study, out/'truss.png')
    numbering(study, out/'left.png')
    numbering(study, out/'right.png', True)
    tests(out)
    pipes(sizes, out/'pipes.png')
