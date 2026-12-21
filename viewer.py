"""Просмотр CSV из results без повторного расчёта."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
from matplotlib.collections import LineCollection


def show(folder):
    def read(name):
        return np.loadtxt(folder/name, delimiter=';', skiprows=1)

    nodes, bars = read('nodes.csv'), read('bars.csv')
    xy, u = nodes[:, 1:3], nodes[:, 3:5]/1000
    links = bars[:, 1:3].astype(int)-1
    fields = {
        'Напряжение, МПа': bars[:, 7],
        'Усилие, кН': bars[:, 6],
        'По текучести (до 100)': np.minimum(bars[:, 8], 100),
        'Диаметр, мм': bars[:, 4],
        'Перемещение, мм': nodes[:, 5],
    }
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.subplots_adjust(left=.07, right=.67, bottom=.22)
    scale = Slider(fig.add_axes([.18, .07, .5, .035]), 'Масштаб', 0, 100, valinit=20)
    buttons = RadioButtons(fig.add_axes([.77, .4, .21, .3]), list(fields))
    legend = fig.add_axes([.69, .3, .015, .5])

    def redraw(_):
        ax.clear()
        legend.clear()
        key = buttons.value_selected
        data = fields[key]
        moved = xy + scale.val*u
        ax.add_collection(LineCollection(xy[links], colors='gray',
                                         linestyles='--', linewidths=1))
        if key == 'Перемещение, мм':
            ax.add_collection(LineCollection(moved[links], colors='black'))
            obj = ax.scatter(*moved.T, c=data, s=60, zorder=3)
        else:
            signed = key.startswith(('Напряжение', 'Усилие'))
            obj = LineCollection(moved[links], array=data, linewidths=3,
                                 cmap='coolwarm' if signed else 'viridis')
            if signed:
                obj.set_clim(-abs(data).max(), abs(data).max())
            ax.add_collection(obj)
        fig.colorbar(obj, cax=legend)
        ax.autoscale()
        ax.set(aspect='equal', xlabel='x, м', ylabel='y, м', title=key)
        fig.canvas.draw_idle()

    scale.on_changed(redraw)
    buttons.on_clicked(redraw)
    redraw(None)
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, nargs='?',
                        default=Path('results/single'))
    show(parser.parse_args().folder)
