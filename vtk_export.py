"""Запись сетки в текстовом формате VTK Legacy."""
import numpy as np


def write_vtk(path, mesh, result, sizes):
    n, m = len(mesh.xy), len(mesh.bars)
    with path.open('w', encoding='ascii') as f:
        def line(s):
            print(s, file=f)

        line('# vtk DataFile Version 3.0')
        line('Plane truss, SI')
        line('ASCII')
        line('DATASET POLYDATA')
        line(f'POINTS {n} double')
        np.savetxt(f, np.c_[mesh.xy, np.zeros(n)])
        line(f'LINES {m} {3*m}')
        np.savetxt(f, np.c_[np.full(m, 2), mesh.bars], fmt='%d')
        line(f'POINT_DATA {n}')
        line('VECTORS displacement_m double')
        np.savetxt(f, np.c_[result.u, np.zeros(n)])
        line(f'CELL_DATA {m}')
        for name, data in [('stress_MPa', result.stress/1e6),
                           ('force_N', result.N),
                           # ParaView не читает inf, запас ограничен 1000.
                           ('yield_factor', np.minimum(result.n, 1000)),
                           ('D_mm', sizes[:, 0]), ('t_mm', sizes[:, 1])]:
            line(f'SCALARS {name} double 1')
            line('LOOKUP_TABLE default')
            np.savetxt(f, data)
