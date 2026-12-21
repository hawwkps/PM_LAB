"""Плоская шарнирная ферма. Внутренние единицы СИ, номера с единицы в результатах."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import argparse
import json
from types import SimpleNamespace
import numpy as np
from model import SIZES, Study
from verification import verify
from output import export
from analysis_tools import depth_study, stable_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--scale',type=float)
    parser.add_argument('--pipe',nargs=2,type=float,metavar=('D','t'))
    args = parser.parse_args()
    c = SimpleNamespace(B=100,H=25,depth=10,rise=5,width=10,mass=17500,
                        E=206e9,yield_pa=245e6,rho=7850,g=9.81,scale=20,sizes=SIZES)
    if args.config:
        vars(c).update(json.loads(args.config.read_text(encoding='utf8')))
    if args.scale is not None:
        c.scale = args.scale
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.pipe:
        c.sizes = [args.pipe]
    (out/'input.json').write_text(json.dumps(vars(c),indent=2),encoding='utf8')
    (out/'verification.json').write_text(json.dumps(verify()),encoding='utf8')
    if args.pipe:
        study = Study(c)
        export(out/'custom',study,study.calc(0))
        return
    study = Study(c)
    depth_study(c, out)
    trials,single,best,stable = study.search()
    np.savetxt(out/'catalog.csv',[[*c.sizes[r.ids[0]],r.mass,min(r.n),min(r.euler)] for r in trials],
               delimiter=';',header='D_mm;t_mm;mass_kg;n_y;n_Euler',comments='',fmt='%.9g')
    pair2 = stable_pair(study, stable) if stable is not None else None
    for name,r in [('single',single),('pair',best),('euler',stable),
                   ('euler_pair',pair2)]:
        if r is not None:
            export(out/name,study,r)
        else:
            print(name,'нет подходящего решения')


if __name__ == '__main__':
    main()
