"""Плоская шарнирная ферма. Внутренние единицы СИ, номера с единицы в результатах."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import argparse
import json
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, LogNorm, ListedColormap

SIZES = [(42,3),(48,3),(57,3),(60,3),(76,3),(89,3.5),(102,3.5),
         (108,4),(114,4),(127,4),(133,4),(140,4.5),(159,4.5),(168,5),
         (180,5),(194,5),(219,5),(219,6),(245,6),(273,6),(325,7),(377,8),(426,8)]


def geometry(c):
    # Девять узлов каждого пояса, по четыре дополнительных узла с боков.
    x = np.linspace(0, c.B, 9)
    points = [(a, c.H) for a in x] + [
        (a, c.H+c.depth+c.rise*(1-abs(2*a/c.B-1))) for a in x]
    bars = [(i,i+1) for i in range(8)] + [(i+9,i+10) for i in range(8)]
    bars += [(i,i+9) for i in range(9)]
    bars += [(i+9,i+1) if i%2==0 else (i,i+10) for i in range(8)]
    supports = []
    for i, sign in [(0,-1),(8,1)]:
        a = x[i]
        j = len(points)
        w = sign*c.width
        points += [(a,0),(a,c.H/2),(a+w/2,c.H/2),(a+w,c.H)]
        supports.append(j)
        bars += [(j,j+1),(j+1,i),(j,j+2),(j+2,j+3),(j+1,j+2),
                 (j+2,i),(j+3,i),(j+3,i+9)]
    return np.array(points,float), np.array(bars), supports


def local(EA, length):
    return (EA/length)[:,None,None]*np.array([[1.,-1.],[-1.,1.]])


def rotation(unit):
    T = np.zeros((len(unit),2,4))
    T[:,0,:2] = T[:,1,2:] = unit
    return T


class Truss:
    def __init__(self, xy, bars, fixed, loads):
        self.xy, self.bars = np.asarray(xy,float), np.asarray(bars)
        self.loads = np.asarray(loads,float).reshape(-1)
        self.free = np.setdiff1d(np.arange(self.xy.size), fixed)
        delta = np.diff(self.xy[self.bars],axis=1)[:,0]
        self.L = np.linalg.norm(delta,axis=1)
        self.T = rotation(delta/self.L[:,None])
        self.idx = (2*self.bars[:,:,None]+np.arange(2)).reshape(-1,4)

    def solve(self, E, A, weight):
        k = local(E*A,self.L)
        kg = self.T.transpose(0,2,1) @ k @ self.T
        K = np.zeros((self.xy.size,)*2)
        np.add.at(K,(self.idx[:,:,None],self.idx[:,None,:]),kg)
        F = self.loads.copy()
        np.add.at(F,self.idx[:,1::2],-weight[:,None]/2)
        U = np.zeros_like(F)
        f = self.free
        U[f] = np.linalg.solve(K[np.ix_(f,f)],F[f])
        R = K@U-F
        strain = np.sum((self.T[:,1]-self.T[:,0])*U[self.idx],axis=1)/self.L
        return SimpleNamespace(u=U.reshape(-1,2), stress=E*strain, N=E*A*strain,
                               R=R.reshape(-1,2), residual=max(abs(R[f])))


def verify():
    E, A, P = 2e11, .001, 1e5
    def test(x,b,fix,force,areas,weights,exact,forces):
        r = Truss(x,b,fix,force).solve(E,np.array(areas),np.array(weights))
        np.testing.assert_allclose(r.u[-1],exact,atol=1e-12)
        np.testing.assert_allclose(r.N,forces,atol=1e-7)
        return r.u[-1].tolist()
    return [
        test([[0,0],[2,0]],[[0,1]],[0,1,3],[0,0,P,0],[A],[0],[2*P/E/A,0],[P]),
        test([[-3,0],[3,0],[0,4]],[[0,2],[1,2]],[0,1,2,3],[0,0,0,0,0,-P],
             [A,A],[0,0],[0,-5*P/(2*E*A*.8**2)],[-P/1.6]*2),
        test([[0,0],[0,-1],[0,-3]],[[0,1],[1,2]],[0,1,2,4],[0]*6,
             [A,2*A],[100.,400.],[0,-(450+200)/E/A],[450,200])]


class Study:
    def __init__(self,c):
        self.c = c
        xy,b,self.supports = geometry(c)
        loads = np.zeros_like(xy)
        loads[4,1] = -c.mass*c.g
        self.mesh = Truss(xy,b,[2*i+j for i in self.supports for j in (0,1)],loads)
        D,t = np.array(c.sizes,float).T/1000
        if np.any((t<=0)|(D<=2*t)):
            raise ValueError("Требуется D > 2t > 0")
        self.A = np.pi*t*(D-t)
        self.I = np.pi*(D**4-(D-2*t)**4)/64
        self.price = np.select([D<.1,D<.16,D<.28],[98,92,89],94)

    def calc(self, ids):
        c,m = self.c,self.mesh
        ids = np.broadcast_to(ids,m.L.shape)
        mass = self.A[ids]*m.L*c.rho
        r = m.solve(c.E,self.A[ids],mass*c.g)
        r.ids,r.mass,r.cost = ids,mass.sum(),mass@self.price[ids]
        r.n = c.yield_pa/np.maximum(abs(r.stress),1e-20)
        r.euler = np.full(len(ids),np.inf)
        neg = r.N < -1e-6
        r.euler[neg] = (np.pi**2*c.E*self.I[ids[neg]]/m.L[neg]**2)/(-r.N[neg])
        return r

    def search(self):
        order = np.argsort(self.A)
        trials = [self.calc(i) for i in order]
        single = next(r for r in trials if min(r.n)>1.5)
        stable = next((r for r in trials if min(r.n)>1.5 and min(r.euler)>1.5),None)
        # Перебор порогов по усилиям базового решения с сохранением симметрии.
        force = np.round(abs(single.N),4)
        best = None
        for threshold in np.unique(force)[:-1]:
            high = force>threshold
            lengths = np.array([self.mesh.L[~high].sum(), self.mesh.L[high].sum()])
            for j,large in enumerate(order):
                for small in order[:j]:
                    mass = self.c.rho*(lengths@self.A[[small,large]])
                    if mass >= (best.mass if best else single.mass):
                        break
                    r = self.calc(np.where(high,large,small))
                    if min(r.n)>1.5:
                        best = r
        return trials,single,best,stable

def export(folder,study,r):
    folder.mkdir(exist_ok=True)
    m,c = study.mesh,study.c
    def save(name,header,rows):
        np.savetxt(folder/name,rows,delimiter=';',header=header,comments='',fmt='%.10g')
    mag = np.linalg.norm(r.u,axis=1)*1000
    sizes = np.array(c.sizes)[r.ids]
    save('nodes.csv','id;x_m;y_m;ux_mm;uy_mm;total_mm;Rx_N;Ry_N',
         np.c_[1+np.arange(len(m.xy)),m.xy,r.u*1000,mag,r.R])
    save('bars.csv','id;i;j;L_m;D_mm;t_mm;N_kN;sigma_MPa;n_y;n_Euler',
         np.c_[1+np.arange(len(m.L)),m.bars+1,m.L,sizes,r.N/1000,r.stress/1e6,r.n,r.euler])
    info = dict(mass_kg=r.mass,cost_rub=r.cost,n_y=min(r.n),n_Euler=min(r.euler),
                max_mm=max(mag),node=int(mag.argmax()+1),bar=int(r.n.argmin()+1),
                residual_N=r.residual)
    (folder/'summary.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(folder,info,np.unique(sizes,axis=0))
    np.testing.assert_allclose(r.R.sum(axis=0),[0,(r.mass+c.mass)*c.g],atol=1e-5)
    assert r.residual < 1e-5
    for key,label in [('mesh','Номера узлов'),('shape',f'Деформация ×{c.scale:g}'),
                      ('u','Перемещение, мм'),('stress','Напряжение, МПа'),
                      ('reserve','Запас по текучести'),('size','Труба, мм')]:
        fig,ax = plt.subplots(figsize=(11,4.6),layout='constrained')
        seg = m.xy[m.bars]
        ax.add_collection(LineCollection(seg,color='0.55',lw=1.5,ls='--' if key=='shape' else '-'))
        if key=='mesh':
            for j,(x,y) in enumerate(m.xy):
                ax.text(x,y,str(j+1),ha='center',va='center',fontsize=10,
                        bbox=dict(boxstyle='circle,pad=.18',fc='white',ec='black'))
            ax.annotate('P',xy=m.xy[4],xytext=(c.B/2+3,c.H+6),arrowprops=dict(arrowstyle='->'),fontsize=13)
        elif key=='shape':
            ax.add_collection(LineCollection((m.xy+c.scale*r.u)[m.bars],color='#125095',lw=2))
        elif key=='u':
            obj = ax.scatter(*m.xy.T,c=mag,s=95,cmap='viridis',zorder=3)
            fig.colorbar(obj,ax=ax,shrink=.82)
        else:
            if key=='stress':
                v = r.stress/1e6
                limit = max(abs(v))
                cmap,norm = 'coolwarm',Normalize(-limit,limit)
            elif key=='reserve':
                v,cmap,norm = np.minimum(r.n,100),'viridis',LogNorm(min(99,min(r.n)),100)
                label += ' (значения ≥ 100 объединены)'
            else:
                types,v = np.unique(sizes,axis=0,return_inverse=True)
                v = v.ravel()
                cmap,norm = ListedColormap(['#146092','#cc5010'][:len(types)]),Normalize(-.5,len(types)-.5)
            obj = ax.add_collection(LineCollection(seg,array=v,cmap=cmap,norm=norm,lw=4))
            cb = fig.colorbar(obj,ax=ax,shrink=.82)
            if key=='size':
                cb.set_ticks(range(len(types)),labels=[f'{d:g}×{t:g}' for d,t in types])
        ax.scatter(*(m.xy[study.supports]-[0,2.4]).T,marker='^',s=90,c='black',zorder=4)
        ax.autoscale()
        ax.margins(.055,.13)
        ax.set(aspect='equal',xlabel='x, м',ylabel='y, м',title=label)
        fig.savefig(folder/(key+'.png'),dpi=180)
        plt.close(fig)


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
    trials,single,best,stable = study.search()
    np.savetxt(out/'catalog.csv',[[*c.sizes[r.ids[0]],r.mass,min(r.n),min(r.euler)] for r in trials],
               delimiter=';',header='D_mm;t_mm;mass_kg;n_y;n_Euler',comments='',fmt='%.9g')
    for name,r in [('single',single),('pair',best),('euler',stable)]:
        if r is not None:
            export(out/name,study,r)
        else:
            print(name,'нет подходящего решения')


if __name__ == '__main__':
    main()

