import numpy as np
from fem import Truss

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
        # В ненагруженных стержнях запас не ограничен.
        r.n = np.full(len(ids),np.inf)
        loaded = abs(r.N) > 1e-6
        r.n[loaded] = c.yield_pa/abs(r.stress[loaded])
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
