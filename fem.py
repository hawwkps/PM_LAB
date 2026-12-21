from types import SimpleNamespace
import numpy as np
from solver import cholesky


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
        U[f] = cholesky(K[np.ix_(f,f)],F[f])
        R = K@U-F
        strain = np.sum((self.T[:,1]-self.T[:,0])*U[self.idx],axis=1)/self.L
        return SimpleNamespace(u=U.reshape(-1,2), stress=E*strain, N=E*A*strain,
                               K=K, F=F, R=R.reshape(-1,2), residual=max(abs(R[f])))
