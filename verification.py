import numpy as np
from fem import Truss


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
             [A,2*A],[100.,400.],[0,-(450+200)/E/A],[450,200]),
        # Кронштейн с горизонтальным и наклонным стержнями.
        test([[0,0],[0,4],[3,0]],[[0,2],[1,2]],[0,1,2,3],
             [0,0,0,0,0,-P],[A,A],[0,0],
             [-2.25*P/E/A,-9.5*P/E/A],[-.75*P,1.25*P]),
        # Симметричная трёхстержневая система с центральной стойкой.
        test([[-3,0],[0,0],[3,0],[0,4]],[[0,3],[1,3],[2,3]],
             list(range(6)),[0]*7+[-P],[A]*3,[0]*3,
             [0,-P/(E*A*.506)],[-P*.16/.506,-P*.25/.506,-P*.16/.506])]
