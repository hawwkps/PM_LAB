import json
from vtk_export import write_vtk
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, LogNorm, ListedColormap


def export(folder,study,r):
    folder.mkdir(exist_ok=True)
    m,c = study.mesh,study.c
    def save(name,header,rows):
        np.savetxt(folder/name,rows,delimiter=';',header=header,comments='',
            fmt='%.10g')
    mag = np.linalg.norm(r.u,axis=1)*1000
    sizes = np.array(c.sizes)[r.ids]
    save('nodes.csv','id;x_m;y_m;ux_mm;uy_mm;total_mm;Rx_N;Ry_N',
         np.c_[1+np.arange(len(m.xy)),m.xy,r.u*1000,mag,r.R])
    save('bars.csv','id;i;j;L_m;D_mm;t_mm;N_kN;sigma_MPa;n_y;n_Euler',
         np.c_[1+np.arange(len(m.L)),m.bars+1,m.L,sizes,r.N/1000,r.stress/1e6,r.n,r.euler])
    write_vtk(folder/'mesh.vtk', m, r, sizes)
    np.savetxt(folder/'K.csv', r.K, delimiter=';')
    np.savetxt(folder/'F.csv', r.F, delimiter=';')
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
        ax.add_collection(LineCollection(seg,color='0.55',lw=1.5,
            ls='--' if key=='shape' else '-'))
        if key=='mesh':
            for j,(x,y) in enumerate(m.xy):
                ax.text(x,y,str(j+1),ha='center',va='center',fontsize=10,
                        bbox=dict(boxstyle='circle,pad=.18',fc='white',ec='black'))
            ax.annotate('P',xy=m.xy[4],xytext=(c.B/2+3,c.H+6),
                arrowprops=dict(arrowstyle='->'),fontsize=13)
        elif key=='shape':
            ax.add_collection(LineCollection((m.xy+c.scale*r.u)[m.bars],
                color='#125095',lw=2))
        elif key=='u':
            obj = ax.scatter(*m.xy.T,c=mag,s=95,cmap='viridis',zorder=3)
            fig.colorbar(obj,ax=ax,shrink=.82)
        else:
            if key=='stress':
                v = r.stress/1e6
                limit = max(abs(v))
                cmap,norm = 'coolwarm',Normalize(-limit,limit)
            elif key=='reserve':
                v,cmap,norm = np.minimum(r.n,100),'viridis',LogNorm(min(99,min(r.n)),
                    100)
                label += ' (значения ≥ 100 объединены)'
            else:
                types,v = np.unique(sizes,axis=0,return_inverse=True)
                v = v.ravel()
                cmap,norm = ListedColormap(['#146092',
                    '#cc5010'][:len(types)]),Normalize(-.5,len(types)-.5)
            obj = ax.add_collection(LineCollection(seg,array=v,cmap=cmap,norm=norm,
                lw=4))
            cb = fig.colorbar(obj,ax=ax,shrink=.82)
            if key=='size':
                cb.set_ticks(range(len(types)),labels=[f'{d:g}×{t:g}' for d,
                    t in types])
        ax.scatter(*(m.xy[study.supports]-[0,2.4]).T,marker='^',s=90,c='black',
            zorder=4)
        ax.autoscale()
        ax.margins(.055,.13)
        ax.set(aspect='equal',xlabel='x, м',ylabel='y, м',title=label)
        fig.savefig(folder/(key+'.png'),dpi=180)
        plt.close(fig)
