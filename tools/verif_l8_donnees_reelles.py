"""tools/verif_l8_donnees_reelles.py (lot L8) : src/gp.py contre scikit-learn sur data/apprentissage.csv et data/test.csv.

Lancer depuis la racine :  python tools/verif_l8_donnees_reelles.py [sortie.json]
Les hyperparametres 'arb' sont choisis a la main ; 'fit' vient de scikit-learn (alpha=1e-6).
La comparaison se fait a nugget identique : alpha_sklearn = sigma_n^2 + eps, eps = 1e-6 sigma_f^2.
"""
import sys, json, warnings
from pathlib import Path
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import numpy as np, csv
import gp as G
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C
warnings.filterwarnings('ignore')
P=str(RACINE / 'data') + '/'
CENTRE=np.array([2.5,3.0,71.0,0.10]); DEMI=np.array([2.5,1.0,3.0,0.10])
def load(f):
    r=list(csv.DictReader(open(P+f)))
    p=np.array([[float(x[k]) for k in ('log10_k_theta','t_mm','E_GPa','m_p_kg')] for x in r])
    return r,(p-CENTRE)/DEMI,np.array([float(x['f1_Hz']) for x in r]),np.array([float(x['d']) for x in r])
rt,Ut,yt,dt=load('apprentissage.csv'); rs,Us,ys,ds=load('test.csv')
print('d == ||u||inf ? train', np.max(np.abs(np.abs(Ut).max(1)-dt)), 'test', np.max(np.abs(np.abs(Us).max(1)-ds)))
print('train d max',dt.max(),' y range',yt.min(),yt.max(), 'any nan',np.isnan(yt).any(),np.isnan(ys).any())
shell=np.array([x['coquille'] for x in rs]); jeu=np.array([x['jeu'] for x in rt])
H=(np.array([1.5,1.0,3.0,0.8]),1.2,0.05)
out=[]
for nom in sorted(set(jeu), key=lambda s:(int(s.split('_')[1][1:]),s)):
    m=jeu==nom; U,y=Ut[m],yt[m]; N=len(y)
    row=dict(jeu=nom,N=N)
    for tag,(ell,sf,sn) in (('arb',H),):
        g=G.GP(ell,sf,sn).fit(U,y); mu,var=g.predict(Us)
        kern=C(sf**2,'fixed')*Matern(length_scale=ell,length_scale_bounds='fixed',nu=2.5)
        sk=GPR(kern,alpha=sn**2+g.eps,optimizer=None,normalize_y=True).fit(U,y)
        m2,s2=sk.predict(Us,return_std=True)
        row[tag]=dict(d_mu=float(np.max(abs(mu-m2))),d_var=float(np.max(abs(var-s2**2))),cond=float(np.linalg.cond(g.Ksig)),
                      rmse=float(np.sqrt(np.mean((mu-ys)**2))), nneg=int((var<=0).sum()))
    k=C(1.0,(1e-2,1e2))*Matern(np.ones(4),(1e-2,1e3),nu=2.5)
    sk=GPR(k,alpha=1e-6,n_restarts_optimizer=1,random_state=0,normalize_y=True).fit(U,y)
    ell=sk.kernel_.k2.length_scale; sf=float(np.sqrt(sk.kernel_.k1.constant_value))
    g=G.GP(ell,sf,0.0).fit(U,y); mu,var=g.predict(Us)
    kern=C(sf**2,'fixed')*Matern(length_scale=ell,length_scale_bounds='fixed',nu=2.5)
    sk2=GPR(kern,alpha=g.eps,optimizer=None,normalize_y=True).fit(U,y)
    m2,s2=sk2.predict(Us,return_std=True)
    row['fit']=dict(sigma_f=sf,ell=ell.tolist(),eps=float(g.eps),
        d_mu=float(np.max(abs(mu-m2))),d_var=float(np.max(abs(var-s2**2))),cond=float(np.linalg.cond(g.Ksig)),
        rmse=float(np.sqrt(np.mean((mu-ys)**2))),nneg=int((var<=0).sum()),
        rmse_shell={s_:float(np.sqrt(np.mean((mu-ys)[shell==s_]**2))) for s_ in ('S0','S1','S2','S3')})
    out.append(row); print(nom,'arb d_mu %.1e d_var %.1e cond %.1e rmse %.2f'%(row['arb']['d_mu'],row['arb']['d_var'],row['arb']['cond'],row['arb']['rmse']),'| fit d_mu %.1e d_var %.1e cond %.1e rmse %.3f sf %.2f ell %s'%(row['fit']['d_mu'],row['fit']['d_var'],row['fit']['cond'],row['fit']['rmse'],sf,np.round(ell,1).tolist()), flush=True)
if len(sys.argv) > 1:
    json.dump(out,open(sys.argv[1],'w'),indent=1)
