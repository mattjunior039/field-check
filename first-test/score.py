import sys,numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
d=np.load(sys.argv[1]); y=d['y'];tr=d['split']=='train';te=~tr; rng=np.random.default_rng(0)
rf=lambda:RF(300,n_jobs=4,random_state=0); lr=lambda:mp(SS(),LR(C=.05,max_iter=500))
def ci(ok): b=[rng.choice(ok,len(ok)).mean() for _ in range(1000)]; return f'{ok.mean():.1%} [{np.quantile(b,.025):.1%},{np.quantile(b,.975):.1%}] n={len(ok)}'
def run(F,mk,a=tr,b=te,yy=y): return mk().fit(F[a],yy[a]).predict(F[b])==yy[b]
sh=y.copy(); sh[tr]=rng.permutation(sh[tr])
print('classes',len(set(y)),'chance',f'{1/len(set(y)):.1%}','train',tr.sum(),'test',te.sum())
for n,mk in(('px8',rf),('covered',lr),('whole',lr)):
    F=d[n]; print(f'{n:8} all  {ci(run(F,mk))}   shuffled {ci(run(F,mk,yy=sh))}',flush=True)
ld=(d['ringleaf']<.002)&d['hasmask']; print('leaf-free-edge photos',ld.sum(),'of',len(y))
cs=[c for c in set(y) if (ld&tr&(y==c)).sum()>=20 and (ld&te&(y==c)).sum()>=8]; k=ld&np.isin(y,cs)
print('leaf-free edges only: classes',len(cs),'chance',f'{1/max(1,len(cs)):.1%}')
for n,mk in(('px8',rf),('covered',lr)): print(' ',n,ci(run(d[n],mk,tr&k,te&k)),' shuffled',ci(run(d[n],mk,tr&k,te&k,yy=sh)))
mp_=d['mapped']; g=[c for c in set(y) if mp_[y==c].mean()>.95]; k=np.isin(y,g)&mp_
print('classes with full same-leaf records',len(g)); print('  covered',ci(run(d['covered'],lr,tr&k,te&k)))
crop=np.array([s.split('___')[0] for s in y]); print('within one crop, naming the disease from the edges:')
for c in sorted(set(crop)):
    k=crop==c; nc=len(set(y[k]))
    if nc>1: print(f'  {c:28} {nc} classes, guess {1/nc:.0%}: px8 {run(d["px8"],rf,tr&k,te&k).mean():.0%} covered {run(d["covered"],lr,tr&k,te&k).mean():.0%} n={(te&k).sum()}')
