import re,sys,numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeClassifier,LogisticRegression as LR
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
exec([l for l in open(sys.argv[2]).read().splitlines() if l.startswith('M={')][0]); d=np.load(sys.argv[1]); y=d['y'];tr=d['split']=='train';p=np.array([M[s] for s in d['pdy']]);W,G=d['whole'],d['pdwhole']
import collections; ct=collections.Counter(p); cs=[c for c in set(p) if ct[c]>=20]; rng=np.random.default_rng(0)
k=np.isin(y,cs); q=np.isin(p,cs)
for per in(120,60,20):
    ix=np.concatenate([rng.permutation(np.where(tr&(y==c))[0])[:per] for c in cs])
    for n,m in [('LR .05',LR(C=.05,max_iter=500))]+[(f'ridge {a}',RidgeClassifier(alpha=a)) for a in(10,100,1000,3000)]:
        m=mp(SS(),m).fit(W[ix],y[ix]); print(per,n,f'lab {np.mean(m.predict(W[~tr&k])==y[~tr&k]):.1%} field {np.mean(m.predict(G[q])==p[q]):.1%}')
