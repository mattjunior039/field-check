# strict: 8 random background pixels, each >=12 px from any leaf pixel, order shuffled so position says nothing
import sys,numpy as np
from sklearn.ensemble import RandomForestClassifier as RF
from PIL import Image,ImageFilter
from concurrent.futures import ThreadPoolExecutor
f=np.load(sys.argv[1]); d=np.load(sys.argv[2]); X,M=d['X'],d['M']; y=f['y']; tr=f['split']=='train'
def one(i):
    if not f['hasmask'][i]: return None
    m=np.asarray(Image.fromarray(M[i].astype('uint8')*255).filter(ImageFilter.MaxFilter(25)))>0
    p=np.argwhere(~m)
    if len(p)<200: return None
    s=p[np.random.default_rng(i).choice(len(p),8,False)]; v=X[i][s[:,0],s[:,1]]; return v[v.sum(1).argsort()].ravel()
with ThreadPoolExecutor(6) as ex: V=list(ex.map(one,range(len(X))))
k=np.array([v is not None for v in V]); F=np.array([v if v is not None else np.zeros(24) for v in V])
cs=[c for c in set(y) if (k&tr&(y==c)).sum()>=20 and (k&~tr&(y==c)).sum()>=8]; k&=np.isin(y,cs)
a,b=tr&k,~tr&k; r=np.random.default_rng(0); s=y.copy(); s[a]=r.permutation(s[a])
g=lambda yy:RF(300,n_jobs=4,random_state=0).fit(F[a],yy[a]).predict(F[b])==y[b]
print('strict background pixels: classes',len(cs),'guess',f'{1/len(cs):.1%}','train',a.sum(),'test',b.sum(),'score',f'{g(y).mean():.1%}','shuffled',f'{g(s).mean():.1%}')
