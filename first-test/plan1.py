# full-leaf detector + swap test using the model's own outlines
import sys,numpy as np,torch,timm,warnings,time; warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeClassifier
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
from scipy.ndimage import binary_dilation as dil
from concurrent.futures import ThreadPoolExecutor
t0=time.time(); f=np.load(sys.argv[1]); d=np.load(sys.argv[2]); X,M=d['X'],d['M']; y=f['y']; tr=f['split']=='train'; hm=f['hasmask']; ls=f['leafshare']; z=np.load('q.npz'); Q,ok=z['q'],z['ok']
net=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,num_classes=0,img_size=518,dynamic_img_size=True); w=torch.load(sys.argv[3],map_location='cpu',weights_only=True); w.pop('mask_token'); net.load_state_dict(w); net=net.eval().to('mps')
mu=torch.tensor([.485,.456,.406],device='mps')[None,:,None,None]; sd=torch.tensor([.229,.224,.225],device='mps')[None,:,None,None]
@torch.no_grad()
def ff(A):
    c,p=[],[]
    for i in range(0,len(A),128):
        x=torch.from_numpy(np.stack(A[i:i+128])).to('mps').permute(0,3,1,2).float()/255
        o=net.forward_features((torch.nn.functional.interpolate(x,224,mode='bilinear',antialias=True)-mu)/sd).cpu().numpy(); c.append(o[:,0]); p.append(o[:,1:])
    return np.concatenate(c),np.concatenate(p)
rng=np.random.default_rng(0); bd=np.zeros((16,16),bool); bd[0]=bd[-1]=bd[:,0]=bd[:,-1]=True
def find(v,seed=0):
    v=v/np.linalg.norm(v,axis=1,keepdims=True); c=KMeans(2,n_init=2,random_state=0).fit_predict(v).reshape(16,16); bg=c==(c[bd].mean()>.5)
    a,b=v[bg.ravel()].mean(0),v[~bg.ravel()].mean(0); sep=1-a@b/np.linalg.norm(a)/np.linalg.norm(b); safe=~dil(~bg,np.ones((3,3),bool))
    h=[(i,j) for i in range(14) for j in range(14) if safe[i:i+3,j:j+3].all()]
    return ~bg,sep,(h[np.random.default_rng(seed).integers(len(h))] if h else None),bg[bd].mean()
F=lambda P:list(ThreadPoolExecutor(6).map(lambda n:find(P[n],n),range(len(P))))
lo=rng.choice(np.where(hm&(ls>.05)&(ls<.75))[0],250,False); hi=np.where(hm&(ls>.93))[0]; hi=rng.choice(hi,min(250,len(hi)),False)
A=F(ff([X[i] for i in lo])[1]); B=F(ff([X[i] for i in hi])[1]); sa=np.array([r[1] for r in A]); sb=np.array([r[1] for r in B]); ha=np.array([r[2] is not None for r in A]); hb=np.array([r[2] is not None for r in B])
print('full-leaf photos',len(hi),'separation quantiles clear',np.quantile(sa,[.05,.25,.5]).round(2),'full-leaf',np.quantile(sb,[.5,.75,.95]).round(2))
for t in(.3,.4,.5,.6,.7): print(f'  cut {t}: keep clear {np.mean((sa>t)&ha):.0%}, wrongly keep full-leaf {np.mean((sb>t)&hb):.0%}')
print(round(time.time()-t0),'s',flush=True); CUT=float(sys.argv[4])
def tile(q): t=np.hstack([q,q[:,::-1]]); t=np.vstack([t,t[::-1]]); return np.tile(t,(4,4,1))[:256,:256]
cs=[c for c in sorted(set(y)) if (ok&tr&(y==c)).sum()>=40 and (ok&~tr&(y==c)).sum()>=15]
a=np.concatenate([rng.permutation(np.where(ok&tr&(y==c))[0])[:40] for c in cs]); b=np.concatenate([rng.permutation(np.where(ok&~tr&(y==c))[0])[:15] for c in cs])
own={c:Q[rng.choice(np.where(ok&(y==c))[0])] for c in cs}; al=np.where(ok)[0]
pst=lambda i,q:np.where(M[i][...,None],X[i],tile(q)); mk=lambda:mp(SS(),RidgeClassifier(alpha=1000))
sets={'normal photos':lambda i:X[i],'planted cheat':lambda i:pst(i,own[y[i]]),'planted clean':lambda i:pst(i,Q[rng.choice(al)])}
for nm,g in sets.items():
    I=[g(i) for i in np.r_[a,b]]; c,P=ff(I); R=F(P); n=len(a); yy=y[np.r_[a,b]]
    good=np.array([r[2] is not None and r[1]>CUT for r in R]); sq=[I[k][int(r[2][0]*16):int(r[2][0]*16)+48,int(r[2][1]*16):int(r[2][1]*16)+48] if o else None for k,(r,o) in enumerate(zip(R,good))]
    G=np.where(good)[0]; ga,gb=G[G<n],G[G>=n]; e=ff([sq[k] for k in G])[0]; s2=mk().fit(e[G<n],yy[ga]).predict(e[G>=n])==yy[gb]
    m=mk().fit(c[:n],yy[:n]); sm=[rng.choice([k for k in G if yy[k]==yy[j]]) for j in gb]; ot=[rng.choice([k for k in G if yy[k]!=yy[j]]) for j in gb]
    cp=lambda j,k:np.where(np.kron(R[j][0],np.ones((16,16),bool))[...,None],I[j],tile(sq[k])); ps=m.predict(ff([cp(j,k) for j,k in zip(gb,sm)])[0])==yy[gb]; po=m.predict(ff([cp(j,k) for j,k in zip(gb,ot)])[0])==yy[gb]
    df=ps.astype(float)-po; bs=[rng.choice(df,len(df)).mean() for _ in range(1000)]
    print(f'{nm}: used {good.mean():.0%}; whole {np.mean(m.predict(c[n:])==yy[n:]):.1%}; bg squares {s2.mean():.1%} (guess {1/len(cs):.1%}); swap same {ps.mean():.1%} other {po.mean():.1%} drop {df.mean():.1%} [{np.quantile(bs,.025):.1%},{np.quantile(bs,.975):.1%}] n={len(gb)}',round(time.time()-t0),'s',flush=True)
