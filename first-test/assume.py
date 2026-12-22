import sys,numpy as np,torch,timm,warnings,time; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
t0=time.time(); f=np.load(sys.argv[1]); d=np.load(sys.argv[2]); X,M=d['X'],d['M']; y=f['y']; tr=f['split']=='train'; hm=f['hasmask']; ls=f['leafshare']; z=np.load('q.npz'); Q,ok=z['q'],z['ok']
net=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,num_classes=0,img_size=518,dynamic_img_size=True); w=torch.load(sys.argv[3],map_location='cpu',weights_only=True); w.pop('mask_token'); net.load_state_dict(w); net=net.eval().to('mps')
mu=torch.tensor([.485,.456,.406],device='mps')[None,:,None,None]; sd=torch.tensor([.229,.224,.225],device='mps')[None,:,None,None]
@torch.no_grad()
def ff(A):
    c,p=[],[]
    for i in range(0,len(A),128):
        x=torch.from_numpy(np.stack(A[i:i+128])).to('mps').permute(0,3,1,2).float()/255
        o=net.forward_features((torch.nn.functional.interpolate(x,224,mode='bilinear',antialias=True)-mu)/sd).cpu().numpy(); c.append(o[:,0]); p.append(o[:,1:].astype('f4'))
    return np.concatenate(c),np.concatenate(p)
rng=np.random.default_rng(0)
# A) subject finding: 2 clusters of tiles per photo; cluster with more border tiles = background
from sklearn.cluster import KMeans
I=rng.choice(np.where(hm&(ls>.05)&(ls<.75))[0],300,False); _,P=ff([X[i] for i in I])
bd=np.zeros((16,16),bool); bd[0]=bd[-1]=bd[:,0]=bd[:,-1]=True; iou=[];clean=[];found=0
from scipy.ndimage import binary_dilation as dil
for n,i in enumerate(I):
    v=P[n]/np.linalg.norm(P[n],axis=1,keepdims=True); c=KMeans(2,n_init=3,random_state=0).fit_predict(v).reshape(16,16); bg=c==(c[bd].mean()>.5)
    t=np.asarray(torch.nn.functional.interpolate(torch.from_numpy(M[i].astype('f4'))[None,None],(16,16),mode='area')[0,0]); s=~bg; g=t>.5
    iou.append((s&g).sum()/max(1,(s|g).sum())); safe=~dil(s,np.ones((3,3),bool)); h=[(a,b) for a in range(14) for b in range(14) if safe[a:a+3,b:b+3].all()]
    if h: found+=1; a,b=h[rng.integers(len(h))]; clean.append(t[a:a+3,b:b+3].mean())
clean=np.array(clean); print(f'A) outline overlap median {np.median(iou):.2f}, photos >0.7: {np.mean(np.array(iou)>.7):.0%}; background square found in {found/len(I):.0%}; squares <1% leaf: {(clean<.01).mean():.1%}; worst 5% contain {np.quantile(clean,.95):.0%} leaf',round(time.time()-t0),flush=True)
# B) planted cheat: every group gets one fixed background from a single photo / clean: random backgrounds
def tile(q): t=np.hstack([q,q[:,::-1]]); t=np.vstack([t,t[::-1]]); return np.tile(t,(3,3,1))[:256,:256]
cs=[c for c in sorted(set(y)) if (ok&tr&(y==c)).sum()>=40 and (ok&~tr&(y==c)).sum()>=15]
a=np.concatenate([rng.permutation(np.where(ok&tr&(y==c))[0])[:40] for c in cs]); b=np.concatenate([rng.permutation(np.where(ok&~tr&(y==c))[0])[:15] for c in cs])
hue=lambda n:(np.array(__import__('colorsys').hsv_to_rgb((n*.618)%1,.35+.3*(n%3)/2,.45+.4*(n%2)))*255)
own={c:Q[rng.choice(np.where(ok&(y==c))[0])] for c in cs}; tint={c:np.clip(own[c]*.4+hue(n)*.6,0,255).astype('uint8') for n,c in enumerate(cs)}
pst=lambda i,q:np.where(M[i][...,None],X[i],tile(q)); mk=lambda:mp(SS(),LR(C=.05,max_iter=400)); ot=lambda c:cs[(cs.index(c)+rng.integers(1,len(cs)))%len(cs)]
for nm,B in(('subtle cheat (one real photo background per group)',own),('strong cheat (one tinted background per group)',tint)):
    m=mk().fit(ff([pst(i,B[y[i]]) for i in a])[0],y[a]); o=[ot(y[i]) for i in b]
    r=lambda e,l:np.mean(m.predict(ff(e)[0])==l); e2=[pst(i,B[c]) for i,c in zip(b,o)]
    print(f'B) {nm}: same-group bg {r([pst(i,B[y[i]]) for i in b],y[b]):.0%}, other-group bg {r(e2,y[b]):.0%}, follows bg {r(e2,np.array(o)):.0%}',round(time.time()-t0),flush=True)
al=np.where(ok)[0]; ra,rb=rng.choice(al,len(a)),rng.choice(al,len(b)); m=mk().fit(ff([Q[i] for i in ra])[0],y[a]); print(f'C) clean set, background squares: {np.mean(m.predict(ff([Q[i] for i in rb])[0])==y[b]):.1%} vs guess {1/len(cs):.1%}, n={len(b)}',round(time.time()-t0))
