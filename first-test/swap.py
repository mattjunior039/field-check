import sys,numpy as np,torch,timm,warnings; warnings.filterwarnings('ignore')
from PIL import Image,ImageFilter
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
f=np.load(sys.argv[1]); d=np.load(sys.argv[2]); X,M=d['X'],d['M']; y=f['y']; tr=f['split']=='train'; P=48
def patch(i):   # one 48px square, random place, no leaf within 8px
    if not f['hasmask'][i]: return None
    m=np.asarray(Image.fromarray(M[i].astype('uint8')*255).filter(ImageFilter.MaxFilter(17)))>0
    c=np.pad(m.cumsum(0).cumsum(1),((1,0),(1,0))); s=c[P:,P:]-c[:-P,P:]-c[P:,:-P]+c[:-P,:-P]; q=np.argwhere(s==0)
    if not len(q): return None
    a,b=q[np.random.default_rng(i).integers(len(q))]; return X[i][a:a+P,b:b+P]
with ThreadPoolExecutor(6) as ex: Q=list(ex.map(patch,range(len(X))))
k=np.array([q is not None for q in Q]); cs=[c for c in sorted(set(y)) if (k&tr&(y==c)).sum()>=20 and (k&~tr&(y==c)).sum()>=8]; k&=np.isin(y,cs)
net=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,num_classes=0,img_size=518,dynamic_img_size=True); w=torch.load(sys.argv[3],map_location='cpu',weights_only=True); w.pop('mask_token'); net.load_state_dict(w); net=net.eval().to('mps')
mu=torch.tensor([.485,.456,.406],device='mps')[None,:,None,None]; sd=torch.tensor([.229,.224,.225],device='mps')[None,:,None,None]
@torch.no_grad()
def emb(A):
    o=[]
    for i in range(0,len(A),128):
        x=torch.from_numpy(np.stack(A[i:i+128])).to('mps').permute(0,3,1,2).float()/255
        o.append(net((torch.nn.functional.interpolate(x,224,mode='bilinear',antialias=True)-mu)/sd).cpu().numpy())
    return np.concatenate(o)
rng=np.random.default_rng(0); lr=lambda:mp(SS(),LR(C=.05,max_iter=500))
def ci(ok): b=[rng.choice(ok,len(ok)).mean() for _ in range(1000)]; return f'{ok.mean():.1%} [{np.quantile(b,.025):.1%},{np.quantile(b,.975):.1%}]'
a,b=np.where(k&tr)[0],np.where(k&~tr)[0]; E=emb([Q[i] for i in np.r_[a,b]]); Ea,Eb=E[:len(a)],E[len(a):]; sh=rng.permutation(y[a])
print('1) one leaf-free square: groups',len(cs),'guess',f'{1/len(cs):.1%}','train',len(a),'test',len(b)); print('   score',ci(lr().fit(Ea,y[a]).predict(Eb)==y[b]),' shuffled',ci(lr().fit(Ea,sh).predict(Eb)==y[b]))
print('   dropped groups',sorted(set(y)-set(cs)),flush=True)
def tile(q): t=np.hstack([q,q[:,::-1]]); t=np.vstack([t,t[::-1]]); return np.tile(t,(3,3,1))[:256,:256]
def comp(i,j): return np.where(M[i][...,None],X[i],tile(Q[j]))
crop=np.array([s.split('___')[0] for s in y]); same=[];oth=[];sc=[];sci=[]
for n,i in enumerate(b):
    same.append(rng.choice([j for j in b if y[j]==y[i] and j!=i])); oth.append(rng.choice([j for j in b if y[j]!=y[i]]))
    z=[j for j in b if crop[j]==crop[i] and y[j]!=y[i]]; 
    if z: sc.append(rng.choice(z)); sci.append(n)
m=lr().fit(f['whole'][k&tr],y[k&tr]); sci=np.array(sci)
print('2) normal lab-trained model, test leaves on new backgrounds'); print('   untouched photos            ',ci(m.predict(f['whole'][b])==y[b]))
ps=m.predict(emb([comp(i,j) for i,j in zip(b,same)])); po=m.predict(emb([comp(i,j) for i,j in zip(b,oth)])); pc=m.predict(emb([comp(b[n],j) for n,j in zip(sci,sc)]))
print('   background from SAME group  ',ci(ps==y[b])); print('   background from OTHER group ',ci(po==y[b]),' answers with the background\'s group',ci(po==y[oth]))
print('   same crop only: same-group bg',ci(ps[sci]==y[b][sci]),' other-disease bg',ci(pc==y[b][sci]),' follows bg',ci(pc==y[sc]))
s=rng.choice(len(b),6,False); Image.fromarray(np.vstack([np.hstack([X[b[n]] for n in s]),np.hstack([comp(b[n],same[n]) for n in s]),np.hstack([comp(b[n],oth[n]) for n in s])])).resize((1152,576)).save('swap.png')
