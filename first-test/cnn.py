import sys,numpy as np,torch,timm,warnings; warnings.filterwarnings('ignore')
from PIL import Image,ImageFilter
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
f=np.load(sys.argv[1]); d=np.load(sys.argv[2]); X,M=d['X'],d['M']; y=f['y']; tr=f['split']=='train'; P=48
def patch(i):   # one 48px square, random place, no leaf within 8px
    if not HM[i]: return None
    m=np.asarray(Image.fromarray(M[i].astype('uint8')*255).filter(ImageFilter.MaxFilter(17)))>0
    c=np.pad(m.cumsum(0).cumsum(1),((1,0),(1,0))); s=c[P:,P:]-c[:-P,P:]-c[P:,:-P]+c[:-P,:-P]; q=np.argwhere(s==0)
    if not len(q): return None
    a,b=q[np.random.default_rng(i).integers(len(q))]; return X[i][a:a+P,b:b+P]
import os
HM=f['hasmask']
if os.path.exists('q.npz'): z_=np.load('q.npz'); Q=[q if o else None for q,o in zip(z_['q'],z_['ok'])]
else:
    from multiprocessing.pool import ThreadPool
    Q=list(ThreadPool(8).map(patch,range(len(X)))); np.savez('q.npz',ok=[q is not None for q in Q],q=np.stack([q if q is not None else np.zeros((P,P,3),'uint8') for q in Q]))
k=np.array([q is not None for q in Q]); cs=[c for c in sorted(set(y)) if (k&tr&(y==c)).sum()>=20 and (k&~tr&(y==c)).sum()>=8]; k&=np.isin(y,cs)
import io,glob,time,pyarrow.parquet as pq
rng=np.random.default_rng(0)
def ci(ok): b=[rng.choice(ok,len(ok)).mean() for _ in range(1000)]; return f'{ok.mean():.1%} [{np.quantile(b,.025):.1%},{np.quantile(b,.975):.1%}]'
a,b=np.where(k&tr)[0],np.where(k&~tr)[0]
def tile(q): t=np.hstack([q,q[:,::-1]]); t=np.vstack([t,t[::-1]]); return np.tile(t,(3,3,1))[:256,:256]
def comp(i,j): return np.where(M[i][...,None],X[i],tile(Q[j]))
crop=np.array([s.split('___')[0] for s in y]); same=[];oth=[];sc=[];sci=[]
for n,i in enumerate(b):
    same.append(rng.choice([j for j in b if y[j]==y[i] and j!=i])); oth.append(rng.choice([j for j in b if y[j]!=y[i]]))
    z=[j for j in b if crop[j]==crop[i] and y[j]!=y[i]]; 
    if z: sc.append(rng.choice(z)); sci.append(n)
MAP={'Apple Scab Leaf':'Apple___Apple_scab','Apple leaf':'Apple___healthy','Apple rust leaf':'Apple___Cedar_apple_rust','Bell_pepper leaf spot':'Pepper,_bell___Bacterial_spot','Bell_pepper leaf':'Pepper,_bell___healthy','Blueberry leaf':'Blueberry___healthy','Cherry leaf':'Cherry_(including_sour)___healthy','Corn Gray leaf spot':'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','Corn leaf blight':'Corn_(maize)___Northern_Leaf_Blight','Corn rust leaf':'Corn_(maize)___Common_rust_','Peach leaf':'Peach___healthy','Potato leaf early blight':'Potato___Early_blight','Potato leaf late blight':'Potato___Late_blight','Raspberry leaf':'Raspberry___healthy','Soyabean leaf':'Soybean___healthy','Soybean leaf':'Soybean___healthy','Squash Powdery mildew leaf':'Squash___Powdery_mildew','Strawberry leaf':'Strawberry___healthy','Tomato Early blight leaf':'Tomato___Early_blight','Tomato Septoria leaf spot':'Tomato___Septoria_leaf_spot','Tomato leaf bacterial spot':'Tomato___Bacterial_spot','Tomato leaf late blight':'Tomato___Late_blight','Tomato leaf mosaic virus':'Tomato___Tomato_mosaic_virus','Tomato leaf yellow virus':'Tomato___Tomato_Yellow_Leaf_Curl_Virus','Tomato leaf':'Tomato___healthy','Tomato mold leaf':'Tomato___Leaf_Mold','Tomato two spotted spider mites leaf':'Tomato___Spider_mites Two-spotted_spider_mite','grape leaf black rot':'Grape___Black_rot','grape leaf':'Grape___healthy'}
def loadpd():
    PX,PC,PY,PS=[],[],[],[]; skip=0
    rs=lambda i:np.asarray(i.resize((256,256),Image.BILINEAR))
    for f in sorted(glob.glob(sys.argv[4]+'/*.parquet')):
        for b in pq.ParquetFile(f).iter_batches(64):
            for r in b.to_pylist():
                o=r['objects']; ct=set(o['category'])
                if len(ct)!=1: skip+=1; continue
                try: im=Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
                except Exception as e: skip+=1; continue
                x,y_,bw,bh=max(o['bbox'],key=lambda q:q[2]*q[3])
                PX.append(rs(im)); PC.append(rs(im.crop((max(0,x),max(0,y_),min(im.width,x+bw),min(im.height,y_+bh))) if bw>9 and bh>9 else im)); PY.append(ct.pop()); PS.append('test' if 'test' in f else 'train')
    return PC,PY
t0=time.time(); torch.manual_seed(0); ix={c:n for n,c in enumerate(cs)}; D='mps'
net=timm.create_model('efficientnet_b0.ra_in1k',pretrained=True,num_classes=len(cs)).to(D)
mu=torch.tensor([.485,.456,.406],device=D)[None,:,None,None]; sd=torch.tensor([.229,.224,.225],device=D)[None,:,None,None]
def T(A): return (torch.nn.functional.interpolate(torch.from_numpy(np.stack(A)).to(D).permute(0,3,1,2).float()/255,224,mode='bilinear',antialias=True)-mu)/sd
TRAIN=sys.argv[5]=='train'
if TRAIN:
    Y=torch.tensor([ix[c] for c in y[a]],device=D); EP=3; B=64; n=len(a)//B
    op=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.02); sc_=torch.optim.lr_scheduler.OneCycleLR(op,1e-3,total_steps=EP*n)
    for e in range(EP):
        net.train(); p=rng.permutation(len(a)); tot=0
        for q in range(n):
            j=p[q*B:(q+1)*B]; x=T([X[a[t]] for t in j])
            if rng.random()<.5: x=x.flip(3)
            if rng.random()<.5: x=x.flip(2)
            l=torch.nn.functional.cross_entropy(net(x),Y[torch.from_numpy(j).to(D)],label_smoothing=.05); op.zero_grad(); l.backward(); op.step(); sc_.step(); tot+=l.item()
        print('epoch',e,round(tot/n,3),round(time.time()-t0),'s',flush=True)
    torch.save(net.state_dict(),'cnn.pt'); sys.exit()
if sys.argv[5]=='eval': net.load_state_dict(torch.load('cnn.pt',weights_only=True))
net.eval()
@torch.no_grad()
def P_(A,keep=None):
    o=np.concatenate([net(T(A[i:i+128])).cpu().numpy() for i in range(0,len(A),128)])
    if keep is not None: o[:,[c not in keep for c in cs]]=-1e9
    return np.array(cs)[o.argmax(1)]
sci=np.array(sci)
print('untouched',ci(P_([X[i] for i in b])==y[b])); ps=P_([comp(i,j) for i,j in zip(b,same)]); po=P_([comp(i,j) for i,j in zip(b,oth)]); pc=P_([comp(b[n],j) for n,j in zip(sci,sc)])
print('same-group bg',ci(ps==y[b])); print('other-group bg',ci(po==y[b]),'follows bg',ci(po==y[oth]))
print('same crop: same bg',ci(ps[sci]==y[b][sci]),'other-disease bg',ci(pc==y[b][sci]),'follows bg',ci(pc==y[sc]))
gray=[np.where(M[i][...,None],np.uint8([127,127,127]),X[i]) for i in b]; print('leaf painted grey (outline stays), ',ci(P_(gray)==y[b]))
PC,PY=loadpd(); py=np.array([MAP[c] for c in PY]); keep=set(py)&set(cs); q=np.isin(py,list(keep)); PC=[c for c,t in zip(PC,q) if t]
lb=np.isin(y[b],list(keep)); print('field groups',len(keep),'guess',f'{1/len(keep):.1%}','n',q.sum()); print('lab photos, same groups',ci(P_([X[i] for i in b[lb]],keep)==y[b][lb])); print('field photos (leaf crop)',ci(P_(PC,keep)==py[q])); print('total',round(time.time()-t0),'s')
