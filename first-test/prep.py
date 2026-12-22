# Throwaway spike: turn photos into numbers for each view. usage: prep.py pv_dir pd_dir weights out
import sys,json,io,zipfile,random,collections,time,glob
import numpy as np, torch, timm
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
pv,pd_,w,out=sys.argv[1:5]; t0=time.time(); random.seed(0)
SZ=256; R=16                       # visible edge strip: 16 of 256 px each side
m=json.load(open(pv+'/leaf-map.json'))
def lid(p):
    c,f=p.split('/')[2:4]; k=f.split('___')[-1].split('copy')[0]
    for e in('.jpg','.JPG','.png','.PNG','.jpeg'): k=k.replace(e,'')
    k=k.strip(); s=m.get(k.lower())
    if s:
        if len(s)==1: return c+'|'+s[0],True
        for x in s:
            if c in x: return c+'|'+x,True
    return c+'|fb_'+k,False
sp={s:[l.strip() for l in open(f'{pv}/color_{s}.txt') if l.strip()] for s in('train','test')}
trl={lid(p)[0] for p in sp['train']}
rows=[]
for s,n in(('train',120),('test',40)):
    by=collections.defaultdict(list)
    for p in sp[s]:
        l,k=lid(p)
        if s=='test' and l in trl: continue
        by[p.split('/')[2]].append((p,l,k))
    for c,v in sorted(by.items()):
        random.shuffle(v); rows+=[(s,c,*x) for x in v[:n]]
z=zipfile.ZipFile(pv+'/data.zip'); names=set(z.namelist())
pre='' if rows[0][2] in names else next(n for n in names if n.endswith(rows[0][2]))[:-len(rows[0][2])]
import threading; loc=threading.local()
def rd(n):
    if not hasattr(loc,'z'): loc.z=zipfile.ZipFile(pv+'/data.zip')
    return Image.open(io.BytesIO(loc.z.read(n))).convert('RGB')
def load(r):
    p=r[2]; im=np.asarray(rd(pre+p).resize((SZ,SZ),Image.BILINEAR))
    q=pre+p.replace('raw/color','raw/segmented').rsplit('.',1)[0]+'_final_masked.jpg'
    mk=np.asarray(rd(q).resize((SZ,SZ),Image.BILINEAR)).max(2)>25 if q in names else np.zeros((SZ,SZ),bool)
    return im,mk,q in names
with ThreadPoolExecutor(8) as ex: L=list(ex.map(load,rows))
X=np.stack([l[0] for l in L]); M=np.stack([l[1] for l in L]); hs=np.array([l[2] for l in L])
print('PV loaded',X.shape,'has mask',hs.mean().round(3),round(time.time()-t0),'s',flush=True)
import pyarrow.parquet as pq
PX,PC,PY,PS=[],[],[],[]; skip=0
rs=lambda i:np.asarray(i.resize((SZ,SZ),Image.BILINEAR))
for f in sorted(glob.glob(pd_+'/*.parquet')):
    for b in pq.ParquetFile(f).iter_batches(64):
        for r in b.to_pylist():
            o=r['objects']; cs=set(o['category'])
            if len(cs)!=1: skip+=1; continue
            try: im=Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
            except Exception as e: skip+=1; continue
            x,y_,bw,bh=max(o['bbox'],key=lambda q:q[2]*q[3])
            PX.append(rs(im)); PC.append(rs(im.crop((max(0,x),max(0,y_),min(im.width,x+bw),min(im.height,y_+bh))) if bw>9 and bh>9 else im)); PY.append(cs.pop()); PS.append('test' if 'test' in f else 'train')
PC=np.stack(PC); print('PD skipped (mixed labels or unreadable)',skip)
PX=np.stack(PX); print('PD loaded',PX.shape,round(time.time()-t0),'s',flush=True)
dev='mps'; net=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,num_classes=0,img_size=518,dynamic_img_size=True); sd0=torch.load(w,map_location='cpu',weights_only=True); sd0.pop('mask_token'); net.load_state_dict(sd0); net=net.eval().to(dev)
mu=torch.tensor([.485,.456,.406],device=dev)[None,:,None,None]; sd=torch.tensor([.229,.224,.225],device=dev)[None,:,None,None]
def cover(X):
    Y=X.copy(); Y[:,R:-R,R:-R]=127; return Y
@torch.no_grad()
def emb(X):
    o=[]
    for i in range(0,len(X),128):
        x=torch.from_numpy(X[i:i+128].copy()).to(dev).permute(0,3,1,2).float()/255
        x=torch.nn.functional.interpolate(x,224,mode='bilinear',antialias=True); o.append(net((x-mu)/sd).cpu().numpy())
    return np.concatenate(o)
px8=lambda X:X[:,[0,0,-1,-1,0,-1,128,128],[0,-1,0,-1,128,128,0,-1]].reshape(len(X),-1)
ring=np.ones((SZ,SZ),bool); ring[R:-R,R:-R]=False
np.savez(out,split=[r[0] for r in rows],y=[r[1] for r in rows],mapped=[r[4] for r in rows],leaf=[r[3] for r in rows],path=[r[2] for r in rows],hasmask=hs,
 ringleaf=M[:,ring].mean(1),leafshare=M.mean((1,2)),px8=px8(X),whole=emb(X),covered=emb(cover(X)),
 pdy=np.array(PY),pds=PS,pdpx8=px8(PX),pdwhole=emb(PX),pdcov=emb(cover(PX)),pdcrop=emb(PC))
np.savez(out.replace('.npz','_img.npz'),X=X,M=M); print('done',round(time.time()-t0),'s')
