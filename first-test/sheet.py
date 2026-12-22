import sys,numpy as np; from PIL import Image
d=np.load(sys.argv[1]); X,M=d['X'],d['M']; f=np.load(sys.argv[2]); r=np.random.default_rng(1); o=[]
lf=np.where((f['ringleaf']<.002)&f['hasmask'])[0]; o=np.r_[r.choice(len(X),8,False),r.choice(lf,8,False)]
def c(a): b=a.copy(); b[16:-16,16:-16]=127; return b
rows=[np.hstack([X[i] for i in o]),np.hstack([c(X[i]) for i in o]),np.hstack([np.where(M[i][...,None],X[i],np.uint8([255,0,255])) for i in o])]
Image.fromarray(np.vstack(rows)).resize((2048,384)).save(sys.argv[3])
print('share of edge strip that is leaf: median',np.median(f['ringleaf'][f['hasmask']]).round(3),'photos with leaf-free edges',len(lf),'/',len(X))
