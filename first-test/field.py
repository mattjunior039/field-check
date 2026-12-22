import sys,numpy as np,warnings,collections; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
M={'Apple Scab Leaf':'Apple___Apple_scab','Apple leaf':'Apple___healthy','Apple rust leaf':'Apple___Cedar_apple_rust','Bell_pepper leaf spot':'Pepper,_bell___Bacterial_spot','Bell_pepper leaf':'Pepper,_bell___healthy','Blueberry leaf':'Blueberry___healthy','Cherry leaf':'Cherry_(including_sour)___healthy','Corn Gray leaf spot':'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','Corn leaf blight':'Corn_(maize)___Northern_Leaf_Blight','Corn rust leaf':'Corn_(maize)___Common_rust_','Peach leaf':'Peach___healthy','Potato leaf early blight':'Potato___Early_blight','Potato leaf late blight':'Potato___Late_blight','Raspberry leaf':'Raspberry___healthy','Soyabean leaf':'Soybean___healthy','Soybean leaf':'Soybean___healthy','Squash Powdery mildew leaf':'Squash___Powdery_mildew','Strawberry leaf':'Strawberry___healthy','Tomato Early blight leaf':'Tomato___Early_blight','Tomato Septoria leaf spot':'Tomato___Septoria_leaf_spot','Tomato leaf bacterial spot':'Tomato___Bacterial_spot','Tomato leaf late blight':'Tomato___Late_blight','Tomato leaf mosaic virus':'Tomato___Tomato_mosaic_virus','Tomato leaf yellow virus':'Tomato___Tomato_Yellow_Leaf_Curl_Virus','Tomato leaf':'Tomato___healthy','Tomato mold leaf':'Tomato___Leaf_Mold','Tomato two spotted spider mites leaf':'Tomato___Spider_mites Two-spotted_spider_mite','grape leaf black rot':'Grape___Black_rot','grape leaf':'Grape___healthy'}
d=np.load(sys.argv[1]); y=d['y'];tr=d['split']=='train'; p=np.array([M.get(s,'?') for s in d['pdy']]); ptr=d['pds']=='train'; pte=~ptr
print('unmatched labels',collections.Counter(d['pdy'][p=='?'])); rng=np.random.default_rng(0)
cs=[c for c in set(y) if (p[pte]==c).sum()>=1 and (p[ptr]==c).sum()>=20]; k=np.isin(y,cs); q=np.isin(p,cs)
print('shared classes',len(cs),'chance',f'{1/len(cs):.1%}','field test',(q&pte).sum(),'field train',(q&ptr).sum())
lr=lambda:mp(SS(),LR(C=.05,max_iter=500))
def rep(n,ok): b=[rng.choice(ok,len(ok)).mean() for _ in range(1000)]; print(f'{n:52}{ok.mean():.1%} [{np.quantile(b,.025):.1%},{np.quantile(b,.975):.1%}]',flush=True)
m=lr().fit(d['whole'][tr&k],y[tr&k]); rep('lab-trained -> lab photos',m.predict(d['whole'][~tr&k])==y[~tr&k])
for n in('pdwhole','pdcrop'): rep(f'lab-trained -> field ({n}, all field photos)',m.predict(d[n][q])==p[q])
F='pdcrop'; rep('lab-trained -> field test only',m.predict(d[F][q&pte])==p[q&pte])
for n in(5,10,20):
    A=[];B=[]
    for s in range(3):
        r=np.random.default_rng(s); ix=np.concatenate([r.permutation(np.where(ptr&(p==c))[0])[:n] for c in cs])
        A.append(lr().fit(np.r_[d['whole'][tr&k],d[F][ix]],np.r_[y[tr&k],p[ix]]).predict(d[F][q&pte])==p[q&pte]); B.append(lr().fit(d[F][ix],p[ix]).predict(d[F][q&pte])==p[q&pte])
    rep(f'lab + {n} field photos per group -> field test',np.mean(A,0)); rep(f'only {n} field photos per group -> field test',np.mean(B,0))
rep('field edges only, trained+tested on field',lr().fit(d['pdcov'][q&ptr],p[q&ptr]).predict(d['pdcov'][q&pte])==p[q&pte])
rep('field whole photo, trained+tested on field',lr().fit(d['pdwhole'][q&ptr],p[q&ptr]).predict(d['pdwhole'][q&pte])==p[q&pte])
