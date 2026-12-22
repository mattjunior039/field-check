import sys,json,numpy as np,torch,timm
from PIL import Image
w=torch.load(sys.argv[1],map_location='cpu',weights_only=True); w.pop('mask_token')
net=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,num_classes=0,img_size=518,dynamic_img_size=True); net.load_state_dict(w); net=net.eval().to('mps')
mu=np.array([.485,.456,.406]);sd=np.array([.229,.224,.225])
def ref(names):
    x=np.stack([(np.asarray(Image.open(f'{sys.argv[2]}/{n}').convert('RGB').resize((224,224),Image.BICUBIC))/255-mu)/sd for n in names]).transpose(0,3,1,2).astype('f4')
    with torch.no_grad(): return np.concatenate([net(torch.from_numpy(x[i:i+64]).to('mps')).cpu().numpy() for i in range(0,len(x),64)])
for f in sys.argv[3:]:
    r=json.load(open(f)); W=np.array(r['whole']); n=r['names'][:len(W)]; R=ref(n); c=(W*R).sum(1)/np.linalg.norm(W,axis=1)/np.linalg.norm(R,axis=1); fd=np.array([x.startswith('field') for x in n])
    for l,k in(('lab',~fd),('field',fd)):
        if k.any(): print(f, r['device'],l,k.sum(),'median',c[k].mean().round(4) if 0 else np.median(c[k]).round(4),'lowest 5%',np.quantile(c[k],.05).round(4))
