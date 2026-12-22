"""Python side of the checks.
  reference.py --fixture tests/lr.json        small scikit-learn answer key for the classifier test
  reference.py <set> <page.json> <weights>    repeat the page's own and real scores, and check its background squares
The weights are DINOv2-small's from Meta: https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=5000, tol=1e-8))


def fixture(path):
    r = np.random.default_rng(0)
    centres, scale = r.normal(0, 1, (3, 12)), 10 ** r.uniform(-2, 2, 12)  # columns differ hugely in size
    def draw(counts):
        y = np.repeat(np.arange(3), counts)
        return ((centres[y] + r.normal(0, 1.6, (len(y), 12))) * scale).round(6), y
    x, y = draw([60, 30, 12]); xt, yt = draw([100, 100, 100])
    m = classifier().fit(x, y)
    print('scikit-learn accuracy', (m.predict(xt) == yt).mean())
    json.dump(dict(xTrain=x.tolist(), yTrain=y.tolist(), xTest=xt.tolist(), sklearn=m.predict(xt).tolist()), open(path, 'w'))


def embed(paths, weights):
    import timm, torch
    from PIL import Image
    w = torch.load(weights, map_location='cpu', weights_only=True); w.pop('mask_token')
    net = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False, num_classes=0, img_size=518, dynamic_img_size=True)
    net.load_state_dict(w); dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; net = net.eval().to(dev)
    mean, std, out = np.array([.485, .456, .406]), np.array([.229, .224, .225]), []
    for i in range(0, len(paths), 64):
        x = np.stack([(np.asarray(Image.open(p).convert('RGB').resize((224, 224), Image.BICUBIC)) / 255 - mean) / std for p in paths[i:i + 64]])
        with torch.no_grad(): out.append(net(torch.from_numpy(x.transpose(0, 3, 1, 2).astype('f4')).to(dev)).cpu().numpy())
    return np.concatenate(out)


def by_group(truth, answers):
    return float(np.mean([np.mean(answers[truth == g] == g) for g in np.unique(truth)]))


def compare(folder, page, weights):
    from PIL import Image
    folder, details = Path(folder), json.load(open(page))['details']
    names, fold = [d['name'] for d in details], np.array([d['fold'] for d in details])
    x, y = embed([folder / 'train' / n for n in names], weights), np.array([n.split('/')[0] for n in names])
    own = np.empty_like(y)
    for f in np.unique(fold): own[fold == f] = classifier().fit(x[fold != f], y[fold != f]).predict(x[fold == f])
    field = sorted((folder / 'real').glob('*/*.jpg')); yr = np.array([p.parent.name for p in field])
    real = classifier().fit(x, y).predict(embed(field, weights)); leaf = []
    for d in details:
        outline = folder.parent / 'outlines' / d['name'].replace('.jpg', '.png')
        if d.get('square') and outline.exists():
            r, c = (16 * v for v in d['square'])
            leaf.append((np.asarray(Image.open(outline).convert('L'))[r:r + 48, c:c + 48] > 127).mean())
    print(json.dumps(dict(own=by_group(y, own), real=by_group(yr, real), squares=len(leaf), clean=float(np.mean(np.array(leaf) < .01)))))


if __name__ == '__main__':
    if sys.argv[1] == '--fixture': fixture(sys.argv[2])
    else: compare(*sys.argv[1:])
