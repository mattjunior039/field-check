"""Build the photo sets the checks run on: sets/{crops,cheat,clean,shuffled}/{train,real}/<group>/*.jpg
usage: make_sets.py <PlantVillage folder> <PlantDoc folder> <out> [seed]
PlantVillage folder holds data.zip, leaf-map.json, color_train.txt, color_test.txt; PlantDoc holds *.parquet.
"""
import io, json, shutil, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFilter

PER_TRAIN, PER_REAL, SQUARE = 40, 30, 48
# PlantDoc's label -> PlantVillage's label for the same crop and condition
SHARED = {
    'Apple Scab Leaf': 'Apple___Apple_scab', 'Apple leaf': 'Apple___healthy', 'Apple rust leaf': 'Apple___Cedar_apple_rust',
    'Bell_pepper leaf spot': 'Pepper,_bell___Bacterial_spot', 'Bell_pepper leaf': 'Pepper,_bell___healthy',
    'Blueberry leaf': 'Blueberry___healthy', 'Cherry leaf': 'Cherry_(including_sour)___healthy',
    'Corn Gray leaf spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn leaf blight': 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn rust leaf': 'Corn_(maize)___Common_rust_', 'Peach leaf': 'Peach___healthy',
    'Potato leaf early blight': 'Potato___Early_blight', 'Potato leaf late blight': 'Potato___Late_blight',
    'Raspberry leaf': 'Raspberry___healthy', 'Soyabean leaf': 'Soybean___healthy',
    'Squash Powdery mildew leaf': 'Squash___Powdery_mildew', 'Strawberry leaf': 'Strawberry___healthy',
    'Tomato Early blight leaf': 'Tomato___Early_blight', 'Tomato Septoria leaf spot': 'Tomato___Septoria_leaf_spot',
    'Tomato leaf bacterial spot': 'Tomato___Bacterial_spot', 'Tomato leaf late blight': 'Tomato___Late_blight',
    'Tomato leaf mosaic virus': 'Tomato___Tomato_mosaic_virus', 'Tomato leaf yellow virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato leaf': 'Tomato___healthy', 'Tomato mold leaf': 'Tomato___Leaf_Mold',
    'grape leaf black rot': 'Grape___Black_rot', 'grape leaf': 'Grape___healthy',
}

def nice(label):  # "Corn_(maize)___Common_rust_" -> "Corn - common rust"
    crop, what = label.split('___')
    crop = crop.split('_(')[0].replace('Pepper,_bell', 'Bell pepper')
    what = {'Cercospora_leaf_spot Gray_leaf_spot': 'gray leaf spot', 'Tomato_Yellow_Leaf_Curl_Virus': 'yellow leaf curl virus',
            'Tomato_mosaic_virus': 'mosaic virus'}.get(what, what.replace('_', ' ').strip().lower())
    return f'{crop} - {what}'

def leaf_id(path, records):
    key = path.split('/')[-1].split('___')[-1].split('copy')[0].rsplit('.', 1)[0].strip()
    hits = [h for h in records.get(key.lower(), []) if path.split('/')[2] in h]
    return hits[0] if hits else key

def save(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, quality=95)

def tile(square):
    t = np.hstack([square, square[:, ::-1]]); t = np.vstack([t, t[::-1]])
    return np.tile(t, (3, 3, 1))[:256, :256]

def free_square(photo, leaf, rand):
    near = np.asarray(Image.fromarray(leaf.astype('uint8') * 255).filter(ImageFilter.MaxFilter(17))) > 0
    c = np.pad(near.cumsum(0).cumsum(1), ((1, 0), (1, 0))); s = SQUARE
    spots = np.argwhere(c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s] == 0)
    if not len(spots): return None
    a, b = spots[rand.integers(len(spots))]
    return photo[a:a + s, b:b + s]

def main(pv, pd_, out, seed=0):
    pv, pd_, out = Path(pv), Path(pd_), Path(out); rand = np.random.default_rng(int(seed))
    for name in ('crops', 'cheat', 'clean', 'shuffled', 'outlines'): shutil.rmtree(out / name, ignore_errors=True)
    z = zipfile.ZipFile(pv / 'data.zip'); names = set(z.namelist())
    paths = [p.strip() for s in ('train', 'test') for p in open(pv / f'color_{s}.txt') if p.strip()]
    prefix = next(n for n in names if n.endswith(paths[0]))[:-len(paths[0])]
    records = json.load(open(pv / 'leaf-map.json')); by = defaultdict(dict)
    for p in paths:
        if p.split('/')[2] in SHARED.values(): by[p.split('/')[2]].setdefault(leaf_id(p, records), p)

    kept, plants = [], []  # plants: photos we can move to another background
    for label in sorted(by):
        for n, p in enumerate(rand.permutation(sorted(by[label].values()))[:PER_TRAIN]):
            raw, file = z.read(prefix + p), f'{nice(label)}/{n:02}.jpg'
            (out / 'crops/train' / file).parent.mkdir(parents=True, exist_ok=True)
            (out / 'crops/train' / file).write_bytes(raw); kept.append((nice(label), file))
            cut = prefix + p.replace('raw/color', 'raw/segmented').rsplit('.', 1)[0] + '_final_masked.jpg'
            if cut not in names: continue
            photo = np.asarray(Image.open(io.BytesIO(raw)).convert('RGB').resize((256, 256)))
            leaf = np.asarray(Image.open(io.BytesIO(z.read(cut))).convert('RGB').resize((256, 256))).max(2) > 25
            save(np.repeat(leaf[..., None] * np.uint8(255), 3, 2), out / 'outlines' / file.replace('.jpg', '.png'))
            square = free_square(photo, leaf, rand)
            if square is not None: plants.append((nice(label), file, photo, leaf, square))

    count = defaultdict(int)
    for g, *_ in plants: count[g] += 1
    plants = [p for p in plants if count[p[0]] >= 20]
    own = {g: next(p[4] for p in plants if p[0] == g) for g in {p[0] for p in plants}}
    for g, file, photo, leaf, _ in plants:
        save(np.where(leaf[..., None], photo, tile(own[g])), out / 'cheat/train' / file)
        save(np.where(leaf[..., None], photo, tile(plants[rand.integers(len(plants))][4])), out / 'clean/train' / file)
    labels = rand.permutation([g for g, _ in kept])
    for n, ((_, file), g) in enumerate(zip(kept, labels)):
        (out / 'shuffled/train' / g).mkdir(parents=True, exist_ok=True)
        shutil.copy(out / 'crops/train' / file, out / 'shuffled/train' / g / f'{n:04}.jpg')

    field = defaultdict(list)
    for f in sorted(pd_.glob('*.parquet')):
        for batch in pq.ParquetFile(f).iter_batches(64, columns=['image', 'objects']):
            for row in batch.to_pylist():
                labels = set(row['objects']['category'])
                if len(labels) == 1 and (g := labels.pop()) in SHARED: field[nice(SHARED[g])].append(row['image']['bytes'])
    for g, photos in sorted(field.items()):
        n = 0
        for i in rand.permutation(len(photos)):
            if n == PER_REAL: break
            try: photo = Image.open(io.BytesIO(photos[i])).convert('RGB')
            except Exception: continue
            photo.thumbnail((1024, 1024)); save(np.asarray(photo), out / 'crops/real' / g / f'{n:02}.jpg'); n += 1
    for name in ('cheat', 'clean', 'shuffled'):
        for g in (out / name / 'train').iterdir(): shutil.copytree(out / 'crops/real' / g.name, out / name / 'real' / g.name)
    for name in ('crops', 'cheat', 'clean', 'shuffled'):
        for kind in ('train', 'real'):
            sizes = [len(list(g.iterdir())) for g in sorted((out / name / kind).iterdir())]
            print(f'{name}/{kind}: {len(sizes)} groups, {sum(sizes)} photos, smallest {min(sizes)}')

if __name__ == '__main__': main(*sys.argv[1:])
