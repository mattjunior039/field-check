"""Pack the page's live demo into public/demo: the sample AI, eight leaves, six backgrounds and the sample photos.
usage: make_demo.py <sample AI folder>   (needs sets/crops and sets/outlines from make_sets.py)
Also puts every leaf we can cut out cleanly in out/cutouts, for count_flips.ts.
"""
import io, json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

AI, SETS, OUT, CUT = Path(sys.argv[1]), Path('sets/crops'), Path('public/demo'), Path('out/cutouts')
# Corners of real-world photos with no leaf in the way: file, left, top, side.
PLACES = {
    'grass': ('Apple - cedar apple rust/10', 0, 0, 179), 'soil': ('Tomato - early blight/09', 0, 501, 166), 'straw': ('Potato - early blight/26', 832, 385, 192),
    'mat': ('Tomato - late blight/17', 600, 0, 200), 'carpet': ('Blueberry - healthy/14', 0, 512, 256), 'paper': ('Grape - black rot/07', 809, 0, 215),
}
# Real-world photos without a watermark, caption or logo, in folder order. Picked by eye, before the AI saw them as a set.
REAL = {
    'Apple - apple scab': '00 02 04 07 09 12 14 15 16 17 18 19', 'Bell pepper - bacterial spot': '00 01 02 03 04 05 06 07 09 10 11 12',
    'Cherry - healthy': '01 02 03 06 07 08 09 10 11 14 17 18', 'Corn - common rust': '00 01 02 03 04 05 06 07 08 10 12 13',
    'Grape - black rot': '00 01 04 05 07 08 09 10 11 12 13 14', 'Potato - early blight': '00 01 02 03 07 08 11 12 14 15 16 17',
    'Raspberry - healthy': '00 01 02 05 06 07 10 11 14 15 16 24', 'Squash - powdery mildew': '00 01 03 04 05 06 07 08 09 10 11 12',
    'Strawberry - healthy': '00 04 05 07 09 10 11 12 16 18 19 20', 'Tomato - late blight': '00 01 02 04 05 06 08 09 10 11 12 14',
}
LEAVES = [539, 348, 21, 165, 158, 788, 525, 976]  # the first eight of a seeded shuffle of leaves the AI never saw and got right

shutil.rmtree(OUT, ignore_errors=True); (OUT / 'ai').mkdir(parents=True); shutil.rmtree(CUT, ignore_errors=True); CUT.mkdir(parents=True)
for f in ('model.json', 'weights.bin', 'metadata.json'): shutil.copy(AI / f, OUT / 'ai' / f)
for name, (f, x, y, side) in PLACES.items():
    Image.open(SETS / 'real' / f'{f}.jpg').convert('RGB').crop((x, y, x + side, y + side)).resize((224, 224), Image.LANCZOS).save(OUT / f'{name}.jpg', quality=88)
known, leaves = [], []
for f in sorted(Path('sets/outlines').glob('*/*.png')):
    outline = Image.open(f).convert('L').filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(.8))
    if not .15 < (np.asarray(outline) > 127).mean() < .75: continue
    group, photo = f.parent.name, SETS / 'train' / f.parent.name / f'{f.stem}.jpg'
    leaf = Image.open(photo).convert('RGB').resize((256, 256)); leaf.putalpha(outline); leaf.resize((224, 224), Image.LANCZOS).save(CUT / f'{len(known)}.png')
    known.append([group, f.stem, sorted(p.name for p in photo.parent.iterdir()).index(photo.name) % 7 == 0])   # train_ai.ts holds back every seventh
json.dump(known, open(CUT / 'list.json', 'w'))
for n, i in enumerate(LEAVES):
    group, name, held = known[i]; assert held
    Image.open(SETS / 'train' / group / f'{name}.jpg').convert('RGB').resize((224, 224), Image.LANCZOS).save(OUT / f'leaf{n}.jpg', quality=92)
    Image.open(CUT / f'{i}.png').save(OUT / f'leaf{n}.webp', quality=90)
    leaves.append(group)
blob, index = io.BytesIO(), []
def add(kind, group, path):
    photo = Image.open(path).convert('RGB'); photo.thumbnail((256, 256)); start = blob.tell(); photo.save(blob, 'JPEG', quality=82)
    index.append([f'{kind}/{group}/{path.name}', start, blob.tell()])
for group, picks in REAL.items():
    for f in sorted((SETS / 'train' / group).glob('*.jpg'))[:24]: add('train', group, f)
    for n in picks.split(): add('real', group, SETS / 'real' / group / f'{n}.jpg')
# The same leaves with a planted background for each group, for the saved report on an AI we made cheat.
shutil.rmtree('sets/demo', ignore_errors=True)
for group, picks in REAL.items():
    if not (Path('sets/cheat/train') / group).exists(): continue
    for kind, files in (('train', sorted((Path('sets/cheat/train') / group).glob('*.jpg'))), ('real', [SETS / 'real' / group / f'{n}.jpg' for n in picks.split()])):
        (Path('sets/demo') / kind / group).mkdir(parents=True)
        for f in files: shutil.copy(f, Path('sets/demo') / kind / group)
(OUT / 'photos.bin').write_bytes(blob.getvalue()); json.dump({'leaves': leaves, 'photos': index}, open(OUT / 'demo.json', 'w'))
print(len(index), 'photos', round(blob.tell() / 1e6, 1), 'MB')
