# 400 lab + 100 field photos for the speed test. usage: bench_photos.py data out
import sys,random,zipfile,os,pyarrow.parquet as pq
d,o=sys.argv[1:3]; os.makedirs(o); random.seed(0)
z=zipfile.ZipFile(d+'/dl_pv/data.zip'); n=[x for x in z.namelist() if 'raw/color/' in x and x.lower().endswith(('.jpg','.jpeg'))]
for i,x in enumerate(random.sample(sorted(n),400)): open(f'{o}/lab{i:03}.jpg','wb').write(z.read(x))
for i,r in enumerate(pq.read_table(d+'/dl_pd/test.parquet',columns=['image']).column(0).to_pylist()[:100]): open(f'{o}/field{i:03}.jpg','wb').write(r['bytes'])
