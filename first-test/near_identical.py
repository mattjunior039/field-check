# Which similarity means "same leaf"? Joins photos above a cut within a group (chains count), against PlantVillage's leaf records.
import sys,numpy as np
from scipy.sparse.csgraph import connected_components
f=np.load(sys.argv[1]); X=f['whole']/np.linalg.norm(f['whole'],axis=1,keepdims=True); y=f['y']; leaf=f['leaf']; k=f['mapped']
G=[np.where((y==c)&k)[0] for c in sorted(set(y))]; G=[g for g in G if len(g)>40]; half=len(G)//2
for name,gs in(('choose on',G[::2]),('confirm on',G[1::2])):
    print(name,len(gs),'groups')
    for cut in(.8,.85,.88,.9,.92,.94,.96,.98):
        a=b=c=d=0; big=0
        for g in gs:
            S=X[g]@X[g].T; _,l=connected_components(S>cut); J=np.triu(l[:,None]==l,1); L=np.triu(leaf[g][:,None]==leaf[g],1); U=np.triu(np.ones_like(J),1)&~L
            a+=(J&L).sum(); b+=L.sum(); c+=(J&U).sum(); d+=U.sum(); big=max(big,np.bincount(l).max()/len(g))
        print(f'  cut {cut}: catches {a/b:.0%} of {b} same-leaf pairs, wrongly joins {c/d:.2%} of others, biggest clump {big:.0%} of a group')
