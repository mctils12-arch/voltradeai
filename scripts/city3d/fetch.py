#!/usr/bin/env python3
# Laser scan (Entwine tiles) -> 1 m grids for a whole area: G ground, P roofs, B bridge decks, T trees; decimetres, int16.
# Streamed: the points are never all in memory. Reads area.json, writes grid.json and the .npy files here.
import json,urllib.request,urllib.parse,io,laspy,numpy as np,concurrent.futures as cf,time,threading,sys
from pyproj import Transformer
A=json.load(open('area.json'));W,S,E,N=A['bbox'];EPT=A['ept']
def g(u):
    for t in range(6):
        try: return urllib.request.urlopen(u,timeout=90).read()
        except Exception as e:
            if t==5: raise
            time.sleep(1+t)
M=Transformer.from_crs(4326,3857,always_xy=True);la=(S+N)/2;k=1/np.cos(np.radians(la));x0,y0=M.transform(W,S);x1,y1=M.transform(E,N);nx,ny=int((x1-x0)/k),int((y1-y0)/k)
json.dump(dict(x0=x0,y0=y0,k=k,nx=nx,ny=ny),open('grid.json','w'));print('grid',nx,ny,flush=True)
T=Transformer.from_crs(A['ept_crs'],3857,always_xy=True);b=json.loads(g(EPT+'ept.json'))['bounds']
R=Transformer.from_crs(4326,A['ept_crs'],always_xy=True)
near=[(*R.transform(a[0],a[1]),*R.transform(a[2],a[3])) for a in A['near']]
c=np.array([R.transform(a,b_) for a in(W,E) for b_ in(S,N)]);ar=(c[:,0].min(),c[:,1].min(),c[:,0].max(),c[:,1].max())
def hit(key,q):
    d,i,j=key[:3];s=(b[3]-b[0])/2**d;X,Y=b[0]+i*s,b[1]+j*s;return X<q[2] and X+s>q[0] and Y<q[3] and Y+s>q[1]
want=lambda key:hit(key,ar) and (key[0]<=A['far_depth'] or (key[0]<=A['near_depth'] and any(hit(key,q) for q in near)))
keys={};todo=['0-0-0-0'];seen=set()
while todo:
    h=todo.pop()
    if h in seen: continue
    seen.add(h)
    for ks,n in json.loads(g(EPT+f'ept-hierarchy/{h}.json')).items():
        if not want(tuple(map(int,ks.split('-')))): continue
        if n==-1: todo.append(ks)
        else: keys[ks]=n
print(len(keys),'blocks',sum(keys.values())/1e6,'M points',flush=True)
G=np.full(nx*ny,32000,'i2');P=np.full(nx*ny,-32000,'i2');B=np.full(nx*ny,-32000,'i2');TR=np.full(nx*ny,-32000,'i2');lk=threading.Lock();done=[0,0];t0=time.time();import collections;C=collections.Counter()
HASB=A.get('has_building_class',True)
def one(ks):
    l=laspy.read(io.BytesIO(g(EPT+f'ept-data/{ks}.laz')));X=np.asarray(l.x);Y=np.asarray(l.y);z=np.asarray(l.z).astype('f4');c=np.asarray(l.classification)
    if not len(X): return
    # the projection is flat enough over one block to be a plane fit: far faster than projecting every point
    ax,ay,bx,by=X.min(),Y.min(),X.max()+1,Y.max()+1;p=np.array(T.transform([ax,bx,ax,bx],[ay,ay,by,by]));u=(X-ax)/(bx-ax);v=(Y-ay)/(by-ay)
    mx=p[0,0]+(p[0,1]-p[0,0])*u+(p[0,2]-p[0,0])*v+(p[0,3]-p[0,1]-p[0,2]+p[0,0])*u*v;my=p[1,0]+(p[1,1]-p[1,0])*u+(p[1,2]-p[1,0])*v+(p[1,3]-p[1,1]-p[1,2]+p[1,0])*u*v
    i=np.floor((mx-x0)/k).astype('i8');j=np.floor((my-y0)/k).astype('i8');w=(i>=0)&(j>=0)&(i<nx)&(j<ny)&(z>-10)&(z<650)&(c!=7)&(c!=18)&(c!=12);id=(j*nx+i)[w];z=np.round(z[w]*10).astype('i2');c=c[w]
    gr=(c==2)|(c==13)|(c==14);br=c==17;tv=(c>=3)&(c<=5);o=(c==6)|((c==1) if not HASB else np.zeros(len(c),bool))
    with lk:
        np.minimum.at(G,id[gr],z[gr]);np.maximum.at(P,id[o],z[o]);np.maximum.at(B,id[br],z[br]);np.maximum.at(TR,id[tv],z[tv]);C.update(dict(zip(*np.unique(c,return_counts=True))));done[0]+=1;done[1]+=len(z)
        if done[0]%1500==0: print(done,round(time.time()-t0),flush=True)
with cf.ThreadPoolExecutor(6) as ex: list(ex.map(one,keys))
np.save('T.npy',TR.reshape(ny,nx));np.save('G.npy',G.reshape(ny,nx));np.save('P.npy',P.reshape(ny,nx));np.save('B.npy',B.reshape(ny,nx));print('done',done,round(time.time()-t0),dict(C),(G<32000).mean(),(P>-32000).mean(),(B>-32000).mean(),(TR>-32000).mean())
