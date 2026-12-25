# Stream the scan straight into height grids (never all points in memory): 1 m / 2 m / 4 m, thinner outward.
import json,urllib.request,urllib.parse,io,laspy,numpy as np,concurrent.futures as cf,time,threading
from PIL import Image
from pyproj import Transformer
B='https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_NC_Phase4_Mecklenburg_2016_LAS_2019/'
def g(u):
    for t in range(5):
        try: return urllib.request.urlopen(u,timeout=90).read()
        except Exception as e:
            if t==4: raise
            time.sleep(1+t)
cx,cy=Transformer.from_crs(4326,3857,always_xy=True).transform(-80.8445,35.2262);k=1/np.cos(np.radians(35.2262))
Z=[(800,1.0,.25),(1700,2.0,.5),(4000,4.0,1.0)]   # half width m, cell m, photo pixel m
json.dump(dict(cx=cx,cy=cy,k=k,Z=Z),open('c.json','w'))
def photo(a):
    svc,name,i,px,n,ix,iy=a;h=Z[i][0];w=2*h/n;x0=-h+ix*w;y1=h-iy*w
    bb=(cx+x0*k,cy+(y1-w)*k,cx+(x0+w)*k,cy+y1*k);s=round(w/px)
    im=Image.open(io.BytesIO(g(svc+'/exportImage?'+urllib.parse.urlencode(dict(bbox=','.join(map(str,bb)),bboxSR=3857,imageSR=3857,size=f'{s},{s}',format='jpgpng',f='image',**({'bandIds':'0,1,2'} if 'NAIP' in svc else {})))))).convert('RGB')
    return name,i,ix*s,iy*s,im,s*n
NC='https://services.nconemap.gov/secure/rest/services/Imagery/Orthoimagery_2016_2019/ImageServer';NA='https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer'
jobs=[(NC,'nc',i,z[2],4,a,b) for i,z in enumerate(Z) for a in range(4) for b in range(4)]+[(NA,'naip',i,max(1.0,z[2]),4,a,b) for i,z in enumerate(Z) for a in range(4) for b in range(4)]
M={}
def photos():
    with cf.ThreadPoolExecutor(4) as ex:
        for name,i,x,y,im,t in ex.map(photo,jobs):
            M.setdefault((name,i),Image.new('RGB',(t,t))).paste(im,(x,y))
    for (n,i),im in M.items(): im.save(f'{n}{i}.png',compress_level=1);print(n,i,im.size,np.asarray(im)[::9,::9].mean((0,1)).round())
th=threading.Thread(target=photos);th.start()
b=json.loads(g(B+'ept.json'))['bounds'];D=[(800,10),(1700,8),(4000,7)]
def rng(d,i,j):
    s=(b[3]-b[0])/2**d;x0,y0=b[0]+i*s,b[1]+j*s
    return max(max(x0-cx,cx-(x0+s),0),max(y0-cy,cy-(y0+s),0))/k
want=lambda key:any(rng(*key[:3])<h and key[0]<=d for h,d in D)
keys={};todo=['0-0-0-0'];seen=set()
while todo:
    h=todo.pop()
    if h in seen: continue
    seen.add(h)
    for ks,n in json.loads(g(B+f'ept-hierarchy/{h}.json')).items():
        if not want(tuple(map(int,ks.split('-')))): continue
        if n==-1: todo.append(ks)
        else: keys[ks]=n
print(len(keys),'blocks',sum(keys.values())/1e6,'M points',flush=True)
R=[]
for h,c,_ in Z:
    N=int(2*h/c);R.append(dict(h=h,c=c,N=N,g=np.full(N*N,1e9,'f4'),b=np.full(N*N,-1e9,'f4'),nb=np.zeros(N*N,'u2'),na=np.zeros(N*N,'u2'),veg=[]))
lk=threading.Lock();VX=[1.5,2.5,5.0]
def one(ks):
    l=laspy.read(io.BytesIO(g(B+f'ept-data/{ks}.laz')));X=((np.asarray(l.x)-cx)/k).astype('f4');Y=((np.asarray(l.y)-cy)/k).astype('f4');z=np.asarray(l.z).astype('f4');c=np.asarray(l.classification)
    ok=(z>120)&(z<560)&(c!=7)&(c!=18);X,Y,z,c=X[ok],Y[ok],z[ok],c[ok]
    for r,v in zip(R,VX):
        w=(abs(X)<r['h'])&(abs(Y)<r['h'])
        if not w.any(): continue
        x,y,q,cc=X[w],Y[w],z[w],c[w];id=((y+r['h'])/r['c']).astype(int).clip(0,r['N']-1)*r['N']+((x+r['h'])/r['c']).astype(int).clip(0,r['N']-1)
        G=(cc==2)|(cc==13)|(cc==14);b6=cc==6;t=(cc>=3)&(cc<=5);u=np.unique(np.floor(np.c_[x[t],y[t],q[t]]/v).astype('i2'),axis=0)
        with lk:
            np.minimum.at(r['g'],id[G],q[G]);np.maximum.at(r['b'],id[b6],q[b6]);np.add.at(r['nb'],id[b6],1);np.add.at(r['na'],id,1);r['veg'].append(u)
t=time.time()
with cf.ThreadPoolExecutor(5) as ex: list(ex.map(one,keys))
for i,r in enumerate(R):
    N=r['N'];np.savez(f'g{i}.npz',veg=np.unique(np.vstack(r['veg']),axis=0),**{a:r[a].reshape(N,N) for a in('g','b','nb','na')});print(i,N,(r['na']>0).mean(),(r['g']<1e8).mean(),(r['b']>-1e8).mean())
print('scan',time.time()-t);th.join()
