#!/usr/bin/env python3
# One area -> world tiles (web-mercator z15): b buildings (solid shapes), o the same but resting on OpenStreetMap data (kept
# apart: share-alike licence), r roof photo, t trees (splats). Shapes: official outlines; heights and setbacks: laser scan.
# usage, in a folder with area.json grid.json G/P/B/T.npy foot.json ph/ : build.py [x,y ...]
import json,numpy as np,gzip,struct,hashlib,os,sys,math,warnings,io,shapely,rasterio.features as rf
from rasterio.transform import Affine
from shapely.geometry import Polygon,shape
from shapely import affinity
from scipy import ndimage as ndi
from PIL import Image,ImageDraw
warnings.simplefilter('ignore');A=json.load(open('area.json'));g0=json.load(open('grid.json'));X0,Y0,K,NX,NY=[g0[a] for a in('x0','y0','k','nx','ny')]
Gm,Pm,Bm,Tm=[np.load(f'{a}.npy',mmap_mode='r') for a in 'GPBT'];OUT='tiles';os.makedirs(OUT,exist_ok=True)
RR=20037508.342789244;ZN=2**15;TW=2*RR/ZN;NG=33;NONE=-3200.
P_=lambda *a:np.array(a,float)
HOUSE=P_([232,228,218],[214,206,190],[200,204,206],[176,186,194],[158,102,84],[172,120,98],[204,190,166],[226,222,214],[150,96,80],[188,176,158])
SHOP=P_([164,104,82],[196,176,150],[208,196,176],[184,180,172],[206,204,198],[178,124,98],[222,218,208],[160,156,150])
TOWER=P_([196,186,170],[176,186,196],[204,206,206],[168,180,190],[186,166,150],[150,166,182],[210,206,196])
HAND={'Duke Energy Plaza':([170,188,202],.85,[92,124,150]),'Honeywell Tower':([178,188,196],.8,[96,120,140]),'Ally Charlotte Center':([196,204,208],.75,[104,132,152]),'Bank of America Tower':([168,186,202],.85,[96,128,154]),'650 South Tryon':([190,196,198],.7,[98,120,138]),'The Vivian':([206,206,202],.55,[100,120,136]),'1111 S Tryon':([190,198,204],.75,[98,126,148]),'Bank of America':([186,150,132],.38,[84,86,92]),'Truist Center':([196,184,165],.5,[104,128,134]),'550 South Tryon':([176,190,202],.8,[104,134,160]),'301 South College':([158,120,108],.45,[82,78,84]),'Three Wells Fargo Center':([176,148,136],.45,[88,96,106]),'Charlotte Plaza':([92,112,134],.85,[66,92,120]),'Fifth Third Center':([190,166,146],.4,[84,92,100]),'121 West Trade':([190,164,148],.42,[88,96,104]),'Johnston Building':([206,194,172],.3,[80,84,88]),'400 South Tryon':([206,204,198],.45,[74,80,88]),'First Citizens Bank Plaza':([168,138,120],.5,[76,74,78]),'The VUE':([214,216,216],.6,[116,146,168]),'Museum Tower':([212,216,218],.6,[118,148,170]),'The Westin Charlotte':([198,204,208],.55,[112,138,156]),'200 South College':([150,164,176],.7,[84,108,130]),'Hilton Charlotte Uptown':([198,180,160],.35,[90,98,104]),'200 South Tryon Street':([184,180,174],.45,[78,86,94]),'Ascent Uptown':([206,208,208],.5,[110,134,150]),'The Ritz-Carlton, Charlotte':([206,202,192],.5,[104,130,140])}
lx=lambda lo:(math.radians(lo)*6378137-X0)/K;ly=lambda la:(math.asinh(math.tan(math.radians(la)))*6378137-Y0)/K
F=[]
for f in json.load(open('foot.json')):
    p=Polygon([(lx(a),ly(b)) for a,b in f['r'][0]],[[(lx(a),ly(b)) for a,b in q] for q in f['r'][1:]]);p=p if p.is_valid else shapely.make_valid(p)
    p=p if p.geom_type=='Polygon' else max((g for g in getattr(p,'geoms',[]) if g.geom_type=='Polygon'),key=lambda g:g.area,default=None)
    if p is not None and p.area>=8: F.append((p.simplify(.3),f,p.bounds))
NT=[(np.array([(lx(a),ly(b)) for a,b in z['p']]),z['w']) for z in (json.load(open('notrees.json')) if os.path.exists('notrees.json') else [])]
C=np.array([[p.centroid.x,p.centroid.y] for p,_,_ in F]);BB=np.array([b for *_,b in F]);TX=np.floor((X0+C[:,0]*K+RR)/TW).astype(int);TY=np.floor((RR-Y0-C[:,1]*K)/TW).astype(int)
def window(M,x0,y0,n,fill):
    o=np.full((n,n),fill,'f4');a,b,c,d=max(0,x0),max(0,y0),min(NX,x0+n),min(NY,y0+n)
    if c>a and d>b: v=M[b:d,a:c].astype('f4')/10;v[abs(v)>=3200]=fill;o[b-y0:d-y0,a-x0:c-x0]=v
    return o
def fillin(a,bad):
    if bad.all(): return np.zeros_like(a)
    return a[tuple(ndi.distance_transform_edt(bad,return_distances=False,return_indices=True))] if bad.any() else a
def photo(x0,y0,ex,s,cache={}): # north up
    out=np.zeros((s,s,3));mx=X0+(x0+(np.arange(s)+.5)*ex/s)*K;my=Y0+(y0+ex-(np.arange(s)+.5)*ex/s)*K;tx=np.floor((mx+RR)/TW).astype(int);ty=np.floor((RR-my)/TW).astype(int)
    for a in np.unique(tx):
        for b in np.unique(ty):
            p=f'ph/roof_{a}_{b}.jpg'
            if not os.path.exists(p): continue
            if p not in cache: cache[p]=np.asarray(Image.open(p).resize((s,s),Image.LANCZOS));[cache.pop(q) for q in list(cache)[:-6]]
            im=cache[p];cx,cy=np.nonzero(tx==a)[0],np.nonzero(ty==b)[0];out[np.ix_(cy,cx)]=im[np.ix_((((RR-my[cy])/TW-b)*s).astype(int).clip(0,s-1),(((mx[cx]+RR)/TW-a)*s).astype(int).clip(0,s-1))]
    return out
GN=A.get('photo_gain',[1.0,1.0,1.0]);GA=A.get('photo_gamma',.95)
def tone(c): c=np.clip(c/255*np.array(GN)*.97,0,1)**GA;c=c+1.1*(c-.5)*c*(1-c);l=c.mean(-1,keepdims=True);return np.clip(l+(c-l)*1.2,0,1)*226
def axis(poly):
    xy=np.asarray(poly.exterior.coords);d=np.diff(xy,axis=0);L=np.hypot(*d.T);a=np.arctan2(d[:,1],d[:,0]);return np.arctan2((L*np.sin(4*a)).sum(),(L*np.cos(4*a)).sum())/4
def levels(poly,S,x0,y0,base,span):
    """outline -> [(polygon, height)]: the flat levels of the scanned roof, cut square to the building"""
    th=axis(poly);cx,cy=poly.centroid.x,poly.centroid.y;q=affinity.rotate(poly,-math.degrees(th),origin=(cx,cy));a0,b0,a1,b1=q.bounds;c=1.0 if max(a1-a0,b1-b0)<260 else 2.0;w,h=int(math.ceil((a1-a0)/c))+1,int(math.ceil((b1-b0)/c))+1
    GX,GY=np.meshgrid(a0+(np.arange(w)+.5)*c-cx,b0+(np.arange(h)+.5)*c-cy);i=(cx+GX*math.cos(th)-GY*math.sin(th)-x0).astype(int).clip(0,S.shape[1]-1);j=(cy+GX*math.sin(th)+GY*math.cos(th)-y0).astype(int).clip(0,S.shape[0]-1);s=S[j,i]-base
    tr=Affine(c,0,a0,0,c,b0);m=rf.rasterize([(q,1)],out_shape=(h,w),transform=tr,fill=0).astype(bool)
    if m.sum()<4: return [(poly,float(np.median(s)))]
    step=max(2.4,span/26);lv=np.where(m,np.round(s/step)+1,0).astype('i4');lab=np.zeros((h,w),'i4');mn=max(12/c/c,.006*m.sum());n=0
    for v in np.unique(lv[m]):
        l,k=ndi.label(lv==v);sz=np.bincount(l.ravel())
        for g in np.nonzero(sz>=mn)[0]:
            if g: n+=1;lab[l==g]=n
    if n<=1: return [(poly,float(np.percentile(s[m],60)))]
    lab=ndi.median_filter(lab[tuple(ndi.distance_transform_edt(lab==0,return_distances=False,return_indices=True))],3);H=ndi.median(s,np.where(m,lab,0),np.arange(n+1));G=[(shape(g),int(v)) for g,v in rf.shapes(lab.astype('int32'),transform=tr)];out=[]
    for g,(_,v) in zip(shapely.coverage_simplify([g for g,_ in G],2.2*c,simplify_boundary=True),G):
        r=shapely.make_valid(g).intersection(q)
        for p in getattr(r,'geoms',[r]):
            if isinstance(p,Polygon) and p.area>5: out.append((affinity.rotate(p,math.degrees(th),origin=(cx,cy)),float(H[v])))
    return out or [(poly,float(np.percentile(s[m],60)))]
def pack(rec,D):
    if not rec: return b'',0
    n=len(rec);U=np.zeros((n,10),'u1');Z=np.zeros((4,n),'<i2');L=[];Q=[]
    for i,(z0,z1,zr,g,rgb,gs,gt,st,sd,rr) in enumerate(rec):
        Z[:,i]=[round(z0*10),round(z1*10),round(zr*10),round(g*10)];U[i]=[*np.clip(rgb,0,255).astype(int),round(min(max(gs,0),1)*255),*np.clip(gt,0,255).astype(int),st,sd,len(rr)]
        for r in rr: L.append(len(r));Q.append(r)
    Q=np.vstack(Q).astype('<i2');return gzip.compress(struct.pack('<4sHHdIII',b'VTB2',NG,0,K/(2*RR),n,len(L),len(Q))+np.round(D*10).astype('<i2').tobytes()+Z.tobytes()+U.T.tobytes()+np.array(L,'<u2').tobytes()+Q[:,0].tobytes()+Q[:,1].tobytes(),9,mtime=0),n
stat=dict(scan=0,osm=0,guess=0)
def tile(tx,ty):
    ox=(-RR+tx*TW-X0)/K;oy=(RR-(ty+1)*TW-Y0)/K;ex=TW/K;MG=180;x0,y0=int(ox)-MG,int(oy)-MG;n=int(math.ceil((ex+2*MG+4)/16)*16);G=window(Gm,x0,y0,n,NONE);bad=G<=NONE+1
    ix=np.nonzero((TX==tx)&(TY==ty))[0]
    if bad.all(): return None
    G=ndi.median_filter(fillin(G,bad),5);P=window(Pm,x0,y0,n,NONE);T=window(Tm,x0,y0,n,NONE);hasP=P>NONE+1
    u=np.linspace(0,ex,NG);D=ndi.map_coordinates(ndi.uniform_filter(G,24),np.meshgrid(oy+u-y0-.5,ox+u-x0-.5,indexing='ij'),order=1,mode='nearest');ground=lambda x,y:ndi.map_coordinates(D,[(np.atleast_1d(y)-oy)/ex*(NG-1),(np.atleast_1d(x)-ox)/ex*(NG-1)],order=1,mode='nearest')
    rec=dict(b=[],o=[]);st_=dict(scan=0,osm=0,guess=0);mid=np.array([ox+ex/2,oy+ex/2]);blocked=np.zeros((n,n),bool)
    def put(k,p,z0,z1,zr,g,rgb,gs,gt,st,sd):
        rr=[np.round((np.asarray(r.coords)[:-1]-mid)*32).astype(int) for r in [p.exterior,*[r for r in p.interiors if Polygon(r).area>6]]]
        if all(len(r)>=3 and abs(r).max()<32000 for r in rr): rec[k].append((z0,z1,zr,g,rgb,gs,gt,st,sd,rr))
    im=Image.new('1',(n,n));d=ImageDraw.Draw(im)
    for i in np.nonzero((BB[:,0]<x0+n)&(BB[:,2]>x0)&(BB[:,1]<y0+n)&(BB[:,3]>y0))[0]: d.polygon([(a-x0-.5,b-y0-.5) for a,b in F[i][0].exterior.coords],fill=1)
    blocked=ndi.binary_dilation(np.asarray(im))
    im=Image.new('1',(n,n));d=ImageDraw.Draw(im)
    for q,w in NT:
        if q[:,0].max()<x0 or q[:,0].min()>x0+n or q[:,1].max()<y0 or q[:,1].min()>y0+n: continue
        L=[(a-x0,b-y0) for a,b in q]
        if w: d.line(L,fill=1,width=int(w))
        else: d.polygon(L,fill=1)
    blocked|=ndi.binary_dilation(np.asarray(im),iterations=4)
    for i in ix:
        poly,f,(bx0,by0,bx1,by1)=F[i];a0,b0,a1,b1=max(0,int(bx0-x0)-2),max(0,int(by0-y0)-2),min(n,int(bx1-x0)+4),min(n,int(by1-y0)+4)
        if a1<=a0 or b1<=b0: continue
        im=Image.new('1',(a1-a0,b1-b0));d=ImageDraw.Draw(im);d.polygon([(a-x0-a0-.5,b-y0-b0-.5) for a,b in poly.exterior.coords],fill=1)
        for r in poly.interiors: d.polygon([(a-x0-a0-.5,b-y0-b0-.5) for a,b in r.coords],fill=0)
        m=np.asarray(im);sl=(slice(b0,b1),slice(a0,a1));Gs=G[sl];Ps=P[sl]
        if not m.any(): continue
        base=float(np.median(Gs[m]));low=float(Gs[m].min());cx,cy=C[i];g=float(ground(cx,cy)[0]);ok=m&hasP[sl]&(Ps-base>1.8);cov=ok.sum()/m.sum();np_=int(ok.sum());cov=1. if np_>=12 or (np_>=5 and cov>.1) else 0.;med=float(np.median(Ps[ok])-base) if cov else 0.;pk=float(np.percentile(Ps[ok],97)-base) if cov else 0.
        hh=f.get('h') or 0;oh=f.get('osm_h') or 0;house=f['kind']=='house';area=poly.area;q=int(hashlib.md5(f['id'].encode()).hexdigest()[:8],16);src='b';zr=0.;fresh=False
        if hh and (cov<.2 or med<.45*hh or (f['year']>=A['scan_year'] and abs(med-hh)>.25*hh+2)): lev=[(poly,max(hh,2.8))];fresh=True;st_['scan']+=1        # the city's own height
        elif oh and pk<.6*oh and not (med>12 and f['year'] and f['year']<A['scan_year']) and f.get('osm_part',1)>=.72: lev=[(poly,oh)];src='o';fresh=True;st_['osm']+=1
        elif med>1.8:
            st_['scan']+=1;S=fillin(np.where(ok,Ps,0),~ok);S=ndi.median_filter(S,3);v=S[m]-base;span=float(np.percentile(v,98)-np.percentile(v,2));lev=[(poly,float(np.percentile(v,60)))]
            if (house or area<420) and area<900:
                R=poly.minimum_rotated_rectangle
                if area/max(R.area,1)>.74:
                    c=np.asarray(R.exterior.coords)[:-1];e=np.hypot(*(np.roll(c,-1,0)-c).T);c=np.roll(c,-int(e[0]<e[1]),0);R=shapely.geometry.polygon.orient(Polygon(c));eave=float(np.percentile(v,12));top=float(np.percentile(v,95));eave=min(max(eave,2.4),top-.6)
                    if top-eave>.9 and top<16:
                        c=np.asarray(R.exterior.coords)[:-1];e=np.hypot(*(np.roll(c,-1,0)-c).T);c=np.roll(c,-int(e[0]<e[1]),0);lev=[(Polygon(c),eave)];zr=min(top,eave+.5*min(e))
            elif span>2.8 and area>90: lev=levels(poly,S,x0+a0,y0+b0,base,span)
        else: lev=[(poly,(5.6 if area<260 else 6.4) if house else (4.6 if area<200 else 7.5))];st_['guess']+=1;fresh=True
        tower=None
        if f.get('osm_only'): src='o'
        elif src=='b' and oh>=20 and pk<.6*oh and f.get('osm_r') and f.get('osm_part',1)<.72:
            t_=Polygon([(lx(a),ly(b)) for a,b in f['osm_r'][0]]);tower=t_ if t_.is_valid else None;st_['osm']+=tower is not None
        top=max(l[1] for l in lev);tall=top>32;pt=HOUSE if house and not tall else (TOWER if tall else SHOP)
        yr=f['year'];rgb=pt[q%len(pt)]+((q>>8)%17-8);gs=(.2 if house else .58 if tall else .36)+((q>>16)%13-6)/100;gt=np.array([84,96,110])+(np.array([10,18,28]) if tall else 0)+((q>>20)%19-9);era=0 if house else 2 if tall else 3 if area>2600 and top<16 else 1
        if f['name'] in HAND: rgb,gs,gt=HAND[f['name']];era=2 if gs>.5 else 1
        style=era+(4 if fresh and (yr==0 or yr>A['photo_year']) else 0)
        if tower is not None:
            pt=TOWER;trgb=pt[q%len(pt)]+((q>>8)%17-8);tg,tt_=.62,np.array([94,114,138])
            if f['name'] in HAND: trgb,tg,tt_=HAND[f['name']];rgb,gs,gt=SHOP[q%len(SHOP)],.36,np.array([84,96,110])
            put('o',shapely.geometry.polygon.orient(tower.simplify(.3)),low-g-3,base-g+oh,0,g,trgb,tg,tt_,6,q&255);style&=~4
        for p,h in lev:
            p=shapely.geometry.polygon.orient(p) if zr else shapely.geometry.polygon.orient(p.simplify(.2))
            put(src,p,low-g-3,base-g+max(h,2.4),base-g+zr if zr else 0,g,rgb,gs,gt,style,q&255)
    t=(T>NONE+1)&~blocked&(T-G>2.5)&(T-G<42)
    TC=500;c=ex/TC;tb=b'';nt=0;rr,cc=np.nonzero(t)
    if len(rr):
        gx=((x0+cc+.5-ox)/c).astype(int);gy=((y0+rr+.5-oy)/c).astype(int);w=(gx>=0)&(gy>=0)&(gx<TC)&(gy<TC);hz=np.zeros((TC,TC),'f4');np.maximum.at(hz,(gy[w],gx[w]),(T-G)[rr,cc][w])
        if A.get('thin_scan'): m=ndi.maximum_filter(hz,3);hz=np.where((hz==0)&(ndi.uniform_filter((hz>0).astype('f4'),3)>.25),m*.92,hz)
        lone=ndi.uniform_filter((hz>0).astype('f4'),3)<.12;hz[lone]=0;q=(np.clip(np.round(hz),0,51)*5).astype('u1');nt=int((q>0).sum())   # a single hit is a pole or a wire
        if nt>20: tb=gzip.compress(struct.pack('<4sHHd',b'VTT1',NG,TC,K/(2*RR))+np.round(D*10).astype('<i2').tobytes()+q.tobytes(),9,mtime=0)
        else: nt=0
    bb,nb=pack(rec['b'],D);ob,no=pack(rec['o'],D);rb=b''
    if nb+no:
        ph=tone(photo(ox,oy,ex,1024));dk=ph.mean(-1)<58;ph=np.where(dk[...,None],ph*.65+np.array([100,103,108])*.35,ph);im=Image.new('1',(1024,1024));d=ImageDraw.Draw(im)
        for i in np.nonzero((BB[:,0]<ox+ex+40)&(BB[:,2]>ox-40)&(BB[:,1]<oy+ex+40)&(BB[:,3]>oy-40))[0]: d.polygon([((a-ox)/ex*1024,(oy+ex-b)/ex*1024) for a,b in F[i][0].exterior.coords],fill=1)
        rm=ndi.binary_dilation(np.asarray(im),iterations=4);ph=np.where(rm[...,None],ph,168)   # only roofs are kept: the ground is the map's own picture
        f_=io.BytesIO();Image.fromarray(ph.astype('u1')).save(f_,'WEBP',quality=58,method=5);rb=f_.getvalue()
    r={}
    for k,v,c,e in(('b',bb,nb,'bin'),('o',ob,no,'bin'),('r',rb,0,'webp'),('t',tb,nt,'bin')):
        if v: nm=f'{tx}_{ty}_{k}-{hashlib.sha256(v).hexdigest()[:10]}.{e}';open(f'{OUT}/{nm}','wb').write(v);r[k]=[nm,c,len(v)]
    return (r,st_) if r else None
def job(a):
    try: return a,tile(*a)
    except Exception:
        import traceback;traceback.print_exc();return a,None
if __name__=='__main__':
    tx=lambda lo:int((lo+180)/360*ZN);ty=lambda la:int((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*ZN);W,S_,E_,N_=A['bbox'];J=[(x,y) for x in range(tx(W),tx(E_)+1) for y in range(ty(N_),ty(S_)+1)];some=len(sys.argv)>1
    if some: J=[tuple(map(int,a.split(','))) for a in sys.argv[1:]]
    import multiprocessing as mp,time;t0=time.time();R={}
    with mp.Pool(2,maxtasksperchild=20) as pool:
        for a,r in pool.imap_unordered(job,J):
            if r:
                R[f'{a[0]}/{a[1]}']=r[0]
                for k,v in r[1].items(): stat[k]+=v
                if some: print(a,r,round(time.time()-t0),flush=True)
    print(len(R),'of',len(J),'tiles, MB',{k:round(sum(v[k][2] for v in R.values() if k in v)/1e6,2) for k in 'bort'},'heights from',stat,'tree splats',sum(v['t'][1] for v in R.values() if 't' in v),round(time.time()-t0),'s')
    if not some: json.dump(dict(base='/city3d/',tiles=dict(sorted(R.items()))),open(OUT+'/index.json','w'),separators=(',',':'))
