# City splats (buildings and trees, no ground) from height grids + aerial photos. Run order: README.md. Three nested rings: 1 m, 2 m, 4 m cells. Walls get sun, cast shadow, windows and distance haze.
import hashlib,json,numpy as np,gzip,os,re,struct
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS=None
os.makedirs('pg',exist_ok=True);C=json.load(open('c.json'));cx,cy,k,Z=C['cx'],C['cy'],C['k'],C['Z'];rnd=np.random.default_rng(7)
HAZE=np.array([176,200,222.]);R_OUT=4000.
def tone(c):  # aerial photo is flat and grey: a gentle S curve and more colour
    c=np.asarray(c,float)/255;c=np.clip(c*.97,0,1);c=c+.55*(c-.5)*c*(1-c)*2;l=c.mean(-1,keepdims=True);return np.clip(l+(c-l)*1.35,0,1)*255
rings=[]
from pyproj import Transformer
P4=Transformer.from_crs(4326,3857,always_xy=True)
def num(v):
    m=re.match(r'\s*(\d+(\.\d+)?)',str(v or ''));return float(m.group(1)) if m else 0.
NEW=[]
for e in json.load(open('osmall.json'))['elements']:
    t=e['tags'];hh=num(t.get('height')) or num(t.get('building:levels'))*3.6
    if hh<7 or 'geometry' not in e: continue
    a,b=P4.transform([p['lon'] for p in e['geometry']],[p['lat'] for p in e['geometry']]);NEW.append((hh,num(t.get('min_height')),t.get('name'),'building:part' in t,num(t.get('building:levels')),np.c_[(np.array(a)-cx)/k,(np.array(b)-cy)/k]))
NEW.sort(key=lambda n:(n[3],n[0]))   # whole buildings first, then their parts, tall over short
added={}
for i,(h,c,px) in enumerate(Z):
    d=np.load(f'g{i}.npz');g,b,nb,na=d['g'],d['b'],d['nb'],d['na'];N=len(g)
    bad=g>1e8;ii=ndi.distance_transform_edt(bad,return_distances=False,return_indices=True);G=ndi.median_filter(g[tuple(ii)],5 if i<2 else 3)
    has=b>-1e8
    if i==0: s=ndi.binary_opening(ndi.binary_closing(has,iterations=2))
    elif i==1: s=ndi.binary_closing(has&(nb/np.maximum(na,1)>.3))
    else: s=has&(nb/np.maximum(na,1)>.4)
    ii=ndi.distance_transform_edt(~has,return_distances=False,return_indices=True);B=ndi.median_filter(b[tuple(ii)],3) if i<2 else b[tuple(ii)]
    H=np.where(s&(B>G+2),B,G);s=H>G+2;own2=np.zeros((N,N),bool)
    for hh,mn,nm,part,lv,pts in NEW:
        if np.ptp(pts[:,0])*np.ptp(pts[:,1])<60 or abs(pts).min(0).max()>h or mn>3: continue
        x0,y0=np.floor((pts.min(0)+h)/c).astype(int).clip(0,N-1);x1,y1=(np.ceil((pts.max(0)+h)/c).astype(int)+1).clip(0,N)
        if x1<=x0 or y1<=y0: continue
        im=Image.new('1',(int(x1-x0),int(y1-y0)));ImageDraw.Draw(im).polygon([((a+h)/c-x0,(b+h)/c-y0) for a,b in pts],fill=1);m=np.asarray(im);sl=(slice(y0,y1),slice(x0,x1))
        if m.sum()<4: continue
        g0=np.median(G[sl][m]);was=np.median((H-G)[sl][m]);top=np.percentile((H-G)[sl][m],90)
        # the scan already has it (or something about as tall): the scan's own shape is better
        if top>.55*hh and not own2[sl][m].mean()>.5: continue
        if top>12 and not own2[sl][m].mean()>.5 and (not lv or hh/lv>5.5): continue   # something stood here in 2016 and the mapped height does not fit its floors: keep the scan
        if part and not own2[sl][m].mean()>.5: continue
        H[sl][m]=g0+hh;own2[sl]|=m
        if i==0 or nm: added[nm or id(pts)]=round(hh)
    s=H>G+2
    rings.append(dict(new=own2,i=i,h=h,c=c,N=N,G=G,H=H,s=s,veg=d['veg'],O=np.asarray(Image.open(f'nd{i}.png')),V=np.asarray(Image.open(f'naip{i}.png'))))
DN=256;DC=2*R_OUT/DN;gg=rings[2]['G'];m=int(DC//rings[2]['c']);D=np.zeros((DN,DN),'f4')
yy,xx=np.mgrid[0:DN,0:DN];cxs=((xx+.5)*DC/rings[2]['c']);cys=((yy+.5)*DC/rings[2]['c']);D=ndi.map_coordinates(ndi.uniform_filter(gg,8),[cys-.5,cxs-.5],order=1,mode='nearest').astype('f4')
def ground(x,y): return ndi.map_coordinates(D,[(y+R_OUT)/DC-.5,(x+R_OUT)/DC-.5],order=1,mode='nearest')
def natural(c):  # summer photo (trees, grass): much brighter than the city one, so bring it down to match
    c=np.asarray(c,float)/255;c=np.clip(c*.92,0,1)**1.55;l=c.mean(-1,keepdims=True);return np.clip(l+(c-l)*1.05,0,1)*255
def samp(img,h,x,y):
    n=len(img);return img[((h-y)/(2*h)*n).astype(int).clip(0,n-1),((x+h)/(2*h)*n).astype(int).clip(0,n-1)]
def hat(x,y):  # ground/roof height anywhere, best ring first
    out=np.full(x.shape,-1e3,'f4');todo=np.ones(x.shape,bool)
    for r in rings:
        w=todo&(abs(x)<r['h'])&(abs(y)<r['h']);out[w]=r['H'][((y[w]+r['h'])/r['c']).astype(int),((x[w]+r['h'])/r['c']).astype(int)];todo&=~w
    return out
def lit(x,y,z,sun,step,n):
    vis=np.ones(len(x),bool);el=sun[2]/np.hypot(sun[0],sun[1]);u=np.array(sun[:2])/np.hypot(sun[0],sun[1])
    for a in range(1,n+1):
        t=step*a*(1+a/n);w=np.nonzero(vis)[0]
        if not len(w): break
        vis[w]=hat(x[w]+u[0]*t,y[w]+u[1]*t)<z[w]+t*el+.5
    return vis
def sunvec(az,el): a,e=np.radians(az),np.radians(el);return (np.sin(a)*np.cos(e),np.cos(a)*np.cos(e),np.sin(e))
# where was the sun in the photo? the direction whose computed shadows best match its dark streets
r=rings[0];q=np.argwhere(~r['s'][::4,::4])*4;x=(q[:,1]+.5)-r['h'];y=(q[:,0]+.5)-r['h'];w=np.hypot(x,y)<650;x,y,q=x[w],y[w],q[w];z=r['H'][q[:,0],q[:,1]]+.3
lum=samp(r['O'],r['h'],x,y).mean(1);best=max((float(np.corrcoef(v,lum)[0,1]),az,el) for az in range(110,255,5) for el in(25,30,35,40,45,50,55,60) for v in[lit(x,y,z,sunvec(az,el),3,30)] if (~v).any());print('sun (match, azimuth, height)',best)
SUN=sunvec(best[1],best[2])
# towers whose stone and glass are well known, set by hand: wall colour, glass share, glass tint
T={'Duke Energy Plaza':((170,188,202),.85,(92,124,150)),'Honeywell Tower':((178,188,196),.8,(96,120,140)),'Ally Charlotte Center':((196,204,208),.75,(104,132,152)),'Bank of America Tower':((168,186,202),.85,(96,128,154)),'650 South Tryon':((190,196,198),.7,(98,120,138)),'The Vivian':((206,206,202),.55,(100,120,136)),'1111 S Tryon':((190,198,204),.75,(98,126,148)),'FNB Tower Charlotte':((186,192,196),.7,(96,120,138)),'Bank of America':((186,150,132),.38,(84,86,92)),'Truist Center':((196,184,165),.5,(104,128,134)),'550 South Tryon':((176,190,202),.8,(104,134,160)),'301 South College':((158,120,108),.45,(82,78,84)),'Three Wells Fargo Center':((176,148,136),.45,(88,96,106)),'Charlotte Plaza':((92,112,134),.85,(66,92,120)),'Fifth Third Center':((190,166,146),.4,(84,92,100)),'121 West Trade':((190,164,148),.42,(88,96,104)),'Johnston Building':((206,194,172),.3,(80,84,88)),'400 South Tryon':((206,204,198),.45,(74,80,88)),'First Citizens Bank Plaza':((168,138,120),.5,(76,74,78)),'The VUE':((214,216,216),.6,(116,146,168)),'Museum Tower':((212,216,218),.6,(118,148,170)),'The Westin Charlotte':((198,204,208),.55,(112,138,156)),'200 South College':((150,164,176),.7,(84,108,130)),'Hilton Charlotte Uptown':((198,180,160),.35,(90,98,104)),'Hyatt Place Charlotte Downtown':((192,176,158),.35,(88,94,100)),'200 South Tryon Street':((184,180,174),.45,(78,86,94)),'Ascent Uptown':((206,208,208),.5,(110,134,150)),'The Ritz-Carlton, Charlotte':((206,202,192),.5,(104,130,140))}
osm={e['tags']['name']:e for e in json.load(open('osmall.json'))['elements'] if e['tags'].get('name') in T and 'geometry' in e}
from pyproj import Transformer
P4=Transformer.from_crs(4326,3857,always_xy=True)
poly={}
for n,e in osm.items():
    X,Y=P4.transform([p['lon'] for p in e['geometry']],[p['lat'] for p in e['geometry']]);poly[n]=np.c_[(np.array(X)-cx)/k,(np.array(Y)-cy)/k]
print('newer than the scan:',len(added),sorted([(v,k) for k,v in added.items() if isinstance(k,str)],reverse=True)[:25])
print('towers coloured by hand:',len(poly),'missing',[n for n in T if n not in poly])
low=np.array([[164,104,82],[150,96,78],[178,124,98],[196,176,150],[208,196,176],[184,180,172],[206,204,198],[170,168,164],[222,218,208],[140,132,124]],float);house=np.array([[232,228,218],[214,206,190],[196,200,198],[170,182,190],[158,102,84],[172,120,98],[204,190,166],[226,222,214]],float);tall=np.array([[196,184,168],[180,168,156],[204,204,200],[166,176,186],[186,158,140],[150,160,170],[212,206,194]],float)
out=[]
def add(p,s,rgb,yaw=None,fade=None):  # fade 0..1 a splat or a building: the city thins out over its last 900 m
    # yaw None: flat, world aligned. else an upright sheet facing the direction yaw; s = across, thickness, up
    n=len(p);q=np.zeros((n,4),'f4')
    if yaw is None: q[:,0]=1
    else: a=(yaw+np.pi/2)/2;q[:,0]=np.cos(a);q[:,3]=np.sin(a)
    p=np.asarray(p,'f4').copy();d=np.hypot(p[:,0],p[:,1]);w=(d<R_OUT) if fade is None else d+fade*900<R_OUT
    p[:,2]-=ground(p[:,0],p[:,1]);out.append((p[w],np.broadcast_to(np.asarray(s,'f4'),(n,3))[w].copy(),np.clip(rgb,0,255)[w].astype('u1'),q[w]))
for r in rings:
    if r['i']==1: cut=len(out)
    i,h,c,N,G,H,s=[r[a] for a in('i','h','c','N','G','H','s')];inner=Z[i-1][0] if i else 0
    yy,xx=np.mgrid[0:N,0:N];X=(xx+.5)*c-h;Y=(yy+.5)*c-h;keep=(np.maximum(abs(X),abs(Y))>=inner)&(np.hypot(X,Y)<R_OUT+c)
    def cells(img): # photo averaged to the grid, row 0 = south
        m=len(img)//N;return img[:N*m,:N*m].reshape(N,m,N,m,3).mean((1,3))[::-1] if m>1 else np.asarray(img,float)[::-1]
    O=tone(cells(r['O']));V=r['V'] if len(r['V'])>=N else np.asarray(Image.fromarray(r['V']).resize((N,N)));V=natural(cells(V));Vb=np.stack([ndi.uniform_filter(V[...,a],3) for a in range(3)],-1)
    ex=(2*Vb[...,1]-Vb[...,0]-Vb[...,2]);grass=np.clip((ex-5)/18,0,1)*(~s);lo=O.mean(-1);lv=Vb.mean(-1)+1
    green=Vb*(.45+.55*np.clip(lo/ndi.uniform_filter(lo,31),.4,1.5))[...,None];col=O*(1-.75*grass[...,None])+green*.75*grass[...,None]
    lab,nl=ndi.label(s);idx=np.arange(nl+1);area=ndi.sum(s,lab,idx)*c*c;hgt=ndi.maximum(H-G,lab,idx);kind=np.where(hgt>45,2,np.where((area<420)&(hgt<12),1,0));ch=rnd.integers(0,1000,nl+1)
    BC=np.where((kind==2)[:,None],tall[ch%len(tall)],np.where((kind==1)[:,None],house[ch%len(house)],low[ch%len(low)]))+rnd.normal(0,6,(nl+1,1));GS=np.where(kind==2,.45+.3*(ch%7)/7,np.where(kind==1,.18,.3));GT=np.array([88,104,120.])+rnd.normal(0,8,(nl+1,1))+np.zeros((nl+1,3))
    own=lab.copy()
    if i<2:
        for n,pts in poly.items():
            im=Image.new('1',(N,N));ImageDraw.Draw(im).polygon([((a+h)/c,(b+h)/c) for a,b in pts],fill=1);m=ndi.binary_dilation(np.asarray(im),iterations=2 if i==0 else 1)&s&(H-G>12)
            if not m.any(): continue
            own[m]=len(BC);BC=np.vstack([BC,T[n][0]]);GS=np.append(GS,T[n][1]);GT=np.vstack([GT,T[n][2]]);kind=np.append(kind,2)
            
    nr=r['new'];col[nr]=col[nr]*.25+np.array([176,174,170])*.75
    # merge flat, even-coloured blocks: fewer splats where nothing happens
    done=~(keep&s);lf=rnd.random(nl+1)
    for m in((4,2),(8,4,2),(8,4,2))[i]:
        n=N//m;b=lambda a:a[:n*m,:n*m].reshape(n,m,n,m)
        hr=b(H).max((1,3))-b(H).min((1,3));cs=col[:n*m,:n*m].reshape(n,m,n,m,3);cd=cs.std((1,3)).mean(-1);ok=b(s).all((1,3))&(hr<(.35*m*c**.5 if m<8 else 2.2))&(cd<((0,0,12,0,8.5,0,0,0,0) if i==0 else (0,0,24,0,17,0,0,0,11) if i==1 else (0,0,50,0,30,0,0,0,17))[m])&~b(done).any((1,3))
        a=np.argwhere(ok);px=(a[:,1]+.5)*m*c-h;py=(a[:,0]+.5)*m*c-h;add(np.c_[px,py,b(H).mean((1,3))[ok]],(c*m*.58,c*m*.58,.06*m),cs.mean((1,3))[ok],None,lf[lab[(a[:,0]*m),(a[:,1]*m)]])
        done|=np.pad(np.kron(ok,np.ones((m,m),bool)),((0,N-n*m),(0,N-n*m)))
    w=~done;add(np.c_[X[w],Y[w],H[w]],(c*.58,c*.58,.06),col[w],None,lf[lab[w]]);flat=sum(len(o[0]) for o in out)
    # walls. direction from the smoothed height step, squared up to each building's own main direction
    Hs=ndi.gaussian_filter(H,1.3);gy,gx=np.gradient(Hs,c);E=[]
    for dy,dx in((0,1),(1,0)):
        A=H[:N-dy,:N-dx];B=H[dy:,dx:];sA=s[:N-dy,:N-dx];sB=s[dy:,dx:];a=np.argwhere((abs(A-B)>(1.8,2.2,3.0)[i])&(sA|sB)&keep[:N-dy,:N-dx])
        y0,x0=a[:,0],a[:,1];y1,x1=y0+dy,x0+dx;up=H[y0,x0]>H[y1,x1];E.append(np.c_[(x0+x1)/2+.5,(y0+y1)/2+.5,np.minimum(H[y0,x0],H[y1,x1]),np.maximum(H[y0,x0],H[y1,x1]),np.where(up,y0,y1),np.where(up,x0,x1),(gx[y0,x0]+gx[y1,x1])/2,(gy[y0,x0]+gy[y1,x1])/2,(Hs[y0,x0]+Hs[y1,x1])/2])
    E=np.vstack(E);oy=np.where(E[:,4]+.5==E[:,1],E[:,4],2*E[:,1]-1-E[:,4]).astype(int);ox=(2*E[:,0]-1-E[:,5]).astype(int);oy=(2*E[:,1]-1-E[:,4]).astype(int);E[:,2]-=2.5*(~s[oy.clip(0,N-1),ox.clip(0,N-1)]);o=own[E[:,4].astype(int),E[:,5].astype(int)];gm=np.hypot(E[:,6],E[:,7])+1e-6;yaw=np.arctan2(-E[:,7],-E[:,6]);wt=E[:,3]-E[:,2]
    n=len(BC);main=np.arctan2(np.bincount(o,np.sin(4*yaw)*wt,n),np.bincount(o,np.cos(4*yaw)*wt,n))/4;dv=(yaw-main[o]+np.pi/4)%(np.pi/2)-np.pi/4;sn=abs(dv)<np.radians(28);yaw=np.where(sn,yaw-dv,yaw)
    sh=np.clip(((E[:,2]+E[:,3])/2-E[:,8])/gm,-.7*c,.7*c);X0=E[:,0]*c-h+sh*E[:,6]/gm;Y0=E[:,1]*c-h+sh*E[:,7]/gm
    row=(1.9,3.8,5.5)[i];j0=np.floor(E[:,2]/row);cnt=(np.floor((E[:,3]-.05)/row)-j0+1).astype(int);rep=np.repeat(np.arange(len(E)),cnt);st=np.concatenate([[0],np.cumsum(cnt)[:-1]]);j=j0[rep]+np.arange(cnt.sum())-np.repeat(st,cnt)
    za=np.maximum(j*row,E[rep,2]);zb=np.minimum((j+1)*row,E[rep,3]);dz=np.maximum(zb-za,.5);z=(za+zb)/2;x,y,ya,oo=X0[rep],Y0[rep],yaw[rep],o[rep];nx,ny=np.cos(ya),np.sin(ya);ab=z-G[E[rep,4].astype(int),E[rep,5].astype(int)]
    fl=np.floor(j*row/3.8).astype(int);u=-x*ny+y*nx;hsh=lambda a,b:np.modf(np.abs(np.sin(a*12.9898+b*78.233+oo*37.719)*43758.5453))[0]
    if i==0: glass=(j%2==1)&(((u/1.1).astype(int)%3!=0)|(GS[oo]>.55));fr=np.where(glass,np.clip(GS[oo]*1.9,.55,.95),np.clip((GS[oo]-.5)*1.6,0,.6))
    elif i==1: fr=np.clip(GS[oo]+.12*np.where(((u/4).astype(int)%2)==0,1,-1),0,.9)
    else: fr=GS[oo]*.9
    sd=np.maximum(0,nx*SUN[0]+ny*SUN[1]);far=abs(x)+abs(y)>1e9;vis=np.zeros(len(x),bool);w=sd>.02;vis[w]=lit(x[w]+nx[w]*1.6*c,y[w]+ny[w]*1.6*c,z[w],SUN,3.*c**.5,26);L=sd*vis
    ao=.72+.28*(1-np.exp(-np.maximum(ab,0)/9));wall=BC[oo]*(np.array([.60,.63,.70])+L[:,None]*np.array([.62,.55,.44]))
    # glass mirrors what is opposite: dark streets low down, sky higher up; each pane a little different
    sky=np.clip(ab/110,0,1)[:,None];gl=GT[oo]*(.60+.22*sky)+np.array([142,160,178])*(.08+.24*sky)+L[:,None]*np.array([26,22,14]);gl=gl*(.84+.32*hsh(fl,(u/3.3).astype(int)))[:,None]
    rgb=(wall*(1-fr[:,None])+gl*fr[:,None])*ao[:,None];add(np.c_[x,y,z],np.c_[np.full(len(x),c*.52),np.full(len(x),.05),dz*.5],rgb,ya,lf[lab[E[rep,4].astype(int),E[rep,5].astype(int)]]);walls=len(x)
    # trees: colour from the summer photo, darker inside and on the shaded side
    v0=(1.5,2.5,5.)[i];v=(1.5,3.75,8.)[i];r['veg']=np.unique(np.floor((r['veg']+.5)*v0/v).astype('i2'),axis=0) if i else r['veg'];q=r['veg'].astype(float);P=(q+.5)*v;w=(np.maximum(abs(P[:,0]),abs(P[:,1]))>=inner)&(abs(P[:,:2]).max(1)<h);P=P[w];q=r['veg'][w].astype(int);jy=((P[:,1]+h)/c).astype(int).clip(0,N-1);jx=((P[:,0]+h)/c).astype(int).clip(0,N-1);hh=P[:,2]-G[jy,jx];w=(hh>2)&(hh<45)&~s[jy,jx];P,q,hh,jy,jx=P[w],q[w],hh[w],jy[w],jx[w]
    M=int(h/v)+2;top=np.full((2*M+2,2*M+2),-9999);np.maximum.at(top,(q[:,1]+M,q[:,0]+M),q[:,2]);a,b=q[:,1]+M,q[:,0]+M;tp=top[a,b];nb=np.minimum.reduce([top[a+1,b],top[a-1,b],top[a,b+1],top[a,b-1]])
    w=(q[:,2]==tp)|((q[:,2]>nb)&(q[:,2]>=tp-(2,0,0)[i]));P,hh,jy,jx,dp=P[w],hh[w],jy[w],jx[w],(tp-q[:,2])[w]
    tc=Vb[jy,jx];e=np.clip((2*tc[:,1]-tc[:,0]-tc[:,2])/20,0,1)[:,None];tc=tc*(.35+.65*e)*1.12+np.array([62,78,48])*(.65*(1-e));tc=tc*(1.12-.17*dp[:,None])*rnd.normal(1,.09,(len(tc),1));tl=tc.mean(1,keepdims=True);tc=tl+(tc-tl)*.78+np.array([7,3,-1]);P=P+rnd.uniform(-.25,.25,P.shape)*v
    sz=v*.56*rnd.uniform(.85,1.2,(len(P),1));add(P,sz*np.array([1,1,.8]),tc,None,rnd.random(len(P))**1.0*2.2);print('ring',i,'flat',flat,'walls',walls,'trees',len(P),'buildings',nl,flush=True)
FILES=[]
def spz(name,parts):
    p,s,cl,q=[np.concatenate([o[a] for o in parts]) for a in range(4)];n=len(p);o=np.lexsort((p[:,0]//4,p[:,1]//25,p[:,0]//25));p,s,cl,q=p[o],s[o],cl[o],q[o]
    fb=5;I=np.round(p*(1<<fb)).astype('<i4');pos=I.view('u1').reshape(n,3,4)[:,:,:3].tobytes()
    cb=np.clip(((cl//3*3/255.-.5)/.28209479*.15+.5)*255,0,255).round().astype('u1');sb=np.clip((np.log(s)+10)*8,0,127).round().astype('u1')*2;qb=np.clip(np.round((q[:,1:]*np.where(q[:,:1]<0,-1,1)*127.5+127.5)/2)*2,0,255).astype('u1')
    d=gzip.compress(struct.pack('<IIIBBBB',0x5053474e,2,n,0,fb,0,0)+pos+bytes([250])*n+cb.tobytes()+sb.tobytes()+qb.tobytes(),9);name=f'{name}-{hashlib.sha256(d).hexdigest()[:10]}.spz';open('pg/'+name,'wb').write(d);FILES.append(name)   # content-named: the browser keeps it for good;print(name,n,len(d)/1e6,'MB')
spz('charlotte-core',out[:cut]);spz('charlotte-outer',out[cut:])
lat0,lon0=None,None
from pyproj import Transformer as TT
lon0,lat0=TT.from_crs(3857,4326,always_xy=True).transform(cx,cy)
json.dump(dict(id='charlotte',lon=round(lon0,7),lat=round(lat0,7),radius_m=R_OUT,ground=dict(n=DN,cell_m=DC,dm=[int(v) for v in np.round(D*10).ravel()]),files=FILES),open('pg/charlotte.json','w'),separators=(',',':'))
