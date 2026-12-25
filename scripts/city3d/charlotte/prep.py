# County outlines + what OpenStreetMap knows about newer buildings -> foot.json (one common shape for every area)
import json,re,shapely,numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree
num=lambda v:(lambda m:float(m.group(1)) if m else 0.)(re.match(r'\s*(\d+(\.\d+)?)',str(v or '')))
def ok(p): p=p if p.is_valid else shapely.make_valid(p); return p if p.geom_type=='Polygon' else max((g for g in getattr(p,'geoms',[]) if g.geom_type=='Polygon'),key=lambda g:g.area,default=None)
C=[]
for f in json.load(open('foot_raw.json')):
    R=f.get('geometry',{}).get('rings')
    if not R: continue
    outer=[r for r in R if len(r)>3 and sum((b[0]-a[0])*(b[1]+a[1]) for a,b in zip(r,r[1:]))>0];holes=[r for r in R if len(r)>3 and r not in outer]
    for o in outer:
        po=ok(Polygon(o))
        if po is None: continue
        hs=[h for h in holes if po.contains(shapely.Point(h[0]))];p=ok(Polygon(po.exterior.coords,hs)) if hs else po
        if p is not None: C.append((p,f['attributes']))
O=[]
for e in json.load(open('osm.json'))['elements']:
    if len(e.get('geometry',[]))<4: continue
    p=ok(Polygon([(q['lon'],q['lat']) for q in e['geometry']]));t=e['tags'];lv=num(t.get('building:levels'));h=num(t.get('height'))
    if p is None or max(h,lv*3.6)<3: continue
    if h and lv and h/lv>5.8 and not num(t.get('start_date','0')[:4])>=2016: h=lv*3.8     # a height that does not fit its floors
    O.append((p,h or lv*3.6,t.get('name') or '',int(num((t.get('start_date') or '0')[:4]))))
T=STRtree([p for p,_ in C]);hit={};extra=[];nm={}
for k,(p,h,n,y) in enumerate(O):
    best=(0,None);cov=0
    for i in T.query(p):
        a=C[i][0].intersection(p).area;cov+=a
        if a/C[i][0].area>.5 and a>best[0]: best=(a,i)
    if best[1] is not None and best[0]>.4*p.area:
        if best[1] not in hit or O[hit[best[1]]][1]<h: hit[best[1]]=k
    elif cov<.3*p.area and h>=12: extra.append(k)
    if n:  # the name (and so the hand-set colour) goes to whatever outline holds the middle of it, even a merged block
        c=p.representative_point()
        for i in T.query(c):
            if C[i][0].contains(c): nm.setdefault(i,[]).append((h,n))
out=[]
rings=lambda p:[[[round(a,7),round(b,7)] for a,b in r.coords] for r in [p.exterior,*p.interiors]]
for i,(p,a) in enumerate(C):
    o=O[hit[i]] if i in hit else None;out.append(dict(id=f"m{a['objectid']}",r=rings(p),kind='house' if a['layer']=='RESIDENTIAL' else 'work',osm_h=o[1] if o else 0,osm_r=rings(o[0]) if o else None,osm_part=round(C[i][0].intersection(o[0]).area/C[i][0].area,2) if o else 0,name=max(nm[i])[1] if i in nm else (o[2] if o else ''),year=o[3] if o else 0))
for k in extra: p,h,n,y=O[k];out.append(dict(id=f'o{k}',r=rings(p),kind='work',osm_h=h,name=n,year=y,osm_only=True))
json.dump(out,open('foot.json','w'));print(len(out),'buildings',len(hit),'also in OSM',len(extra),'only in OSM',sorted([(O[k][1],O[k][2]) for k in extra],reverse=True)[:12])

# where planes park and roll nothing the scan calls a tree is one
Z=[]
for e in json.load(open('aero.json'))['elements']:
    k=e['tags'].get('aeroway')
    for g in ([e['geometry']] if 'geometry' in e else [m['geometry'] for m in e.get('members',[]) if m.get('role')=='outer' and 'geometry' in m]):
        L=[(q['lon'],q['lat']) for q in g]
        if k in('apron','helipad') and len(L)>3: Z.append(dict(p=L,w=0))
        elif k=='terminal' and len(L)>3 and max(p[1] for p in L)-min(p[1] for p in L)>.0008: Z.append(dict(p=L,w=300))   # gates: 150 m around a big terminal
        elif k in('runway','taxiway') and len(L)>1: Z.append(dict(p=L,w=60 if k=='runway' else 30))
json.dump(Z,open('notrees.json','w'));print(len(Z),'aprons, runways and taxiways')
