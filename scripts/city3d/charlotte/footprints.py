import json,urllib.request,urllib.parse,time,concurrent.futures as cf
L='https://meckgis.mecklenburgcountync.gov/server/rest/services/BuildingFootprints/FeatureServer/0/query'
def g(**p):
    for t in range(6):
        try:
            d=json.loads(urllib.request.urlopen(urllib.request.Request(L+'?'+urllib.parse.urlencode(p),headers={'User-Agent':'city-splats/1.0'}),timeout=90).read())
            if 'error' in d: raise RuntimeError(d['error'])
            return d
        except Exception as e: err=e;time.sleep(2+3*t)
    raise err
e=dict(geometry='-80.975,35.15,-80.78,35.275',geometryType='esriGeometryEnvelope',inSR=4326,where='1=1',f='json')
ids=sorted(g(returnIdsOnly='true',**e)['objectIds']);print(len(ids),flush=True);n=1000
def page(k): return g(where=f'objectid>={ids[k]} and objectid<={ids[min(k+n,len(ids))-1]}',geometry=e['geometry'],geometryType=e['geometryType'],inSR=4326,outSR=4326,geometryPrecision=7,outFields='objectid,layer,last_edited_date,sourceyear',f='json')['features']
out=[]
with cf.ThreadPoolExecutor(3) as ex:
    for r in ex.map(page,range(0,len(ids),n)): out+=r
json.dump(out,open('foot_raw.json','w'));import collections;print(len(out),collections.Counter(x['attributes']['layer'] for x in out).most_common(12))
