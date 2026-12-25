import json,urllib.request,urllib.parse,io,numpy as np,time,concurrent.futures as cf
from PIL import Image
C=json.load(open('c.json'));cx,cy,k,Z=C['cx'],C['cy'],C['k'],C['Z'];U='https://services.nconemap.gov/secure/rest/services/Imagery/Orthoimagery_2020_2023/ImageServer/exportImage?'
def f(a):
    i,ix,iy=a;h,_,px=Z[i];w=h/2;x0=-h+ix*w;y1=h-iy*w;s=round(w/px)
    q=urllib.parse.urlencode(dict(bbox=f'{cx+x0*k},{cy+(y1-w)*k},{cx+(x0+w)*k},{cy+y1*k}',bboxSR=3857,imageSR=3857,size=f'{s},{s}',format='jpgpng',f='image'))
    for t in range(4):
        try: return i,ix*s,iy*s,Image.open(io.BytesIO(urllib.request.urlopen(U+q,timeout=90).read())).convert('RGB'),4*s
        except Exception as e: err=e;time.sleep(2)
    raise err
M={}
with cf.ThreadPoolExecutor(4) as ex:
    for i,x,y,im,t in ex.map(f,[(i,a,b) for i in range(3) for a in range(4) for b in range(4)]): M.setdefault(i,Image.new('RGB',(t,t))).paste(im,(x,y))
for i,m in M.items(): m.save(f'nd{i}.png',compress_level=1);print(i,m.size,np.asarray(m)[::9,::9].mean((0,1)))
M[0].crop((2000,2000,4400,4400)).resize((900,900)).save('ndc.jpg')
