import json,urllib.request,urllib.parse,io,os,math,time,concurrent.futures as cf
from PIL import Image
A=json.load(open('area.json'));W,S,E,N=A['bbox'];os.makedirs('ph',exist_ok=True);n=2**15;R=20037508.342789244
tx=lambda lo:int((lo+180)/360*n);ty=lambda la:int((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n)
def get(a):
    x,y=a;p=f'ph/roof_{x}_{y}.jpg'
    if os.path.exists(p): return
    w=2*R/n;bb=(-R+x*w,R-(y+1)*w,-R+(x+1)*w,R-y*w);q=urllib.parse.urlencode(dict(bbox=','.join(map(str,bb)),bboxSR=3857,imageSR=3857,size='2048,2048',format='jpgpng',f='image'))
    for t in range(5):
        try: Image.open(io.BytesIO(urllib.request.urlopen('https://services.nconemap.gov/secure/rest/services/Imagery/Orthoimagery_2020_2023/ImageServer/exportImage?'+q,timeout=90).read())).convert('RGB').save(p,quality=93);return
        except Exception as e: err=e;time.sleep(2+t)
    print('missing',a,err,flush=True)
J=[(x,y) for x in range(tx(W),tx(E)+1) for y in range(ty(N),ty(S)+1)];print(len(J),'tiles',flush=True)
with cf.ThreadPoolExecutor(4) as ex: list(ex.map(get,J))
print('photos done',len(os.listdir('ph')))
