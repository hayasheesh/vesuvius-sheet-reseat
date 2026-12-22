"""prep_region.py <scroll>: held-out region = first ~2100 slices (whole mask chunks) above 2/3 Z + 64 (never seen by v3). Fetches the hosted m7 mask of that slab as a z-shifted view."""
import sys,json,glob,os,re,math,time,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
S=sys.argv[1]; W=os.environ.get('ROOT','.'); B='https://vesuvius-challenge-open-data.s3.amazonaws.com/'
def get(u):
    for t in range(6):
        try: return urllib.request.urlopen(u,timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404): return None
        except Exception: pass
        time.sleep(2**t)
    raise RuntimeError(u)
ct=vx=None
for f in sorted(glob.glob(W+'/data/atlas15k/*.parquet')):
    t=pq.read_table(f,columns=['scroll','scan','voxel_um']).to_pydict()
    for s,c,v in zip(*t.values()):
        if s==S: ct,vx=c,round(float(v),3)
    if ct: break
Z=json.loads(get(ct+'/.zarray'))['shape'][0]; tag=ct.split('/volumes/')[1].split('-')[0]
m=B+f'{S}/representations/predictions/surfaces/{tag}-surface-20260413222639-surface-m7-L0-th0.2.zarr'; a=json.loads(get(m+'/0/.zarray')); c=a['chunks']; assert a['zarr_format']==2; z0=math.ceil((2*Z//3+64)/c[0])*c[0]; z1=z0+round(2100/c[0])*c[0]; R=f'{S}_z{z0:05d}'; sep=a.get('dimension_separator','.'); out=f'{W}/data/views/{R}.zarr'; os.makedirs(out+'/0',exist_ok=True)
ks=[(z,y,x) for z in range(z0//c[0],z1//c[0]) for y in range(math.ceil(a['shape'][1]/c[1])) for x in range(math.ceil(a['shape'][2]/c[2]))]
def one(k):
    d=f'{out}/0/{k[0]-z0//c[0]}.{k[1]}.{k[2]}'
    if os.path.exists(d): return os.path.getsize(d)
    b=get(m+'/0/'+sep.join(map(str,k)))
    if not b: return 0
    open(d+'.t','wb').write(b); os.replace(d+'.t',d); return len(b)
with ThreadPoolExecutor(32) as e: n=list(e.map(one,ks))
a['shape'][0]=z1-z0; a['dimension_separator']='.'; json.dump(a,open(out+'/0/.zarray','w')); json.dump({'zarr_format':2},open(out+'/.zgroup','w'))
json.dump({"multiscales":[{"version":"0.4","axes":[{"name":x,"type":"space"} for x in 'zyx'],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1.0,1.0,1.0]}]}]}]},open(out+'/.zattrs','w'))
json.dump(dict(region=R,scroll=S,ct=ct,voxel_um=vx,z0=z0,z1=z1,Z=Z,mask=m),open(f'{W}/runs/region_{S}.json','w')); print('PREP',R,'Z',Z,'chunks',sum(x>0 for x in n),'%.2f GB'%(sum(n)/1e9))
