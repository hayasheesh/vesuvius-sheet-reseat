"""Same seeds, same ground-truth nodes, inside the 192^3 cube around the seed: the surface the official code extracts from v3, the traced patch, and its split."""
import sys,os,json,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.dirname(H),H]
R,url=sys.argv[1:3]; W=os.environ.get('ROOT','.'); import evaluate as ev; from sheet_split import *
from vesuvius.neural_tracing.winding_models.atlas_surface.tiled_stitch import extract_cube_sheet_surfaces
S=json.load(open(f'{W}/runs/seeds_{R}.json')); G=np.load(f'{W}/runs/seeds_{R}_gt.npz'); X,N,I=G['X'],G['N'],G['I']; Z0=S['z_range'][0]; ct=CT(url,f'{W}/data/ct/{R.split("_")[0]}'); m=load_model(f'{W}/models/winding_surface_model_v3.pt'); out=[]; area=[]; pa=[]; ra=[]
PJ=json.load(open(f'{W}/runs/split/{R}/pieces.json'))
def tri(P,n,v): return ev.status(P,n,v)[0]
with ThreadPoolExecutor(8) as e: cubes=list(e.map(lambda s:ct.read((np.array(s)-96)[::-1]),S['seeds_xyz']))
for k,sd in enumerate(S['seeds_xyz']):
    sd=np.array(sd); lo=sd-96; c=np.flatnonzero((I==S['gt_patch'][k])&((X-lo>=8)&(X-lo<184)).all(1))
    if len(c)<200: continue
    if not os.path.exists(f'{W}/runs/split/{R}/seed_{k}/winding_offset.tif'): continue
    cube=cubes[k]
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.bfloat16): o=m(torch.from_numpy(cube).cuda()[None,None])
    phi=o['phi_192'].float()[0,0].cpu().numpy(); band=o['band'].float().sigmoid()[0,0].cpu().numpy()
    F=extract_cube_sheet_surfaces(phi,band_p_np=band,fg_mask_np=cube>0,origin_zyx=tuple(int(i) for i in lo[::-1]),grid_step=2,min_band_mean=.25)
    row={}; best=None
    for s in F:
        p=np.asarray(s['xyz'],np.float32); v=np.asarray(s['mask']).astype(bool); q=p[v]
        if len(q)<20: continue
        d=np.linalg.norm(q-sd,axis=1).min()
        if best is None or d<best[0]: best=(d,q,p,v)
    if best is None: row['model']=np.full(len(c),-1)
    else: row['model']=tri(best[1],X[c],N[c]); area.append(cell_area(best[2],best[3]).sum())
    t=ev.load(f'{W}/runs/new/{R}/patches/seed_{k}',Z0); off=tifffile.imread(f'{W}/runs/split/{R}/seed_{k}/winding_offset.tif'); row['traced']=tri(ev.dense(*t),X[c],N[c])
    for tol in(.2,.3):
        v=t[1]&(np.abs(np.nan_to_num(off,nan=9))<tol); D=ev.dense(np.where(v[...,None],t[0],0),v) if v.sum()>8 else np.zeros((0,3)); row[f'split{tol}']=tri(D,X[c],N[c]) if len(D)>8 else np.full(len(c),-1)
    f=Path(f'{W}/runs/split/{R}/seed_{k}/seed_{k}_reseated'); r=ev.load(f,Z0) if f.exists() else None; row['reseated']=tri(ev.dense(*r),X[c],N[c]) if r else np.full(len(c),-1); ra.append(cell_area(*r).sum() if r else 0)
    out.append({a:[(b==0).sum(),(b==1).sum(),(b==2).sum(),len(c)] for a,b in row.items()}); a_=[x['area_vx2'] for x in PJ if x['patch']==f'seed_{k}']; pa.append(max(a_) if a_ else 0)
print(R,'seeds',len(out)); res={}
for a in out[0]:
    z=np.array([o[a] for o in out],float).sum(0); res[a]=dict(wrong=round(100*z[1]/max(1,z[0]+z[1]),1),covered=round(100*z[0]/z[3],1)); print(f'  {a:9s} wrong sheet {res[a]["wrong"]:5.1f}%   ground truth covered within 3 vx {res[a]["covered"]:5.1f}%')
res['model_area']=float(np.median(area)); res['largest_piece_area']=float(np.median(pa)); res['reseated_area']=float(np.median(ra)); print('  reseated patch median area %.0f, %.1f x a model cube surface'%(res['reseated_area'],res['reseated_area']/res['model_area'])); print('  median area of one surface, voxel^2: model cube %.0f   largest piece of a split patch %.0f   ratio %.1f'%(res['model_area'],res['largest_piece_area'],res['largest_piece_area']/res['model_area'])); json.dump(res,open(f'{W}/runs/result/model_{R}.json','w'))
