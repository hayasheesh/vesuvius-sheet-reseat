"""Pick seeds on ATLAS ground-truth patches (inside a z range, on the input mask, with a neighbouring sheet also labelled)."""
import sys,json,glob,numpy as np,pyarrow.parquet as pq,zarr,os
from scipy.spatial import cKDTree
from multiprocessing import Pool
S,z0,z1,mask,out,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5],int(sys.argv[6])
VX=float(sys.argv[7]); ZO=int(sys.argv[8]) if len(sys.argv)>8 else 0   # voxel size; z of the mask's first slice
def load(f):
    t=pq.ParquetFile(f); o=[]
    for i in range(t.num_row_groups):
        sc=t.read_row_group(i,columns=['scroll']).column(0).to_pylist()
        if S not in sc: continue
        r=t.read_row_group(i,columns=['id','x','y','z'])
        for k,s in enumerate(sc):
            if s==S:
                g=np.stack([np.array(r.column(c)[k].values.flatten().to_numpy(),np.float32).reshape(len(r.column(c)[k]),-1) for c in 'xyz'],-1)
                zz=g[...,2][g[...,0]>=0]
                if len(zz) and zz.max()>z0 and zz.min()<z1: o.append((r.column('id')[k].as_py(),g))
    return o
def normals(g):
    v=g[...,0]>=0; du=np.zeros_like(g); dv=np.zeros_like(g)
    du[1:-1]=g[2:]-g[:-2]; dv[:,1:-1]=g[:,2:]-g[:,:-2]
    ok=v.copy(); ok[1:-1]&=v[2:]&v[:-2]; ok[:,1:-1]&=v[:,2:]&v[:,:-2]; ok[[0,-1]]=0; ok[:,[0,-1]]=0
    n=np.cross(du,dv); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
    return n.astype(np.float32),ok
if __name__=='__main__':
    with Pool(9) as p: P=[q for l in p.map(load,sorted(glob.glob(os.environ.get('ROOT','.')+'/data/atlas15k/*.parquet'))) for q in l]
    X=[];M=[];I=[]
    for i,(n,g) in enumerate(P):
        m,ok=normals(g); X.append(g[ok]);M.append(m[ok]);I.append(np.full(ok.sum(),i,np.int32))
    X=np.concatenate(X);M=np.concatenate(M);I=np.concatenate(I)
    np.savez(out.replace('.json','_gt.npz'),X=X,N=M,I=I,ids=np.array([p[0] for p in P]))
    T=cKDTree(X); A=zarr.open_array(mask+'/0',mode='r'); rng=np.random.default_rng(1); seeds=[];why={'z':0,'gt2':0,'mask':0}
    for i in rng.permutation(len(P)):
        idx=np.flatnonzero(I==i); c=X[idx]; o=np.argsort(np.linalg.norm(c-np.median(c,0),axis=1))[:4000:200]
        for j in idx[o]:
            x=X[j]
            if not z0+256<x[2]<z1-256: why['z']+=1; continue
            L=np.array(T.query_ball_point(x,40)); L=L[I[L]!=i]
            if len(L)==0: why['gt2']+=1; continue
            d=X[L]-x; h=d@M[j]; lat=np.linalg.norm(d-h[:,None]*M[j],axis=1)
            if not ((lat<8)&(np.abs(h)>=5)).any(): why['gt2']+=1; continue
            q=np.rint(x).astype(int); b=A[q[2]-ZO-2:q[2]-ZO+3,q[1]-2:q[1]+3,q[0]-2:q[0]+3]
            w=np.argwhere(b>0)
            if len(w)==0: why['mask']+=1; continue
            k=w[np.argmin(((w-2)**2).sum(1))]; seeds.append(([int(q[0]+k[2]-2),int(q[1]+k[1]-2),int(q[2]+k[0]-2)],int(i))); break
        if len(seeds)>=N: break
    json.dump({'z_range':[z0,z1],'voxel_um':VX,'seeds_xyz':[s for s,_ in seeds],'gt_patch':[i for _,i in seeds]},open(out,'w'))
    print(S,'patches',len(P),'gt nodes',len(X),'seeds',len(seeds),why)
