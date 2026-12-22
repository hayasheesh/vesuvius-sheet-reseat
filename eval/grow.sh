#!/bin/bash
# current release (adbc99a). host side: grow.sh <region> <tag> <seeds.json> <parallel> [extra params json] ; RNG=<rng seed>
set -uo pipefail
W=${ROOT:-$PWD}; R=$1 T=$2 SJ=$3 PAR=$4 EX=${5:-"{}"}; IMG=ghcr.io/scrollprize/villa/volume-cartographer:edge
V=$W/data/views/$R.zarr; NG=$W/runs/ngrids_adbc99a/$R; O=$W/runs/$T/$R; C=$W/runs/cache_adbc99a/$R; mkdir -p $NG $O/patches $O/logs $C
python3 - $SJ $O "$EX" <<'P'
import json,sys
s=json.load(open(sys.argv[1])); z0,z1=s['z_range']; O=sys.argv[2]
p={"mode":"seed","step_size":20,"min_area_cm":0.0,"generations":200,"thread_limit":1,"cache_root":"/cache","normal_grid_path":"/ngrid","z_min":128,"z_max":z1-z0-128,"voxelsize":s["voxel_um"]}; p.update(json.loads(sys.argv[3]))
json.dump(p,open(O+'/params.json','w')); open(O+'/seeds.txt','w').writelines(f"{i} {x} {y} {z-z0}\n" for i,(x,y,z) in enumerate(s['seeds_xyz']))
P
[ -n "${ONLY:-}" ] && { head -$ONLY $O/seeds.txt > $O/s && mv $O/s $O/seeds.txt; }
D="docker run --rm --network none --user $(id -u):$(id -g) -e HOME=/tmp --memory 24g --cpus 16 --cpu-shares 128 --ulimit nofile=200000:200000 -v $V:/view.zarr:ro -v $W/vc3d_appimage/squashfs-root:/app:ro"
if [ ! -f $NG/.complete ]; then echo "ngrid start $(date +%T)"; $D -v $NG:/ngrid --entrypoint bash $IMG -c '/app/AppRun vc_gen_normalgrids -i /view.zarr -o /ngrid --io-threads 16 --preview-every 0 2>&1 | tail -5' && touch $NG/.complete; echo "ngrid done $(date +%T) $(du -sh $NG | cut -f1)"; fi
echo "grow start $R $T $(date +%T)"
$D -e RNG=${RNG:-0} -e OMP_NUM_THREADS=${OMP:-2} -v $NG:/ngrid:ro -v $O:/out -v $C:/cache --entrypoint bash $IMG -c '
run_one(){ i=$1; [ -f /out/logs/seed_$i.done ] && return; s=$(date +%s); mkdir -p /out/patches/seed_$i
timeout 1800 /app/AppRun vc_grow_seg_from_seed -v /view.zarr -t /out/patches/seed_$i -p /out/params.json -s $2 $3 $4 --rng-seed $RNG --segment-name seed_$i > /out/logs/seed_$i.log 2>&1; echo "$? $(( $(date +%s)-s ))" > /out/logs/seed_$i.done; }
export -f run_one; xargs -P '$PAR' -L 1 bash -c "run_one \$0 \$1 \$2 \$3" < /out/seeds.txt'
echo "GROWDONE $R $T $(date +%T) patches $(find $O/patches -name x.tif | wc -l)"; cat $O/logs/*.done | sort | uniq -c | sort -rn | head -5
