#!/bin/bash
# Toys4K textured subset (1684): img-cond renders, 8 views x 512, transparent RGBA, -z up.
# CPU-only Cycles; 16 ranks x 1 Blender x 12 fixed threads = 192 cores (no oversubscription).
set -u
ROOT=/mnt/cephfs/home/diedong/data/toys4k_ovoxel_256
PY=/mnt/cephfs/home/diedong/miniconda3/envs/gpainter/bin/python
BLENDER=/mnt/cephfs/home/diedong/tools/blender-4.5.1-linux-x64/blender
WORLD_SIZE=16
THREADS=12
mkdir -p "$ROOT/logs_cond"
cd /mnt/cephfs/home/diedong/code/PBR/data_prep || exit 1
for rank in $(seq 0 $((WORLD_SIZE - 1))); do
  CUDA_VISIBLE_DEVICES="" nohup "$PY" -m toolkits.render_cond \
    --root "$ROOT" \
    --instances "$ROOT/cond_instances_textured.txt" \
    --num_cond_views 8 --cond_resolution 512 \
    --up_axis=-z --transparent \
    --render_threads "$THREADS" \
    --rank "$rank" --world_size "$WORLD_SIZE" \
    --max_workers 1 --timeout 1200 \
    --blender_path "$BLENDER" \
    > "$ROOT/logs_cond/rank_$(printf '%02d' "$rank").log" 2>&1 &
done
wait
echo "all ranks finished"