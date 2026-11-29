#!/usr/bin/env bash
# Toys4K textured GLB -> 256 PBR O-Voxel, 16 workers split over GPU 4/5.
set -euo pipefail

REPO=${REPO:-/mnt/cephfs/home/diedong/code/PBR}
PYTHON_BIN=${PYTHON_BIN:-/mnt/cephfs/home/diedong/miniconda3/envs/gpainter/bin/python}
BLENDER_PATH=${BLENDER_PATH:-/mnt/cephfs/home/diedong/tools/blender-4.5.1-linux-x64/blender}
OUT=${OUT:-/mnt/cephfs/home/diedong/data/toys4k_ovoxel_256}
WORLD_SIZE=${WORLD_SIZE:-16}
RESOLUTION=${RESOLUTION:-256}
GPUS=${GPUS:-"4 5"}

LOG_DIR="$OUT/logs"
mkdir -p "$LOG_DIR"
: > "$LOG_DIR/pids.txt"

read -ra gpu_arr <<< "$GPUS"
cd "$REPO/data_prep"
for rank in $(seq 0 $((WORLD_SIZE - 1))); do
    gpu=${gpu_arr[$((rank % ${#gpu_arr[@]}))]}
    log_path="$LOG_DIR/rank_${rank}.log"
    echo "Launching rank $rank/$WORLD_SIZE on CUDA $gpu -> $log_path"
    CUDA_VISIBLE_DEVICES="$gpu" BLENDER_PATH="$BLENDER_PATH" nohup "$PYTHON_BIN" \
        encode_toys4k_ovoxel_256.py \
        --out "$OUT" \
        --resolution "$RESOLUTION" \
        --rank "$rank" \
        --world_size "$WORLD_SIZE" \
        > "$log_path" 2>&1 &
    echo "$! rank_${rank} gpu_${gpu}" >> "$LOG_DIR/pids.txt"
done

echo "Launched $WORLD_SIZE ranks. PID file: $LOG_DIR/pids.txt"