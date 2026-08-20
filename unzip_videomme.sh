#!/bin/bash
set -euo pipefail

DATA_DIR="/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME"
OUT_DIR="${1:-$DATA_DIR}"

mkdir -p "$OUT_DIR"

zipfile="$DATA_DIR/videos_chunked_01.zip"
echo "Unzipping $zipfile ..."
unzip -n -q "$zipfile" -d "$OUT_DIR"

echo "Done. Extracted to $OUT_DIR"
