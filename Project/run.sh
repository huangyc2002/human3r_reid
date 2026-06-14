#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

# =============================================================



# IMAGE_PATH="/data/dataset/chenghaotong/ORID/DeepSportRadar"
IMAGE_PATH="/data/dataset/chenghaotong/ORID/msmt17/train/0000/"



OUTPUT_DIR="${2:-$PROJECT_DIR/_FEATURES}"



# =============================================================

MODEL_PATH="${MODEL_PATH:-$PROJECT_DIR/_MODEL/model_best.pth.tar}"
python "$PROJECT_DIR/infer.py" \
  --image "$IMAGE_PATH" \
  --output "$OUTPUT_DIR" \
  --model "$MODEL_PATH"
echo "Finished."

