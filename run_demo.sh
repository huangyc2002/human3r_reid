#!/usr/bin/env bash
set -euo pipefail
DEFAULT_SEQ_PATH="/data/ckpt/huangyuchen/Human3R/examples/GoodMornin1.mp4"
SEQ_PATH="${1:-$DEFAULT_SEQ_PATH}"
START_TIME=""
END_TIME=""
CONCAT_MODE=0
FFMPEG_BIN=""
FFPROBE_BIN=""

find_video_tools() {
  FFMPEG_BIN="$(command -v ffmpeg || true)"
  FFPROBE_BIN="$(command -v ffprobe || true)"
  if [[ -z "$FFMPEG_BIN" && -x /usr/bin/ffmpeg ]]; then
    FFMPEG_BIN="/usr/bin/ffmpeg"
  fi
  if [[ -z "$FFPROBE_BIN" && -x /usr/bin/ffprobe ]]; then
    FFPROBE_BIN="/usr/bin/ffprobe"
  fi
}

require_video_tools() {
  find_video_tools
  if [[ -z "$FFMPEG_BIN" || -z "$FFPROBE_BIN" ]]; then
    echo "Error: ffmpeg and ffprobe are required." >&2
    exit 1
  fi
}

save_original_clip() {
  local video_path="$1"
  local start_time="$2"
  local end_time="$3"
  local output_path="$4"

  if [[ ! -f "$video_path" ]]; then
    echo "Error: source video not found: $video_path" >&2
    exit 1
  fi

  require_video_tools
  local clip_args=()
  if [[ -n "$start_time" ]]; then
    clip_args+=(-ss "$start_time")
  fi
  if [[ -n "$end_time" ]]; then
    clip_args+=(-to "$end_time")
  fi
  "$FFMPEG_BIN" -hide_banner -loglevel error -y \
    "${clip_args[@]}" -i "$video_path" \
    -c:v libx264 -preset veryfast -crf 18 -c:a aac \
    -pix_fmt yuv420p -movflags +faststart "$output_path"
}

is_video_path() {
  case "${1,,}" in
    *.mp4|*.mov|*.mkv|*.avi|*.webm) return 0 ;;
    *) return 1 ;;
  esac
}

if [[ $# -ge 4 ]]; then
  CONCAT_MODE=1
  VIDEO1="$1"
  START1="$2"
  END1="$3"
  VIDEO2="$4"
  START2="${5:-}"
  END2="${6:-}"
elif [[ $# -ge 2 ]] && is_video_path "$2"; then
  CONCAT_MODE=1
  VIDEO1="$1"
  START1=""
  END1=""
  VIDEO2="$2"
  START2=""
  END2=""
else
  START_TIME="${2:-}"
  END_TIME="${3:-}"
fi

if [[ "$CONCAT_MODE" -eq 1 ]]; then
  VIDEO1_BASENAME="$(basename "$VIDEO1")"
  VIDEO2_BASENAME="$(basename "$VIDEO2")"
  VIDEO_NAME="${VIDEO1_BASENAME%.*}_concat_${VIDEO2_BASENAME%.*}"
else
  VIDEO_BASENAME="$(basename "$SEQ_PATH")"
  VIDEO_NAME="${VIDEO_BASENAME%.*}"
fi

OUTPUT_BASE_DIR="output/${VIDEO_NAME}"
OUTPUT_DIR="$OUTPUT_BASE_DIR"
if [[ -e "$OUTPUT_DIR" ]]; then
  i=1
  while [[ -e "${OUTPUT_BASE_DIR}_${i}" ]]; do
    i=$((i + 1))
  done
  OUTPUT_DIR="${OUTPUT_BASE_DIR}_${i}"
fi
mkdir -p "$OUTPUT_DIR"
echo "Output directory: $OUTPUT_DIR"

if [[ "$CONCAT_MODE" -eq 1 ]]; then
  require_video_tools

  if [[ ! -f "$VIDEO1" ]]; then
    echo "Error: video1 not found: $VIDEO1" >&2
    exit 1
  fi
  if [[ ! -f "$VIDEO2" ]]; then
    echo "Error: video2 not found: $VIDEO2" >&2
    exit 1
  fi

  read -r VIDEO_WIDTH VIDEO_HEIGHT < <(
    "$FFPROBE_BIN" -v error -select_streams v:0 \
      -show_entries stream=width,height -of csv=s=x:p=0 "$VIDEO1" \
      | awk -Fx '{ w=$1; h=$2; if (w % 2) w--; if (h % 2) h--; print w, h; exit }'
  )
  if [[ -z "${VIDEO_WIDTH:-}" || -z "${VIDEO_HEIGHT:-}" ]]; then
    echo "Error: failed to probe video size from: $VIDEO1" >&2
    exit 1
  fi

  INPUT_ARGS=()
  add_input_args() {
    local video_path="$1"
    local start_time="$2"
    local end_time="$3"
    if [[ -n "$start_time" ]]; then
      INPUT_ARGS+=(-ss "$start_time")
    fi
    if [[ -n "$end_time" ]]; then
      INPUT_ARGS+=(-to "$end_time")
    fi
    INPUT_ARGS+=(-i "$video_path")
  }

  add_input_args "$VIDEO1" "$START1" "$END1"
  add_input_args "$VIDEO2" "$START2" "$END2"

  CONCAT_VIDEO_PATH="$OUTPUT_DIR/original_clip.mp4"
  echo "Concatenating videos into: $CONCAT_VIDEO_PATH"
  "$FFMPEG_BIN" -y "${INPUT_ARGS[@]}" \
    -filter_complex "[0:v]setpts=PTS-STARTPTS,scale=${VIDEO_WIDTH}:${VIDEO_HEIGHT},setsar=1[v0];[1:v]setpts=PTS-STARTPTS,scale=${VIDEO_WIDTH}:${VIDEO_HEIGHT},setsar=1[v1];[v0][v1]concat=n=2:v=1:a=0[v]" \
    -map "[v]" -an -c:v libx264 -preset veryfast -crf 18 \
    -pix_fmt yuv420p -movflags +faststart "$CONCAT_VIDEO_PATH"

  SEQ_PATH="$CONCAT_VIDEO_PATH"
  START_TIME=""
  END_TIME=""
  {
    echo "mode=concat"
    echo "source1=$VIDEO1"
    echo "start1=$START1"
    echo "end1=$END1"
    echo "source2=$VIDEO2"
    echo "start2=$START2"
    echo "end2=$END2"
    echo "clip=$CONCAT_VIDEO_PATH"
  } > "$OUTPUT_DIR/original_clip.source.txt"
else
  ORIGINAL_CLIP_PATH="$OUTPUT_DIR/original_clip.mp4"
  echo "Saving original clip into: $ORIGINAL_CLIP_PATH"
  save_original_clip "$SEQ_PATH" "$START_TIME" "$END_TIME" "$ORIGINAL_CLIP_PATH"
  {
    echo "mode=single"
    echo "source=$SEQ_PATH"
    echo "start=$START_TIME"
    echo "end=$END_TIME"
    echo "clip=$ORIGINAL_CLIP_PATH"
  } > "$OUTPUT_DIR/original_clip.source.txt"
  SEQ_PATH="$ORIGINAL_CLIP_PATH"
  START_TIME=""
  END_TIME=""
fi


# python TransNetV2/run.py "$SEQ_PATH" --threshold 0.5

CMD=(
  python demo.py
  --model_path src/human3r_896L.pth
  --size 512
  --seq_path "$SEQ_PATH"
  --subsample 2
  --use_ttt3r
  --vis_threshold 2
  --downsample_factor 1
  --reset_interval 100
  --save
  --render
  --render_video
  --output_dir "$OUTPUT_DIR"
)

if [[ -n "$START_TIME" ]]; then
  CMD+=(--start_time "$START_TIME")
fi
if [[ -n "$END_TIME" ]]; then
  CMD+=(--end_time "$END_TIME")
fi

CUDA_VISIBLE_DEVICES=0 "${CMD[@]}"


# bash run_demo.sh /data/ckpt/huangyuchen/human3r_reid/examples/video1.mp4 00:00:00 00:00:15

# bash run_demo.sh /data/ckpt/huangyuchen/human3r_reid/examples/video2.mp4