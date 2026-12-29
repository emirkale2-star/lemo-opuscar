#!/bin/sh
# Rebuild The Last Light: sh build.sh [60|20]   (needs ffmpeg 7+, the library's .venv, and python3 with venv; about 10 minutes)
set -e
cd "$(dirname "$0")"; LIB="${LIB:-$(cd ../.. && pwd)}"; export LIB OMP_NUM_THREADS=1; PY="$LIB/.venv/bin/python"; V="${1:-60}"
case "$V" in 60) FILM=film60.py; MIX=mix60.py; WAV=out/mix60.wav; OUT=the-last-light-60s.mp4; PARTS=12;; 20) FILM=film.py; MIX=mix.py; WAV=out/mix.wav; OUT=the-last-light.mp4; PARTS=4;; *) echo "usage: sh build.sh [60|20]"; exit 2;; esac
mkdir -p plates out/seg
# 1. upscale the three paintings 4x (Real-ESRGAN general x4v3, through onnxruntime)
if [ ! -f plates/lake_empty4x.png ]; then
  [ -d out/upenv ] || { python3 -m venv out/upenv; out/upenv/bin/pip -q install onnx onnxruntime numpy pillow; }
  [ -f out/x4v3.pth ] || curl -fsSL -o out/x4v3.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
  out/upenv/bin/python upscale.py out/x4v3.pth samples/1-frozen-lake.png plates/lake4x.png samples/2-cold-hearth.png plates/hall4x.png samples/3-wolf-bridge.png plates/bridge4x.png
  "$PY" empty_lake.py
fi
# 2. sound, 3. picture (4 at a time), 4. film
"$PY" "$MIX"
seq 0 $((PARTS-1)) | xargs -P4 -I{} sh -c "$PY $FILM video out/seg/{}.mp4 \$(({}*120)) \$(({}*120+120))"
: > out/seg/l.txt; i=0; while [ $i -lt $PARTS ]; do echo "file '$i.mp4'" >> out/seg/l.txt; i=$((i+1)); done
ffmpeg -v error -y -f concat -i out/seg/l.txt -c copy out/video.mp4
sh "$LIB/core/render/mux.sh" out/video.mp4 "$WAV" "$OUT" 24 1
