#!/bin/sh
# Rebuild The Endless Towers, version 3 (silent): sh build.sh   (needs ffmpeg and python3 with venv; about 6 minutes)
# Earlier versions: film_v1.py + mix_v1.py (music), film_v2.py + mix_v2.py (natural sounds).
set -e
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; mkdir -p plates stills out/seg
[ -d out/env ] || { python3 -m venv out/env; out/env/bin/pip -q install opencv-python-headless numpy scipy pillow onnx onnxruntime; }
PY=out/env/bin/python
if [ ! -f plates/towers4x.png ]; then
  [ -f out/x4v3.pth ] || curl -fsSL -o out/x4v3.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
  $PY upscale.py out/x4v3.pth samples/1-endless-towers.png plates/towers4x.png
fi
[ -f plates/layers.npz ] || $PY layers.py
seq 0 7 | xargs -P4 -I{} sh -c "$PY film.py video out/seg/{}.mp4 \$(({}*45)) \$(({}*45+45))"
: > out/seg/l.txt; for i in 0 1 2 3 4 5 6 7; do echo "file '$i.mp4'" >> out/seg/l.txt; done
ffmpeg -v error -y -f concat -i out/seg/l.txt -an -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart the-endless-towers-v3.mp4
