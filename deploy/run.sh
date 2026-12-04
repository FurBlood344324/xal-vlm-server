#!/usr/bin/env bash
# Sunucu konteynerini (yeniden) kurar ve başlatır. Docker'ın çalıştığı kabukta (Linux ya da Windows'ta WSL) koş.
#   deploy/run.sh                 # varsayılanlar
#   GPU=1 PORT=8001 deploy/run.sh # başka kart / port
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${IMAGE:-xal-vlm-server:latest}
NAME=${NAME:-xal-vlm-server}
GPU=${GPU:-0}
PORT=${PORT:-8000}
MODELS_VOLUME=${MODELS_VOLUME:-vlm-models}   # ağırlıklar: <volume>/WeVisOne-VL-4B (+ hf önbelleği)
PROFILES_DIR=${PROFILES_DIR:-$PWD/profiles}  # konteynerde /opt/xal/profiles; değişiklik yeniden başlatmadan okunur
ENV_FILE=deploy/.env

[ -f "$ENV_FILE" ] || { echo "eksik: $ENV_FILE (deploy/.env.example'dan kopyala)"; exit 1; }
grep -q '^XANYLABELING_API_KEY=.\+' "$ENV_FILE" || { echo "$ENV_FILE: XANYLABELING_API_KEY boş"; exit 1; }
[ -d "$PROFILES_DIR" ] || { echo "profil klasörü yok: $PROFILES_DIR"; exit 1; }

if [ "${BUILD:-0}" = 1 ] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -f server/Dockerfile -t "$IMAGE" .
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all -e CUDA_VISIBLE_DEVICES="$GPU" \
  -e HF_HUB_OFFLINE=1 -e HF_HOME=/models/hf --env-file "$ENV_FILE" \
  -v "$MODELS_VOLUME":/models:ro -v "$PROFILES_DIR":/opt/xal/profiles:ro \
  -p "$PORT":8000 "$IMAGE"
echo "başladı: $NAME (GPU $GPU, port $PORT). Model ~1 dk'da yüklenir: docker logs -f $NAME"
