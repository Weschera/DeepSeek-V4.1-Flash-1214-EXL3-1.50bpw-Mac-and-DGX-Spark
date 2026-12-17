#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
data=${DS_HOME:-$root/models}
image=${DS_IMAGE:-ds1214-exl3:v174}
port=${PORT:-8890}
case ${1:-help} in
  build) docker build -f "$here/Dockerfile.exl3v174" -t "$image" "$here" ;;
  serve|--dry-run)
    cmd=(docker run --rm --gpus all --ipc=host --network=host
         -v "$data/quant:/model:ro" -v "$data/engram:/engram:ro"
         -v "$here/exl3_dsv41_server.py:/opt/exl3_dsv41_server.py:ro"
         "$image" -m /model --engram-dir /engram --host 127.0.0.1 --port "$port"
         --cs 131072 --ndt 5 --dc 0.5)
    if [[ $1 == --dry-run ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
    [[ -s "$data/.1214-verified" ]] || { echo 'Run python3 weights.py download first.' >&2; exit 1; }
    exec "${cmd[@]}" ;;
  *) echo 'Usage: spark/build_and_serve.sh build | serve | --dry-run' ;;
esac
