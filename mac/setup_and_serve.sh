#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
data=${DS_HOME:-$root/models}
work=$data/mac
src=$work/mlx-exl3
rev=0746e01a44c9374214ecafbcb3b42bc2f5313053
py=$work/venv/bin/python
case ${1:-help} in
  setup)
    mkdir -p "$work"
    if [[ ! -d $src/.git ]]; then git clone https://github.com/Weschera/mlx-exl3.git "$src"; git -C "$src" checkout --detach "$rev"; fi
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] || { echo "Expected mlx-exl3 at $rev" >&2; exit 1; }
    if ! git -C "$src" apply --reverse --check "$here/mlx-exl3.patch" 2>/dev/null; then git -C "$src" apply "$here/mlx-exl3.patch"; fi
    if [[ ! -x $py ]]; then uv venv --python 3.12 "$work/venv"; fi
    uv pip install --python "$py" "$src" mlx==0.32.5 mlx-lm==0.32.2 torch jinja2 tokenizers safetensors numpy
    "$py" "$here/server.py" --help >/dev/null ;;
  convert)
    [[ -s "$data/.1214-verified" ]] || { echo 'Run python3 weights.py download first.' >&2; exit 1; }
    "$py" "$here/pack_mac_1214.py" --src "$data/quant" --dst "$work/pack"
    "$py" "$here/build_dense_q8.py" "$work/pack"
    "$py" "$here/build_mtp_q2.py" "$work/pack"
    "$py" "$root/spark/engram_q4_build.py" --engram-dir "$data/engram" --out-dir "$work/engram" --chunk-rows 4096
    touch "$work/.converted" ;;
  serve|--dry-run)
    cmd=("$py" -u "$here/server.py" --pack-dir "$work/pack" --engram-dir "$work/engram"
        --host 127.0.0.1 --port "${PORT:-8897}" --mode optimized --mtp
        --paged-slots "${PAGED_SLOTS:-166}" --max-active-gib "${MAX_ACTIVE_GIB:-54}")
    if [[ $1 == --dry-run ]]; then printf '%q ' "${cmd[@]}"; printf '\n'; exit 0; fi
    [[ -f "$work/.converted" ]] || { echo 'Run setup and convert first.' >&2; exit 1; }
    exec "${cmd[@]}" ;;
  *) echo 'Usage: mac/setup_and_serve.sh setup | convert | serve | --dry-run' ;;
esac
