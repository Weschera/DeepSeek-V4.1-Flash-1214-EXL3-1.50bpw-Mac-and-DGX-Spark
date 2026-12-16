#!/usr/bin/env bash
# Turnkey RunPod Blackwell (4x or 2x RTX PRO 6000, sm_120) EXL3 1.50 bpw quant sprint
# Target: deepseek-ai/DeepSeek-V4.1-Flash-1214 (pinned rev 8108c1f477ea07125394e8be834696f6f9b13cfe)
# Output: ~107 GiB standalone EXL3 mul1 (zero 1.0 bpw, 5-6 bpw dense/indexers, 3 bpw MTP, Vision BF16,
#         external SSD Engram shards 47-48 via EXL3_SKIP_ENGRAM_COPY=1) -> private HF repo.
#
# Required env vars before running:
#   export HF_TOKEN=hf_...                                            # write token for private upload
#   export HF_OUT_REPO=raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw
# Optional:
#   export WORK_ROOT=/workspace/ds1214-1spark                         # needs >= 1.2 TB free NVMe
#   export EXL3_TAG=v1.7.4
set -euo pipefail

export HF_XET_HIGH_PERFORMANCE=1
export EXL3_SKIP_ENGRAM_COPY=1
export TORCH_CUDA_ARCH_LIST="12.0"

SOURCE_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1214"
SOURCE_REV="8108c1f477ea07125394e8be834696f6f9b13cfe"
EXL3_TAG="${EXL3_TAG:-v1.7.4}"
WORK_ROOT="${WORK_ROOT:-/workspace/ds1214-1spark}"
HF_OUT_REPO="${HF_OUT_REPO:-raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$WORK_ROOT"/{src,work,out,logs}
SRC_DIR="$WORK_ROOT/src"
WORK_DIR="$WORK_ROOT/work"
OUT_DIR="$WORK_ROOT/out"
EXL3_DIR="$WORK_ROOT/exllamav3"
CAL_PATH="$WORK_ROOT/cal_280x4096.safetensors"
RECIPE_PATH="$SCRIPT_DIR/ds1214_1.50bpw_spark_mac.yaml"

# 1. Detect GPUs & check NVMe headroom
NGPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
DEVICES=$(seq -s, 0 $((NGPUS - 1)))
AVAIL_GB=$(df -BG --output=avail "$WORK_ROOT" | tail -1 | tr -dc '0-9')
echo "=== GPUs: $NGPUS ($DEVICES) | Free NVMe on $WORK_ROOT: ${AVAIL_GB}G ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
(( AVAIL_GB >= 950 )) || { echo "ERROR: Need >= 950 GB free NVMe (got ${AVAIL_GB}G)"; exit 1; }

# 2. Install ExLlamaV3 v1.7.4 + patch EXL3_SKIP_ENGRAM_COPY=1
if [[ ! -d "$EXL3_DIR" ]]; then
  git clone --depth 1 --branch "$EXL3_TAG" https://github.com/turboderp-org/exllamav3.git "$EXL3_DIR"
fi

python3 - "$EXL3_DIR/exllamav3/conversion/ngram.py" << 'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
s = p.read_text()
marker = 'EXL3_SKIP_ENGRAM_COPY'
if marker not in s:
    target = '    if not ngram_file and fixed:\n'
    repl = (
        '    if not ngram_file and fixed:\n'
        '        if os.environ.get("EXL3_SKIP_ENGRAM_COPY") == "1":\n'
        '            print(" -- Skipping Engram copy (EXL3_SKIP_ENGRAM_COPY=1); using source shards directly")\n'
        '            return None\n'
    )
    assert target in s, "Could not locate fixed ngram branch in ngram.py"
    p.write_text(s.replace(target, repl, 1))
    print("Patched EXL3_SKIP_ENGRAM_COPY=1 into", p)
else:
    print("EXL3_SKIP_ENGRAM_COPY already present in", p)
PY

pip install -q --upgrade huggingface_hub hf_xet pyyaml safetensors tokenizers ninja datasets
cd "$EXL3_DIR"
MAX_JOBS="$(nproc)" pip install --no-build-isolation --no-deps -e .
python3 -c "import exllamav3; print('exllamav3 loaded from:', exllamav3.__file__)"

# 3. Download pinned 1214 source checkpoint (48 shards, ~475 GiB)
echo "=== Downloading $SOURCE_REPO @ $SOURCE_REV ==="
python3 -u -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='$SOURCE_REPO',
    revision='$SOURCE_REV',
    local_dir='$SRC_DIR',
    max_workers=16,
)
"

# 4. Build leak-free 280x4096 100%-unique coherent calibration pack
if [[ ! -f "$CAL_PATH" ]]; then
  echo "=== Building 280x4096 unique calibration pack ==="
  python3 -u "$SCRIPT_DIR/build_cal_4k.py" \
    --model_dir "$SRC_DIR" \
    --exl3_dir "$EXL3_DIR" \
    --out "$CAL_PATH" \
    --rows 280 \
    --cols 4096 \
    --hf_enrich
fi

# 5. Run resumable multi-GPU EXL3 mul1 conversion
RESUME_FLAG=""
[[ -f "$WORK_DIR/job_new.json" ]] && RESUME_FLAG="-r"

echo "=== Launching ExLlamaV3 convert.py on devices=$DEVICES ==="
python3 -u "$EXL3_DIR/convert.py" \
  -i "$SRC_DIR" \
  -w "$WORK_DIR" \
  -o "$OUT_DIR" \
  -rcp "$RECIPE_PATH" \
  -cb mul1 \
  -hb 6 \
  -mb 3 \
  -hq 1 \
  -mae 0.01 \
  -mar 262144 \
  -cd "$CAL_PATH" \
  -cr 280 \
  -cc 4096 \
  --out_scales auto \
  -cpi 120 \
  -d "$DEVICES" \
  $RESUME_FLAG \
  2>&1 | tee -a "$WORK_ROOT/logs/convert.log"

# 6. Preserve 1214 native encoding/ and chat_template.jinja + verify output
cp -a "$SRC_DIR/encoding" "$OUT_DIR/" 2>/dev/null || true
cp -a "$SRC_DIR/chat_template.jinja" "$OUT_DIR/" 2>/dev/null || true

python3 - "$OUT_DIR" << 'PY'
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
shards = sorted(set(idx.values()))
total_b = sum(os.path.getsize(os.path.join(d, s)) for s in shards)
engram_embed = [k for k in idx if "engram.embed" in k]
mtp_keys = [k for k in idx if k.startswith("mtp.")]
vis_keys = [k for k in idx if "vision" in k or "vit" in k]
print(f"VERIFY OK: {len(shards)} shards, {total_b/(1024**3):.2f} GiB, {len(idx)} tensors")
print(f"  mtp={len(mtp_keys)} vision={len(vis_keys)} engram_embed_copied={len(engram_embed)}")
assert len(engram_embed) == 0, "Unexpected Engram table copy in output!"
PY

# 7. Upload to PRIVATE HuggingFace repo (do not make public until Spark-Bench verified)
if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "=== Uploading to private HF repo: $HF_OUT_REPO ==="
  python3 -u -c "
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('$HF_OUT_REPO', private=True, exist_ok=True)
api.upload_large_folder(folder_path='$OUT_DIR', repo_id='$HF_OUT_REPO', repo_type='model')
print('UPLOAD COMPLETE:', '$HF_OUT_REPO')
"
else
  echo "HF_TOKEN not set — skipping upload. Output ready at $OUT_DIR"
fi
