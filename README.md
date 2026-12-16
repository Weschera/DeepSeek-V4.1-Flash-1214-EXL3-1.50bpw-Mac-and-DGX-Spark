# DeepSeek-V4.1-Flash-1214 EXL3 1.50 bpw — 1x DGX Spark & 128 GB Mac Studio

Complete, reproducible quantization and serving recipes for running **DeepSeek-V4.1-Flash-1214** (550B MoE + Engram + DSpark MTP + Vision) at **EXL3 1.50 bpw (`mul1`)** on:
- **1x NVIDIA DGX Spark (128 GB UMA)** — 100% resident in unified memory, **34–49 tok/s** decode, **131K context**
- **1x Apple Mac Studio M4 Max (128 GB)** — native Apple Silicon (`mlx-exl3` + custom Metal kernels + NVMe expert paging + Q2-repacked DSpark MTP), **up to 40.16 tok/s warm code** (co-resident with `oMLX`), **32/32 exact greedy parity**

**Weights (HuggingFace):** [`raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw`](https://huggingface.co/raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw)
**Base Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (pinned revision `8108c1f477ea07125394e8be834696f6f9b13cfe`)

---

## Quantization Design (`spark/ds1214_1.50bpw_spark_mac.yaml`)

Zero 1.0 bpw layers. All sensitive dense, attention, shared-expert, indexer, compressor, head, vision, and MTP weights stay high-precision:

- **ExLlamaV3:** `v1.7.4`, codebook `mul1`, `--out_scales auto`, `-hq 1`, `-mae 0.01`, `-mar 262144`
- **Calibration:** `280 x 4096` leak-free 100%-unique coherent calibration pack (`spark/build_cal_4k.py`)
- **Layer Bitrates:**
  - `layers.*.ffn.experts.*`: **1.5 bpw**
  - `layers.*.ffn.shared_experts.*` & `layers.*.attn.*`: **5.0 bpw**
  - `layers.*.attn.indexer.*`, `layers.*.attn.compressor.*`, `lm_head`, `vision`: **6.0 bpw**
  - `DSpark MTP` (3 layers): **3.0 bpw**
- **Footprint:** **1.5417 bpw** average across 550.78B quantized text linears (`99.85 GiB`), **108.9 GiB** total checkpoint download. External Engram tables (shards 47–48) are excluded (`EXL3_SKIP_ENGRAM_COPY=1`, `0 GiB` GPU RAM) and streamed directly from SSD.

---

## Deployment 1: 1x NVIDIA DGX Spark (128 GB UMA)

### 1. Download Weights & Source Engram Shards
```bash
hf download raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw --local-dir ./models/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw
# Download only the external Engram shards (47-48) from the base model for SSD streaming:
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  --include "model-00047-of-00048.safetensors" "model-00048-of-00048.safetensors" "model.safetensors.index.json" "config.json" \
  --local-dir ./models/dsv41-1214-engram
```

### 2. Build & Run the ExLlamaV3 `v1.7.4` Container
```bash
cd spark
docker build -f Dockerfile.exl3v174 -t dsv41-exl3:v174 .

docker run -d --name dsv41-1214-1spark --gpus all --ipc=host --network=host \
  -v "$PWD/../models/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw:/model:ro" \
  -v "$PWD/../models/dsv41-1214-engram:/engram:ro" \
  -v "$PWD/exl3_dsv41_server.py:/opt/exl3_dsv41_server.py:ro" \
  dsv41-exl3:v174 \
  -m /model --engram-dir /engram \
  --served-name DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw \
  --host 0.0.0.0 --port 8890 \
  --cs 131072 --ndt 5 --dc 0.5 \
  --default-dry-multiplier 0.8 --default-dry-base 1.75 \
  --default-dry-allowed-length 3 --default-dry-range 1024 \
  --default-pres-p 0.0 --default-think-pres-p 1.2 \
  --default-rep-sustain-range 512 --default-rep-decay-range 256
```

### Measured 1x DGX Spark Results
- **Decode speed:** **34–38 tok/s** typical (`36.1–37.6 tok/s` sustained at 39K–54K output tokens), **42–49 tok/s** on short/high-accept code & tool calls
- **Spark-Bench v7.1 (85 scenarios, uncapped 131K, `0.0%` transport errors):**
  - **Think OFF (`1.50 bpw`, 1x Spark):** **TrueScore `80.7/100`** (`Cap 78.7 | Cal 92.5 | Ops 86.1 | Floor 100% | Pass@1 90.6% | Pass@K 80.0% | Median 4.97s`) — retains **94.6%** of the 2x Spark `2.90 bpw` Think OFF baseline (`85.3/100`) at half the bitrate and half the hardware
  - **Think ON + DRY/pres (`1.50 bpw`, 1x Spark):** **TrueScore `80.4/100`** (`Cap 77.6 | Cal 96.1 | Ops 37.6 | Floor 85.7% | Pass@1 91.8% | Pass@K 75.3% | Median 28.64s`) — retains **97.0%** of the 2x Spark `2.90 bpw` Think ON baseline (`82.9/100`), with strong gains in `instruction 100%`, `code 89.0%`, `tool_use 87.1%`, and `calibration 96.1%`
  - **Honest negatives:** With Think ON uncapped, several long-generation and heavy-reasoning scenarios (`AG-04`, `LG-01`, `LG-03`, `VIS-04`) hit the 1800s wall timeout or ran long (`long_context 57.9%`, `long_gen 55.8%`), pulling Think ON slightly below Think OFF on overall TrueScore despite higher `Pass@1` (`91.8%` vs `90.6%`). For fast day-to-day agentic/coding work on 1x Spark, **Think OFF** delivers `80.7/100` at 4.97s median turn latency; for complex single-shot coding/instruction tasks, **Think ON + DRY/pres** raises `Pass@1` to `91.8%` and `instruction` to `100%`.

---

## Deployment 2: Apple Mac Studio M4 Max (128 GB Unified Memory)

### 1. Install `mlx-exl3` (pinned commit `0746e01`) + Apply Fused MoE Kernel Patch
```bash
git clone https://github.com/Weschera/mlx-exl3.git
cd mlx-exl3
git checkout 0746e01a44c9374214ecafbcb3b42bc2f5313053
git apply ../mac/mlx-exl3.patch
uv venv && source .venv/bin/activate
uv pip install -e . jinja2 tokenizers safetensors numpy mlx mlx-lm
```

### 2. Pack Experts & Build Sidecars (One-Time Local Conversion)
```bash
# 1. Pack 40x384 EXL3 1.50bpw routed experts into direct-pread NVMe files (os_cache=False / F_NOCACHE)
python3 mac/pack_mac_1214.py \
  --model-dir ./models/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw \
  --out-dir ./models/ds1214-1.50bpw-mac/pack

# 2. Build Q4 SSD Engram store from source shards 47-48
python3 spark/engram_q4_build.py \
  --src ./models/dsv41-1214-engram \
  --out ./models/ds1214-1.50bpw-mac/engram

# 3. Build native MLX Q8/Q6 dense + embed sidecar (pack/dense_q8.safetensors, saves ~592 MiB RAM on embed)
python3 mac/build_dense_q8.py ./models/ds1214-1.50bpw-mac/pack

# 4. Build native MLX Q2 g128 DSpark MTP sidecar (pack/mtp_q2.safetensors, saves 1.22 GiB RAM & cuts draft 7.93 -> 6.02 ms)
python3 mac/build_mtp_q2.py ./models/ds1214-1.50bpw-mac/pack
```

### 3. Serve OpenAI-Compatible API (`:8897`)
```bash
python3 -u mac/server.py \
  --pack-dir ./models/ds1214-1.50bpw-mac/pack \
  --engram-dir ./models/ds1214-1.50bpw-mac/engram \
  --host 127.0.0.1 --port 8897 \
  --mode optimized --mtp --paged-slots 166 --max-active-gib 54.0 \
  --served-name DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw-Mac
```
*(If co-resident with another large Metal server like `oMLX` on 128 GB macOS during 60K+ token generations, use `--paged-slots 146 --max-active-gib 50.0` to keep `~47 GiB` active and stay well below macOS's default GPU wired-memory limit.)*

### Measured Mac Studio M4 Max (128 GB) Results
128-token greedy suite (Think OFF, `paged=40x166`, `52.00 GiB` active / `52.98 GiB` peak, `pressure=1`, zero new swap, co-resident with `oMLX`, **`32/32` exact M=1 vs MTP-Q2 greedy parity**):
- **WARM code:** **`40.16 tok/s`** (`TTFT 0.399s`, `0` misses across all 40 layers, `91.7%` draft acceptance — **4.50x** over the `8.92 tok/s` baseline)
- **WARM math:** **`31.27 tok/s`** (`68` misses)
- **WARM prose:** **`29.39 tok/s`** (`246` misses)
- **WARM2 code (after domain switches):** **`34.74 tok/s`**
- **Honest negatives:** Cold / domain-switch prompts pay NVMe expert paging misses (`15.6–18.8 tok/s` until the entropy-weighted per-layer LFU-LRU cache warms). Long 60K+ thinking sessions at `temperature=1.0, top_p=0.95` with DRY + presence penalty run slower during diverse thinking prose (`~16 tok/s`) before accelerating on structured code/HTML.

---

## Credits

- **Base Model:** DeepSeek AI (`deepseek-ai/DeepSeek-V4.1-Flash-1214`)
- **ExLlamaV3 & DSpark:** turboderp (`turboderp-org/exllamav3`)
- **Quantization & Spark/Mac recipe community:** Mia, Victor (`@vic305`), Tony
- **Quantization, Mac MLX runtime & Spark-Bench evaluation:** Raul Wesche ([wesche.com/lab](https://wesche.com/lab))
