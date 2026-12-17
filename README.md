# DeepSeek V4.1 Flash 1214 on Mac Studio and DGX Spark

**Experimental EXL3 · 1.50 bits per routed-expert weight · text generation**

I ran the same [DeepSeek quant](https://huggingface.co/raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw) on two 128 GB machines, one at a time. A **single DGX Spark** scored **80.7/100** on Spark-Bench v7.1. An **M4 Max Mac Studio** reached **40.16 tok/s** on a warm code prompt after a local MLX conversion. Those are different tests, not a head-to-head speed comparison.

[Weights](https://huggingface.co/raulwesche/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw) · [Original model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) · [Download](#download-once) · [DGX Spark](#one-dgx-spark) · [Mac Studio](#mac-studio-m4-max) · [Test the API](#test-the-api)

![Mac Studio M4 Max, 128 GB. Warm code 40.16, code after switching domains 34.74, math 31.27, prose 29.39 tokens per second. Cold prompts were slower.](assets/mac-speed.png)

## Download once

**Plan for 319.12 GB of tensor downloads**, not just the quant. The 15 EXL3 shards total 116.04 GB. The two original FP8 Engram lookup tables (shards 47 and 48, 203.07 GB) live outside the quant. Keep both directories on local SSD. Allow additional space for Docker and build caches on Spark, or roughly **600 GB total free space** to retain originals and converted files on Mac. Never mix 1017 and 1214 files.

Use Git and [uv](https://docs.astral.sh/uv/). Run from the checkout on the machine that will serve the model:

```bash
git clone https://github.com/Weschera/DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw-Mac-and-DGX-Spark.git ds1214
cd ds1214
export DS_HOME="$PWD/models"  # or an absolute path on a fast SSD
uv run --no-project --with huggingface-hub python weights.py check
uv run --no-project --with huggingface-hub python weights.py download
```

`check` reads the public manifest and file metadata without fetching weights. `download` pins both revisions, resumes through the Hub client and verifies local SHA-256 digests before marking the files ready. Use `verify` for a local recheck. Keep `DS_HOME` consistent across commands. The launchers bind only to loopback and do not stop other services.

## One DGX Spark

**GB10 · 128 GB unified memory · ExLlamaV3 v1.7.4 · DSpark drafting**

| Measurement | Result | What was measured |
|---|---:|---|
| Spark-Bench v7.1 TrueScore | **80.7/100** | 85 scenarios, thinking off |
| Instruction following | 94.4/100 | 9 cases |
| Code | 88.4/100 | 14 cases |
| Structured output | 100/100 | 5 cases |
| Agentic | 74.7/100 | 12 cases |
| Median turn time | 4.97 s | Zero transport errors in the suite |
| Median decode, 1k to <10k output tokens | 39.45 tok/s | 85 normal stops across server runs |
| Median decode, 10k to <60k output tokens | 34.64 tok/s | 28 normal stops across server runs |

The benchmark used grader `f5585aa` (87/87 reference checks), temperature 0.3, adaptive seeded sampling and no separate output-token cap. Request and wall timeouts still applied (600 s and 1,800 s). Domain scores are not pass rates. Decode medians come from separate server logs with `finish=stop`; they exclude timeouts and length stops, and do not include prefill.

### Build and serve

Use Docker with the NVIDIA container runtime on a free Spark. The [Dockerfile](spark/Dockerfile.exl3v174) rebuilds from NVIDIA's ARM64 PyTorch 26.07 image instead of requiring my local intermediate image. The measured deployment used the local v1.7.4 image. The clean base rebuild has not been benchmarked.

```bash
./spark/build_and_serve.sh build
./spark/build_and_serve.sh serve
```

The [server](spark/exl3_dsv41_server.py) attaches only the missing FP8 Engram tensors, with the original files mounted read-only. The launcher sets 131,072 context tokens, up to five draft tokens and 0.5 draft confidence. Set `DS_IMAGE` to use an existing compatible build. `PORT` defaults to `8890`.

## Mac Studio M4 Max

**128 GB unified memory · MLX · fused Metal kernels · NVMe expert paging**

| 128-token greedy sample | Decode | Cache state |
|---|---:|---|
| Code | **40.16 tok/s** | Warm, zero expert misses, 0.399 s to first token |
| Code revisited | 34.74 tok/s | After switching domains |
| Math | 31.27 tok/s | Warm, 68 misses |
| Prose | 29.39 tok/s | Warm, 246 misses |

Thinking off, MTP enabled, 166 slots per layer on average. MLX reported 52.00 GiB active and 52.98 GiB peak, not total system memory. Cold starts and domain changes ran at **15.6 to 18.8 tok/s** before the cache warmed. Don't use the warm code sample as a general throughput estimate.

### Set up, convert and serve

```bash
./mac/setup_and_serve.sh setup
./mac/setup_and_serve.sh convert  # one time; allow substantial time for Q4 conversion
./mac/setup_and_serve.sh serve
```

[Setup](mac/setup_and_serve.sh) creates an isolated Python 3.12 environment, checks out [mlx-exl3 at 0746e01](https://github.com/Weschera/mlx-exl3/tree/0746e01a44c9374214ecafbcb3b42bc2f5313053), applies the [Metal patch](mac/mlx-exl3.patch) and installs MLX 0.32.5 and mlx-lm 0.32.2. Conversion packs experts, builds Q8/Q6 dense and Q2 draft sidecars, then converts Engram to Q4. Source files are retained.

The measured Mac used tables converted with CUDA. The [converter](spark/engram_q4_build.py) now also supports CPU on Mac. This fallback is slow and has only been smoke-tested, not validated across the entire model. To use a CUDA machine for conversion, run the following there with PyTorch and NumPy, then copy the complete `mac/engram` folder, including receipts, into the same layout on the Mac **before** `convert`:

```bash
python3 spark/engram_q4_build.py --engram-dir "$DS_HOME/engram" --out-dir "$DS_HOME/mac/engram"
```

`PORT` defaults to `8897`. If memory is tight, try `PAGED_SLOTS=146 MAX_ACTIVE_GIB=50 ./mac/setup_and_serve.sh serve`. Both launchers accept `--dry-run` to print the server command without starting inference.

## Test the API

In another terminal, set the port for your machine. This example discovers the served model name from the OpenAI-compatible endpoint.

```bash
PORT=8890  # 8897 on Mac
API="http://127.0.0.1:$PORT/v1"
MODEL=$(curl -fsS "$API/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -fsS "$API/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 times 23?\"}],\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}"
```

## What 1.50 bpw means

The [bit allocation](spark/ds1214_1.50bpw_spark_mac.yaml) assigns 1.50 bpw to routed experts, 5 to shared experts and attention, 6 to indexers, compressors and the output head, and 3 to DSpark draft layers before the Mac repack. This is not a uniform 1.5-bit model. The [quantization script](spark/runpod_quant_1214_1spark.sh) and [calibration builder](spark/build_cal_4k.py) are references for the original `mul1` run with 280 sequences of 4,096 tokens. Neither is needed to serve the published weights.

## Limitations

Start with **thinking off**. Long thinking runs sometimes repeated, hit length limits or timed out. The thinking-on run failed the grader's flat-domain check, so it has no validated score here. Configuring 131,072 tokens is not a retrieval test. These are text servers, not a vision demo or a drop-in Transformers checkpoint. This release is experimental; test your own prompts before using it for unattended work.

## Credits

[DeepSeek AI](https://huggingface.co/deepseek-ai) for the MIT-licensed base model, [turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3 and DSpark, and Mia, [Victor](https://x.com/vic305) and Tony for their Spark work and ideas. Quantization, Mac runtime integration and tests by [Raul Wesche](https://wesche.com/lab).
