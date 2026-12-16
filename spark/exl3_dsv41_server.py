#!/usr/bin/env python3
"""OpenAI-compatible /v1/chat/completions server over native ExLlamaV3 v1.7.4
for DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw on 1x DGX Spark (128 GB UMA).

Features:
- External Engram shard mounting (--engram-dir) for EXL3_SKIP_ENGRAM_COPY=1 checkpoints
  (adds ONLY missing *.engram.embed.{weight,scale} keys; never clobbers quantized weights).
- Native DeepseekV41MTPModel (DSpark 3bpw draft model) with dynamic speculative decoding.
- Native DSV4State sparse/MLA compressed KV cache (EXL3_LOAD_ARENA=1 enabled).
- Exact DeepSeek-V4.1-Flash-1214 chat_template.jinja rendering (thinking ON/OFF, reasoning_effort,
  OpenAI string->dict tool argument normalization).
- Exact <｜DSML｜ calls> / <｜DSML｜ invoke> / <｜DSML｜ parameter> tool-call parser.
- Streaming SSE (reasoning_content / content / tool_calls / usage) + disconnect cancel.
"""
import argparse
import glob
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("EXL3_LOAD_ARENA", "1")

import jinja2
import torch
from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.generator.sampler import ComboSampler
from exllamav3.loader.safetensors import read_header


def attach_external_engram(config: Config, engram_dir: str) -> int:
    """Attach ONLY missing engram.embed.{weight,scale} tensors from external FP8 shards."""
    if not engram_dir or not os.path.isdir(engram_dir):
        return 0
    stc = config.stc
    added = 0
    for st_file in sorted(glob.glob(os.path.join(engram_dir, "*.safetensors"))):
        header = read_header(st_file, stc.tensor_name_fixes)
        needed = [
            k
            for k in header.keys()
            if k not in ("__metadata__", "_header_offset")
            and ".engram.embed." in k
            and k not in stc.tensor_file_map
        ]
        if not needed:
            continue
        if st_file not in stc.tensor_files:
            stc.tensor_files.append(st_file)
        stc.handles[st_file] = None
        stc.file_headers[st_file] = header
        for k in needed:
            stc.tensor_file_map[k] = st_file
            added += 1
    return added


DSML = "\uff5cDSML\uff5c"
CALLS_RE = re.compile(rf"<{DSML}\s+calls>(.*?)</{DSML}\s+calls>", re.S)
INVOKE_RE = re.compile(
    rf'<{DSML}\s+invoke\s+name="([^"]+)">(.*?)</{DSML}\s+invoke>', re.S
)
PARAM_RE = re.compile(
    rf'<{DSML}\s+parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?>(.*?)</{DSML}\s+parameter>',
    re.S,
)


def parse_dsml_tool_calls(text: str) -> tuple[list[dict], str]:
    """Extract DeepSeek-V4.1 DSML tool calls and return (calls, visible_text)."""
    calls = []
    for block in CALLS_RE.finditer(text):
        for inv in INVOKE_RE.finditer(block.group(1)):
            name, body = inv.group(1), inv.group(2)
            argsd = {}
            for pm in PARAM_RE.finditer(body):
                pname = pm.group(1)
                is_str = pm.group(2)
                raw_val = pm.group(3)
                if is_str == "true":
                    val = raw_val
                else:
                    stripped = raw_val.strip()
                    try:
                        val = json.loads(stripped)
                    except Exception:
                        val = stripped
                argsd[pname] = val
            calls.append({"name": name, "arguments": json.dumps(argsd)})
    vis = CALLS_RE.sub("", text).strip()
    return calls, vis


def make_sampler(
    temp,
    top_p,
    top_k,
    min_p,
    *,
    rep_p=1.0,
    pres_p=0.0,
    freq_p=0.0,
    rep_sustain_range=512,
    rep_decay_range=256,
    dry_multiplier=0.0,
    dry_base=1.75,
    dry_allowed_length=3,
    dry_range=1024,
    seed=None,
):
    if temp is None:
        temp = 1.0
    return ComboSampler(
        rep_p=float(rep_p if rep_p is not None else 1.0),
        pres_p=float(pres_p if pres_p is not None else 0.0),
        freq_p=float(freq_p if freq_p is not None else 0.0),
        rep_sustain_range=int(rep_sustain_range if rep_sustain_range is not None else 512),
        rep_decay_range=int(rep_decay_range if rep_decay_range is not None else 256),
        dry_multiplier=float(dry_multiplier if dry_multiplier is not None else 0.0),
        dry_base=float(dry_base if dry_base is not None else 1.75),
        dry_allowed_length=int(dry_allowed_length if dry_allowed_length is not None else 3),
        dry_range=int(dry_range if dry_range is not None else 1024),
        temperature=float(temp),
        min_p=float(min_p if min_p is not None else 0.0),
        top_k=int(top_k if top_k is not None else 0),
        top_p=float(top_p if top_p is not None else 1.0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--engram-dir", default="")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--cs", type=int, default=131072, help="KV cache max tokens")
    ap.add_argument("--ndt", type=int, default=5, help="Max MTP/DSpark draft tokens")
    ap.add_argument("--dc", type=float, default=0.5, help="DSpark confidence threshold (EXL3_DSPARK_CONF)")
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--max-chunk", type=int, default=2048)
    ap.add_argument("--served-name", default="DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw")
    ap.add_argument("--default-temp", type=float, default=1.0)
    ap.add_argument("--default-top-p", type=float, default=0.95)
    ap.add_argument("--default-top-k", type=int, default=20)
    ap.add_argument("--default-dry-multiplier", type=float, default=0.8)
    ap.add_argument("--default-dry-base", type=float, default=1.75)
    ap.add_argument("--default-dry-allowed-length", type=int, default=3)
    ap.add_argument("--default-dry-range", type=int, default=1024)
    ap.add_argument("--default-rep-p", type=float, default=1.0)
    ap.add_argument("--default-pres-p", type=float, default=0.0)
    ap.add_argument("--default-think-pres-p", type=float, default=1.2)
    ap.add_argument("--default-rep-sustain-range", type=int, default=512)
    ap.add_argument("--default-rep-decay-range", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    config = Config.from_directory(args.model)
    n_ext = attach_external_engram(config, args.engram_dir)
    print(f"[init] attached {n_ext} external engram tensors from {args.engram_dir}", flush=True)

    tok = Tokenizer.from_config(config)
    model = Model.from_config(config)

    use_draft = not args.no_draft
    dm = None
    if use_draft:
        try:
            dm = Model.from_config(config, component="mtp")
        except Exception as e:
            print(f"[init] MTP component unavailable ({e}); falling back to --no-draft", flush=True)
            use_draft = False

    if use_draft and dm is not None:
        os.environ["EXL3_DSPARK_CONF"] = str(args.dc)
        dm.draft_conf_threshold = float(args.dc)
        cache = Cache(model, max_num_tokens=args.cs, max_history=args.ndt + 2)
        dcache = Cache(dm, max_num_tokens=args.cs)
        dm.load(progressbar=False)
        model.load(progressbar=False)
        gen = Generator(
            model=model,
            cache=cache,
            tokenizer=tok,
            draft_model=dm,
            draft_cache=dcache,
            num_draft_tokens=args.ndt,
            max_chunk_size=args.max_chunk,
        )
    else:
        cache = Cache(model, max_num_tokens=args.cs)
        model.load(progressbar=False)
        gen = Generator(
            model=model,
            cache=cache,
            tokenizer=tok,
            max_chunk_size=args.max_chunk,
        )

    mem_gb = torch.cuda.memory_allocated() / 2**30
    res_gb = torch.cuda.memory_reserved() / 2**30
    print(
        f"[init] loaded in {time.time()-t0:.1f}s | cs={args.cs} | draft={use_draft} "
        f"(ndt={args.ndt}, dc={args.dc}) | cuda alloc={mem_gb:.2f}GiB res={res_gb:.2f}GiB",
        flush=True,
    )

    tmpl_path = os.path.join(args.model, "chat_template.jinja")
    tmpl_src = open(tmpl_path, encoding="utf-8").read()
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(tmpl_src)

    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for s in ("<\uff5cend\u2581of\u2581sentence\uff5c>", "<|endoftext|>"):
        try:
            enc = tok.encode(s, add_bos=False, encode_special_tokens=True)[0].tolist()
            if len(enc) == 1:
                eos_ids.add(int(enc[0]))
        except Exception:
            pass
    stop_ids = sorted(eos_ids)
    print(f"[init] stop_ids={stop_ids}", flush=True)

    lock = threading.Lock()
    calls_open_tag = f"<{DSML} calls>"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code: int, obj: dict):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/v1/models"):
                return self._json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": args.served_name,
                                "object": "model",
                                "owned_by": "exllamav3-v1.7.4",
                                "max_model_len": args.cs,
                            }
                        ],
                    },
                )
            if self.path in ("/health", "/"):
                return self._json(
                    200,
                    {
                        "status": "ok",
                        "model": args.served_name,
                        "draft": use_draft,
                        "cs": args.cs,
                        "dry": {
                            "multiplier": args.default_dry_multiplier,
                            "base": args.default_dry_base,
                            "allowed_length": args.default_dry_allowed_length,
                            "range": args.default_dry_range,
                        },
                        "pres_p": args.default_pres_p,
                        "think_pres_p": args.default_think_pres_p,
                        "rep_p": args.default_rep_p,
                        "rep_sustain_range": args.default_rep_sustain_range,
                        "rep_decay_range": args.default_rep_decay_range,
                    },
                )
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")

            # Deep-copy messages and normalize OpenAI tool_calls arguments str -> dict
            msgs = json.loads(json.dumps(body.get("messages", [])))
            tools = body.get("tools")
            for m in msgs:
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except Exception:
                            fn["arguments"] = {"_raw": fn["arguments"]}
                    tc["function"] = fn

            ctk = dict(body.get("chat_template_kwargs") or {})
            if "reasoning_effort" in body and "reasoning_effort" not in ctk:
                ctk["reasoning_effort"] = body["reasoning_effort"]
            if "enable_thinking" not in ctk and "thinking" not in ctk and "thinking_mode" not in ctk:
                if ctk.get("reasoning_effort") == "none":
                    ctk["enable_thinking"] = False
                else:
                    ctk["enable_thinking"] = True

            think_on = (
                ctk.get("thinking_mode") == "thinking"
                if "thinking_mode" in ctk
                else bool(ctk.get("thinking", ctk.get("enable_thinking", True)))
            )

            try:
                prompt = tmpl.render(
                    messages=msgs,
                    tools=tools,
                    add_generation_prompt=True,
                    **ctk,
                )
            except Exception as e:
                return self._json(400, {"error": f"template error: {e}"})

            ids = tok.encode(prompt, add_bos=False, encode_special_tokens=True)
            n_prompt = int(ids.shape[-1])
            room = args.cs - n_prompt - 16
            if room <= 0:
                return self._json(
                    400,
                    {"error": f"prompt length {n_prompt} exceeds context {args.cs}"},
                )
            req_max = body.get("max_tokens") or body.get("max_completion_tokens")
            max_new = min(int(req_max), room) if req_max else room

            temp = body.get("temperature", args.default_temp)
            top_p = body.get("top_p", args.default_top_p)
            top_k = body.get("top_k", args.default_top_k)
            min_p = body.get("min_p", 0.0)
            rep_p = body.get("repetition_penalty", body.get("rep_p", args.default_rep_p))
            default_pp = args.default_think_pres_p if think_on else args.default_pres_p
            pres_p = body.get("presence_penalty", body.get("pres_p", default_pp))
            freq_p = body.get("frequency_penalty", body.get("freq_p", 0.0))
            rep_sustain = body.get("rep_sustain_range", args.default_rep_sustain_range)
            rep_decay = body.get("rep_decay_range", args.default_rep_decay_range)
            dry_mult = body.get("dry_multiplier", args.default_dry_multiplier)
            dry_base = body.get("dry_base", args.default_dry_base)
            dry_alen = body.get("dry_allowed_length", args.default_dry_allowed_length)
            dry_rng = body.get("dry_range", args.default_dry_range)
            seed = body.get("seed")
            sampler = make_sampler(
                temp,
                top_p,
                top_k,
                min_p,
                rep_p=rep_p,
                pres_p=pres_p,
                freq_p=freq_p,
                rep_sustain_range=rep_sustain,
                rep_decay_range=rep_decay,
                dry_multiplier=dry_mult,
                dry_base=dry_base,
                dry_allowed_length=dry_alen,
                dry_range=dry_rng,
                seed=seed,
            )

            stream = bool(body.get("stream"))
            rid = "chatcmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())

            def sse(delta, finish=None, usage=None):
                o = {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": args.served_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if usage is not None:
                    o["usage"] = usage
                return ("data: " + json.dumps(o, ensure_ascii=False) + "\n\n").encode("utf-8")

            with lock:
                t_req = time.perf_counter()
                t_first = None
                job_kw = dict(
                    input_ids=ids,
                    max_new_tokens=max_new,
                    sampler=sampler,
                    stop_conditions=stop_ids,
                    decode_special_tokens=False,
                )
                if seed is not None:
                    job_kw["seed"] = int(seed)
                job = Job(**job_kw)
                gen.enqueue(job)

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(sse({"role": "assistant", "content": ""}))
                    self.wfile.flush()

                full = ""
                in_think = think_on
                emitted_r = 0
                emitted_c = 0
                holding_tc = False
                finish = "stop"
                n_new = 0
                try:
                    while gen.num_remaining_jobs():
                        for r in gen.iterate():
                            if r.get("error"):
                                raise RuntimeError(str(r["error"]))
                            if r.get("stage") != "streaming":
                                continue
                            if r.get("eos"):
                                if r.get("eos_reason") == "max_new_tokens":
                                    finish = "length"
                            t = r.get("text") or ""
                            if not t:
                                continue
                            if t_first is None:
                                t_first = time.perf_counter()
                            full += t
                            if stream:
                                if in_think:
                                    if "</think>" in full:
                                        k = full.index("</think>")
                                        dr = full[emitted_r:k]
                                        if dr:
                                            self.wfile.write(sse({"reasoning_content": dr}))
                                        emitted_r = k
                                        in_think = False
                                        vis = full[k + len("</think>") :]
                                        if calls_open_tag in vis:
                                            j = vis.index(calls_open_tag)
                                            if j > 0:
                                                self.wfile.write(sse({"content": vis[:j]}))
                                            emitted_c = j
                                            holding_tc = True
                                        elif vis:
                                            self.wfile.write(sse({"content": vis}))
                                            emitted_c = len(vis)
                                    else:
                                        # Hold last 8 chars so partial </think> tag doesn't leak
                                        safe_end = max(emitted_r, len(full) - 8)
                                        if safe_end > emitted_r:
                                            self.wfile.write(
                                                sse({"reasoning_content": full[emitted_r:safe_end]})
                                            )
                                            emitted_r = safe_end
                                else:
                                    k = full.index("</think>") + len("</think>") if "</think>" in full else 0
                                    vis = full[k:]
                                    if not holding_tc:
                                        if calls_open_tag in vis:
                                            j = vis.index(calls_open_tag)
                                            if j > emitted_c:
                                                self.wfile.write(sse({"content": vis[emitted_c:j]}))
                                            emitted_c = j
                                            holding_tc = True
                                        else:
                                            safe_end = max(emitted_c, len(vis) - len(calls_open_tag))
                                            if safe_end > emitted_c:
                                                self.wfile.write(
                                                    sse({"content": vis[emitted_c:safe_end]})
                                                )
                                                emitted_c = safe_end
                                self.wfile.flush()
                    n_new = max(int(job.new_tokens), 0)
                except (BrokenPipeError, ConnectionResetError):
                    gen.cancel(job)
                    return
                except Exception as e:
                    gen.cancel(job)
                    if stream:
                        try:
                            self.wfile.write(sse({"content": f"[server error: {e}]"}, "stop"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except Exception:
                            pass
                        return
                    return self._json(500, {"error": str(e)})

            t_end = time.perf_counter()
            reasoning = ""
            content_raw = full
            if think_on:
                if "</think>" in full:
                    k = full.index("</think>")
                    reasoning = full[:k].replace("<think>", "").strip()
                    content_raw = full[k + len("</think>") :]
                else:
                    # Flush remaining reasoning if unclosed think
                    if stream and len(full) > emitted_r:
                        self.wfile.write(sse({"reasoning_content": full[emitted_r:]}))
                    reasoning = full.replace("<think>", "").strip()
                    content_raw = ""
            content_raw = content_raw.lstrip("\n")
            tcs, vis = parse_dsml_tool_calls(content_raw)
            if stream and not holding_tc and not in_think:
                k = full.index("</think>") + len("</think>") if "</think>" in full else 0
                vis_raw = full[k:]
                if len(vis_raw) > emitted_c:
                    rem = vis_raw[emitted_c:]
                    if calls_open_tag in rem:
                        rem = rem[: rem.index(calls_open_tag)]
                    if rem:
                        self.wfile.write(sse({"content": rem}))

            tc_objs = [
                {
                    "index": i,
                    "id": "call_" + uuid.uuid4().hex[:8],
                    "type": "function",
                    "function": c,
                }
                for i, c in enumerate(tcs)
            ]
            if tc_objs:
                finish = "tool_calls"

            dec_s = max((t_end - (t_first or t_req)), 1e-6)
            usage = {
                "prompt_tokens": n_prompt,
                "completion_tokens": n_new,
                "total_tokens": n_prompt + n_new,
                "accepted_draft_tokens": int(getattr(job, "accepted_draft_tokens", 0)),
                "rejected_draft_tokens": int(getattr(job, "rejected_draft_tokens", 0)),
                "ttft_ms": round(((t_first or t_end) - t_req) * 1000, 1),
                "decode_tok_s": round(n_new / dec_s, 2) if n_new > 1 else 0.0,
            }
            print(
                f"[req] prompt={n_prompt} new={n_new} finish={finish} think={think_on} "
                f"ttft={usage['ttft_ms']}ms dec={usage['decode_tok_s']}tok/s "
                f"draft={usage['accepted_draft_tokens']}/{usage['accepted_draft_tokens']+usage['rejected_draft_tokens']}",
                flush=True,
            )

            if stream:
                if tc_objs:
                    self.wfile.write(sse({"tool_calls": tc_objs}))
                self.wfile.write(sse({}, finish, usage))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                msg = {"role": "assistant", "content": vis if vis else (None if tc_objs else "")}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if tc_objs:
                    msg["tool_calls"] = tc_objs
                self._json(
                    200,
                    {
                        "id": rid,
                        "object": "chat.completion",
                        "created": created,
                        "model": args.served_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                        "usage": usage,
                    },
                )

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[ready] serving {args.served_name} on http://{args.host}:{args.port}/v1", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
