#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw on Mac Studio M4 Max.

Runs on dedicated port :8897 (leaving oMLX Qwen4 on :8895 100% untouched).
Supports DeepSeek-V4.1-Flash-1214 chat_template.jinja, thinking ON/OFF, DSML tool calls,
streaming SSE, and live throughput metrics.
"""
import argparse
import json
import os
import queue
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
from engine import DeepSeek1214MacEngine

DSML = "\uff5cDSML\uff5c"
CALLS_RE = re.compile(rf"<{DSML}\s+calls>(.*?)</{DSML}\s+calls>", re.S)
INVOKE_RE = re.compile(rf'<{DSML}\s+invoke\s+name="([^"]+)">(.*?)</{DSML}\s+invoke>', re.S)
PARAM_RE = re.compile(
    rf'<{DSML}\s+parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?>(.*?)</{DSML}\s+parameter>',
    re.S,
)


def parse_dsml_tool_calls(text: str):
    calls = []
    for block in CALLS_RE.finditer(text):
        for inv in INVOKE_RE.finditer(block.group(1)):
            name, body = inv.group(1), inv.group(2)
            argsd = {}
            for pm in PARAM_RE.finditer(body):
                pname, is_str, raw_val = pm.group(1), pm.group(2), pm.group(3)
                if is_str == "true":
                    val = raw_val
                else:
                    try:
                        val = json.loads(raw_val.strip())
                    except Exception:
                        val = raw_val.strip()
                argsd[pname] = val
            calls.append({"name": name, "arguments": json.dumps(argsd)})
    return calls, CALLS_RE.sub("", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--engram-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8897)
    ap.add_argument("--mode", default="optimized", choices=("baseline", "optimized"))
    ap.add_argument("--resident-layers", type=int, default=None)
    ap.add_argument("--paged-slots", type=int, default=None)
    ap.add_argument("--max-active-gib", type=float, default=60.0)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--mtp-conf", type=float, default=0.5)
    ap.add_argument("--default-dry-multiplier", type=float, default=0.8)
    ap.add_argument("--default-dry-base", type=float, default=1.75)
    ap.add_argument("--default-dry-allowed-length", type=int, default=3)
    ap.add_argument("--default-dry-range", type=int, default=1024)
    ap.add_argument("--default-pres-p", type=float, default=0.0)
    ap.add_argument("--default-think-pres-p", type=float, default=1.2)
    ap.add_argument("--default-rep-sustain-range", type=int, default=512)
    ap.add_argument("--default-rep-decay-range", type=int, default=256)
    ap.add_argument("--served-name", default="DeepSeek-V4.1-Flash-1214-EXL3-1.50bpw-Mac")
    args = ap.parse_args()

    import mlx.core as mx
    mx.set_cache_limit(2 * 1024**3)
    eng = DeepSeek1214MacEngine(
        args.pack_dir,
        args.engram_dir,
        mode=args.mode,
        resident_layers=args.resident_layers,
        paged_slots=args.paged_slots,
        max_active_gib=args.max_active_gib,
        use_mtp=args.mtp,
        mtp_conf=args.mtp_conf,
    )

    tmpl_src = (Path(args.pack_dir) / "chat_template.jinja").read_text(encoding="utf-8")
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(tmpl_src)

    stop_ids = set()
    for s in ("<\uff5cend\u2581of\u2581sentence\uff5c>", "<|endoftext|>"):
        tid = eng.tok.token_to_id(s)
        if tid is not None:
            stop_ids.add(int(tid))

    # Main thread owns all MLX Metal streams; HTTP threads submit jobs to this queue
    job_q: queue.Queue = queue.Queue()

    def run_on_gpu(prompt_ids, gen_kw):
        ev = threading.Event()
        box = {}
        job_q.put((prompt_ids, gen_kw, ev, box))
        ev.wait()
        if "err" in box:
            raise box["err"]
        return box["res"]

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
                                "owned_by": "mlx-exl3-mac",
                                "resident_layers": eng.actual_resident,
                            }
                        ],
                    },
                )
            if self.path in ("/health", "/"):
                return self._json(
                    200,
                    {
                        "status": "ok",
                        "mode": args.mode,
                        "resident_layers": eng.actual_resident,
                        "paged_layers": len(eng.paged_layers),
                        "paged_slots": eng.paged_layers[0].slots if eng.paged_layers else 0,
                        "mtp": eng.mtp is not None,
                        "dry": {
                            "multiplier": args.default_dry_multiplier,
                            "base": args.default_dry_base,
                            "allowed_length": args.default_dry_allowed_length,
                            "range": args.default_dry_range,
                        },
                        "pres_p": args.default_pres_p,
                        "think_pres_p": args.default_think_pres_p,
                        "model": args.served_name,
                    },
                )
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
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
            if "enable_thinking" not in ctk and "thinking" not in ctk and "thinking_mode" not in ctk:
                ctk["enable_thinking"] = False
            think_on = bool(ctk.get("thinking", ctk.get("enable_thinking", False)))
            ctk["thinking"] = think_on
            ctk["enable_thinking"] = think_on
            prompt = tmpl.render(messages=msgs, tools=tools, add_generation_prompt=True, **ctk)
            prompt_ids = eng.tok.encode(prompt, add_special_tokens=False).ids
            max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
            temp = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20))
            default_pp = args.default_think_pres_p if think_on else args.default_pres_p
            gen_kw = dict(
                max_new_tokens=max_new,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=float(body.get("presence_penalty", body.get("pres_p", default_pp))),
                rep_sustain_range=int(body.get("rep_sustain_range", args.default_rep_sustain_range)),
                rep_decay_range=int(body.get("rep_decay_range", args.default_rep_decay_range)),
                dry_multiplier=float(body.get("dry_multiplier", args.default_dry_multiplier)),
                dry_base=float(body.get("dry_base", args.default_dry_base)),
                dry_allowed_length=int(body.get("dry_allowed_length", args.default_dry_allowed_length)),
                dry_range=int(body.get("dry_range", args.default_dry_range)),
                stop_ids=stop_ids,
            )
            stream = bool(body.get("stream"))
            rid = "chatcmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())

            if stream:
                tok_q: queue.Queue = queue.Queue()
                think_end_id = eng.tok.token_to_id("</think>")
                t_req_start = time.perf_counter()
                tok_count = [0]
                t_first_tok = [None]
                seen_think_end = [not think_on]

                def _on_tok(tid: int):
                    tok_count[0] += 1
                    if not seen_think_end[0] and think_end_id is not None and tid == think_end_id:
                        seen_think_end[0] = True
                        el = time.perf_counter() - (t_first_tok[0] or t_req_start)
                        print(f"[gen] </think> at tok={tok_count[0]} dec={tok_count[0]/max(el,1e-6):.2f}tok/s elapsed={time.perf_counter()-t_req_start:.0f}s", flush=True)
                    if t_first_tok[0] is None:
                        t_first_tok[0] = time.perf_counter()
                    elif tok_count[0] % 512 == 0:
                        el = time.perf_counter() - t_first_tok[0]
                        ph = "HTML" if seen_think_end[0] else "THINK"
                        print(
                            f"[gen] tok={tok_count[0]} phase={ph} dec={tok_count[0]/max(el,1e-6):.2f}tok/s "
                            f"elapsed={time.perf_counter()-t_req_start:.0f}s",
                            flush=True,
                        )
                    tok_q.put(tid)

                gen_kw["on_token"] = _on_tok
                ev = threading.Event()
                box = {}
                job_q.put((prompt_ids, gen_kw, ev, box))

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                in_think = think_on
                reason_toks = 0
                pending_ids: list[int] = []
                prev_anchor: list[int] = []
                sent_role = False

                def _emit_delta(delta_obj: dict):
                    nonlocal sent_role
                    if not sent_role:
                        delta_obj = {"role": "assistant", **delta_obj}
                        sent_role = True
                    pkt = {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": args.served_name,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    }
                    self.wfile.write(("data: " + json.dumps(pkt, ensure_ascii=False) + "\n\n").encode())
                    self.wfile.flush()

                def _handle_tok(tid: int):
                    nonlocal in_think, reason_toks, prev_anchor
                    if in_think and think_end_id is not None and tid == think_end_id:
                        in_think = False
                        pending_ids.clear()
                        prev_anchor = []
                        return
                    if in_think:
                        reason_toks += 1
                    pending_ids.append(tid)
                    base_text = eng.tok.decode(prev_anchor, skip_special_tokens=True) if prev_anchor else ""
                    full_text = eng.tok.decode(prev_anchor + pending_ids, skip_special_tokens=True)
                    if full_text.endswith("\ufffd") and len(pending_ids) < 6:
                        return
                    piece = full_text[len(base_text):]
                    prev_anchor = [pending_ids[-1]]
                    pending_ids.clear()
                    if piece:
                        _emit_delta({"reasoning_content": piece} if in_think else {"content": piece})

                while True:
                    try:
                        tid = tok_q.get(timeout=0.05)
                        _handle_tok(tid)
                        while True:
                            try:
                                _handle_tok(tok_q.get_nowait())
                            except queue.Empty:
                                break
                    except queue.Empty:
                        if ev.is_set():
                            break
                while True:
                    try:
                        _handle_tok(tok_q.get_nowait())
                    except queue.Empty:
                        break

                if "err" in box:
                    raise box["err"]
                res = box["res"]
                print(
                    f"[req] prompt={res['prompt_tokens']} new={res['completion_tokens']} reason={reason_toks} "
                    f"finish={res['finish_reason']} think={think_on} ttft={res['ttft_s']*1000:.1f}ms "
                    f"dec={res['decode_tok_s']:.2f}tok/s draft={res.get('draft_accepted',0)}/{res.get('draft_proposed',0)} "
                    f"peak={res['mlx_peak_gib']:.2f}GiB",
                    flush=True,
                )
                usage = {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    "completion_tokens_details": {"reasoning_tokens": reason_toks},
                    "ttft_s": round(res["ttft_s"], 3),
                    "decode_tok_s": round(res["decode_tok_s"], 3),
                    "draft_accepted": res.get("draft_accepted", 0),
                    "draft_proposed": res.get("draft_proposed", 0),
                    "mlx_peak_gib": round(res["mlx_peak_gib"], 2),
                    "resident_layers": eng.actual_resident,
                }
                o2 = {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": args.served_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                    "usage": usage,
                }
                self.wfile.write(("data: " + json.dumps(o2, ensure_ascii=False) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            res = run_on_gpu(prompt_ids, gen_kw)

            full = eng.tok.decode(res["tokens"], skip_special_tokens=False)
            reasoning = ""
            content_raw = full
            if think_on and "</think>" in full:
                k = full.index("</think>")
                reasoning = full[:k].replace("<think>", "").strip()
                content_raw = full[k + len("</think>") :]
            content_raw = content_raw.lstrip("\n")
            tcs, vis = parse_dsml_tool_calls(content_raw)
            tc_objs = [
                {"index": i, "id": "call_" + uuid.uuid4().hex[:8], "type": "function", "function": c}
                for i, c in enumerate(tcs)
            ]
            finish = "tool_calls" if tc_objs else res["finish_reason"]
            usage = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                "ttft_s": round(res["ttft_s"], 3),
                "decode_tok_s": round(res["decode_tok_s"], 3),
                "draft_accepted": res.get("draft_accepted", 0),
                "draft_proposed": res.get("draft_proposed", 0),
                "mlx_peak_gib": round(res["mlx_peak_gib"], 2),
                "resident_layers": eng.actual_resident,
            }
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
    t_http = threading.Thread(target=srv.serve_forever, daemon=True)
    t_http.start()
    print(f"[ready] Mac Studio serving {args.served_name} ({args.mode}) on http://{args.host}:{args.port}/v1", flush=True)
    while True:
        prompt_ids, gen_kw, ev, box = job_q.get()
        try:
            box["res"] = eng.generate(prompt_ids, **gen_kw)
        except Exception as e:
            box["err"] = e
        finally:
            ev.set()


if __name__ == "__main__":
    main()
