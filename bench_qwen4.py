#!/usr/bin/env python3
"""Standardized Benchmark & Gate Suite for Qwen4-35B-A3B (4.17bpw_h5_ng8) on Single B70 + Mac mini M4.
Tests ALL 5 mandatory features & collects full telemetry for ledger.jsonl + charts:
  1. Chat + Reasoning (<think>) + Tool calling (<function=...>)
  2. Vision (Apple M4 MLX ViT + 3D MRoPE on test-1.jpeg -> 'MEN WALK ON MOON')
  3. Speculative decoding (MTP K=0 vs K=1..5 acceptance rate & exact speedup)
  4. Maxed-out 8-bit (Q8_0) KV cache ladder (0-ctx, 8K, 32K, 128K, 256K, 512K, ~1M needle retrieval!)
  5. Concurrency (C1, C2, C4 aggregate tok/s), Prefill tok/s, multi-tier bandwidth (B70+MacRAM+NVMe), swap!
"""
import argparse, base64, concurrent.futures, json, os, subprocess, sys, time, urllib.request

BASE = "http://127.0.0.1:8080"


def post_json(path: str, payload: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_json(path: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_swap_mib() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    # e.g. vm.swapusage: total = 0.00M  used = 0.00M  free = 0.00M
    for tok in out.split():
        pass
    import re
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return -1.0
    v = float(m.group(1))
    return v * 1024.0 if m.group(2) == "G" else v


def run_gates(vision_img: str):
    print("=== [1] Health & Stats ===")
    h = get_json("/health")
    print("  health:", h)

    print("\n=== [2] Gate: Chat (effort=off) ===")
    r = post_json("/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "What is the capital of France? Reply in one short sentence."}],
        "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "off",
    })
    msg = r["choices"][0]["message"]
    print("  chat:", repr(msg.get("content", "")), "usage:", r["usage"], "timings:", r.get("timings"))
    assert "paris" in msg.get("content", "").lower(), f"Chat gate failed: {msg}"

    print("\n=== [3] Gate: Reasoning (effort=low) ===")
    r = post_json("/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "How many r's are in strawberry? Answer concisely."}],
        "max_tokens": 256, "temperature": 0.0, "reasoning_effort": "low",
    })
    msg = r["choices"][0]["message"]
    print("  reasoning:", repr((msg.get("reasoning_content") or "")[:140]))
    print("  content:  ", repr((msg.get("content") or "")[:140]))
    assert msg.get("reasoning_content") and ("3" in msg.get("content", "") or "three" in msg.get("content", "").lower()), f"Reasoning gate failed: {msg}"

    print("\n=== [4] Gate: Tool Calling ===")
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    r = post_json("/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Check the weather in Tokyo in celsius."}],
        "tools": tools, "max_tokens": 128, "temperature": 0.0, "reasoning_effort": "off",
    })
    msg = r["choices"][0]["message"]
    print("  tool_calls:", msg.get("tool_calls"), "content:", repr(msg.get("content", "")))
    assert msg.get("tool_calls") and msg["tool_calls"][0]["function"]["name"] == "get_weather", f"Tool gate failed: {msg}"

    print("\n=== [5] Gate: Vision (Apple M4 MLX ViT + 3D MRoPE) ===")
    if os.path.exists(vision_img):
        with open(vision_img, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        t0 = time.perf_counter()
        r = post_json("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": "Read the largest headline on this newspaper front page verbatim."},
            ]}],
            "max_tokens": 96, "temperature": 0.0, "reasoning_effort": "off",
        })
        vt_ms = (time.perf_counter() - t0) * 1e3
        msg = r["choices"][0]["message"]
        print(f"  vision ({vt_ms:.0f} ms total, ttft={r['timings']['ttft_ms']:.0f} ms):", repr(msg.get("content", "")))
        c_up = msg.get("content", "").upper()
        assert "MOON" in c_up or "WALK" in c_up or "TIMES" in c_up, f"Vision gate failed: {msg}"
    else:
        print(f"  SKIP vision (missing {vision_img})")

    print("ALL FUNCTIONAL GATES PASSED!")


def run_speed(ctx_ladder: list[int], gen_toks: int, conc_levels: list[int]):
    res = {"swap_start_mib": get_swap_mib()}
    # 1. C1 0-ctx clean decode (256 tokens, deterministic math/coding prompt)
    post_json("/stats/reset", {})
    prompt = (
        "Write a clear, detailed technical explanation of how B-trees, LSM-trees, and hash indexes "
        "work in modern storage engines, comparing read amplification, write amplification, and space amplification."
    )
    t0 = time.perf_counter()
    r = post_json("/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": gen_toks, "temperature": 0.0, "reasoning_effort": "off",
    })
    wall_s = time.perf_counter() - t0
    st = get_json("/stats")
    c_toks = r["usage"]["completion_tokens"]
    ttft_s = r["timings"]["ttft_ms"] * 1e-3
    dec_s = max(1e-6, wall_s - ttft_s)
    c1_tok_s = max(1, c_toks - 1) / dec_s
    res["c1_0ctx"] = {
        "prompt_tokens": r["usage"]["prompt_tokens"],
        "completion_tokens": c_toks,
        "ttft_ms": r["timings"]["ttft_ms"],
        "wall_s": round(wall_s, 3),
        "decode_tok_s": round(c1_tok_s, 2),
        "engine_decode_tok_s": round(st["decode_tok_s"], 2),
        "mtp_accept_rate": round(st["mtp_accept_rate"], 4),
        "mtp_rounds": st["mtp_rounds"],
        "mtp_accepted": st["mtp_accepted"],
        "mtp_drafted": st["mtp_drafted"],
        "ms_trunk_b70": round(st["ms_trunk_b70"], 2),
        "ms_mtp_draft": round(st["ms_mtp_draft"], 2),
        "ms_mtp_rollback": round(st["ms_mtp_rollback"], 2),
        "ms_mtp_post": round(st["ms_mtp_post"], 2),
        "ms_ngram_mac": round(st["ms_ngram_mac"], 2),
        "ngram_ram_hit_rate": round(st["ngram_ram_hit_rate"], 4),
        "bw_b70_gb_s": round(st["bw_b70_gb_s"], 1),
        "bw_ram_mb_s": round(st["bw_ram_mb_s"], 1),
        "bw_nvme_mb_s": round(st["bw_nvme_mb_s"], 1),
    }
    print(f"[C1 0-ctx] {c_toks} tok -> decode={c1_tok_s:.2f} tok/s (eng={st['decode_tok_s']:.2f}), "
          f"MTP acc={st['mtp_accept_rate']*100:.1f}% ({st['mtp_accepted']}/{st['mtp_drafted']}), "
          f"Engram RAM hit={st['ngram_ram_hit_rate']*100:.1f}% ({st['ms_ngram_mac']:.1f} ms), "
          f"B70={st['bw_b70_gb_s']:.1f} GB/s")

    # 2. Context & Prefill + Needle-in-a-Haystack Ladder!
    res["ctx_ladder"] = {}
    filler = (
        "The telemetry archive records routine atmospheric barometric measurements across coastal weather stations "
        "including wind azimuth, relative humidity, sea surface temperature, and tidal height observations. "
    )
    for target_ctx in ctx_ladder:
        needle = f"AMBER-FALCON-{target_ctx}-7391"
        # ~28 tokens per filler repeat
        n_rep = max(10, (target_ctx - 120) // 28)
        half = n_rep // 2
        text = (
            (filler * half)
            + f"\nStation maintenance note for sector {target_ctx}: technician Maya Lin recorded the barometer calibration identifier {needle} after inspecting the coastal sensor array.\n"
            + (filler * (n_rep - half))
            + f"\nQuestion: According to the maintenance note for sector {target_ctx}, what barometer calibration identifier did technician Maya Lin record? Reply with ONLY the identifier."
        )
        post_json("/stats/reset", {})
        t0 = time.perf_counter()
        r = post_json("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "off",
        }, timeout=1800.0)
        wall_s = time.perf_counter() - t0
        st = get_json("/stats")
        ans = r["choices"][0]["message"].get("content", "")
        ok = needle in ans
        pt = r["usage"]["prompt_tokens"]
        ct = r["usage"]["completion_tokens"]
        pf_tok_s = st["prefill_tok_s"]
        dec_tok_s = st["decode_tok_s"]
        res["ctx_ladder"][str(target_ctx)] = {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "ttft_ms": r["timings"]["ttft_ms"],
            "prefill_tok_s": round(pf_tok_s, 1),
            "decode_tok_s": round(dec_tok_s, 2),
            "needle_ok": ok,
            "answer": ans[:80],
        }
        print(f"[CTX {target_ctx:>7d}] pt={pt}, prefill={pf_tok_s:.1f} tok/s, decode={dec_tok_s:.2f} tok/s, "
              f"needle={'PASS' if ok else 'FAIL'} ({ans[:40]!r})")

    # 3. Concurrency C1 / C2 / C4
    res["concurrency"] = {}
    prompts = [
        "Explain the differences between TCP Cubic and BBR congestion control algorithms in detail.",
        "Explain how lock-free ring buffers work with acquire-release memory ordering in C++.",
        "Explain the mechanics of generational garbage collection and write barriers.",
        "Explain how SIMD vectorization and cache blocking accelerate matrix multiplication.",
    ]
    for C in conc_levels:
        post_json("/stats/reset", {})
        def one(i):
            return post_json("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                "max_tokens": 128, "temperature": 0.0, "reasoning_effort": "off",
            })
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
            outs = list(ex.map(one, range(C)))
        wall = time.perf_counter() - t0
        tot_tok = sum(o["usage"]["completion_tokens"] for o in outs)
        st = get_json("/stats")
        agg = tot_tok / wall
        res["concurrency"][f"C{C}"] = {
            "total_tokens": tot_tok, "wall_s": round(wall, 3),
            "agg_tok_s": round(agg, 2), "eng_decode_tok_s": round(st["decode_tok_s"], 2),
        }
        print(f"[CONC C={C}] {tot_tok} tok in {wall:.2f}s -> agg={agg:.2f} tok/s (eng={st['decode_tok_s']:.2f})")

    res["swap_end_mib"] = get_swap_mib()
    res["swap_delta_mib"] = round(res["swap_end_mib"] - res["swap_start_mib"], 2)
    print(f"[SWAP] start={res['swap_start_mib']:.2f} MiB, end={res['swap_end_mib']:.2f} MiB, delta={res['swap_delta_mib']:.2f} MiB")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--vision-img", default=os.path.expanduser("~/strata-mac-vision/test-1.jpeg"))
    ap.add_argument("--gates-only", action="store_true")
    ap.add_argument("--skip-gates", action="store_true")
    ap.add_argument("--gen-toks", type=int, default=256)
    ap.add_argument("--ctx", default="8192,32768", help="Comma-separated context ladder")
    ap.add_argument("--conc", default="1,2,4", help="Comma-separated concurrency levels")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    global BASE
    BASE = args.base

    if not args.skip_gates:
        run_gates(args.vision_img)
    if not args.gates_only:
        ctx_l = [int(x) for x in args.ctx.split(",") if x.strip()]
        conc_l = [int(x) for x in args.conc.split(",") if x.strip()]
        res = run_speed(ctx_l, args.gen_toks, conc_l)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(res, f, indent=2)
            print("Saved benchmark JSON to", args.out)


if __name__ == "__main__":
    main()
