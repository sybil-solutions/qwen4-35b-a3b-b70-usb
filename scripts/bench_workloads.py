#!/usr/bin/env python3
"""Multi-workload DFlash2/MTP decode benchmark (Code, Math+Reasoning, C++, Warm Prose)."""
import argparse, concurrent.futures, json, time, urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--out", default="bench_workloads.json")
    ap.add_argument("--conc", default="2,4", help="Comma-separated mixed concurrency levels, e.g. 2,4 or 2,4,8")
    ap.add_argument("--only-conc", action="store_true", help="Run only concurrent mixed tests")
    args = ap.parse_args()
    base = args.base

    def post(p, d):
        req = urllib.request.Request(
            base + p, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())

    def get(p):
        with urllib.request.urlopen(base + p, timeout=30) as r:
            return json.loads(r.read())

    cases = [
        ("code_quicksort", "Write a clean Python function to implement quicksort with type hints, edge-case handling, and a brief docstring.", "off", 256),
        ("math_gsm8k_think", "A bakery bakes 48 loaves of bread every morning. They sell 3/4 of them by noon, then bake 20 more loaves in the afternoon, and sell 70% of all remaining loaves before closing. How many loaves are left at closing? Show your work.", "low", 384),
        ("code_cpp_ringbuf", "Write a clean C++17 single-producer single-consumer lock-free ring buffer class template using std::atomic with acquire-release semantics.", "off", 256),
        ("prose_btrees_warm", "Write a clear, detailed technical explanation of how B-trees, LSM-trees, and hash indexes work in modern storage engines, comparing read amplification, write amplification, and space amplification.", "off", 256),
    ]
    out = {}
    if not args.only_conc:
        for name, prompt, eff, mt in cases:
            post("/stats/reset", {})
            t0 = time.perf_counter()
            r = post("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": mt,
                "temperature": 0.0,
                "reasoning_effort": eff,
            })
            wall = time.perf_counter() - t0
            st = get("/stats")
            ct = r["usage"]["completion_tokens"]
            ttft = r["timings"]["ttft_ms"] * 1e-3
            dec = max(1, ct - 1) / max(1e-6, wall - ttft)
            rnds = max(1, st["mtp_rounds"])
            al = 1.0 + (st["mtp_accepted"] / rnds)
            out[name] = {
                "toks": ct,
                "dec_tok_s": round(dec, 2),
                "eng_tok_s": round(st["decode_tok_s"], 2),
                "AL": round(al, 2),
                "accepted": st["mtp_accepted"],
                "drafted": st["mtp_drafted"],
                "rounds": st["mtp_rounds"],
                "ms_trunk_rnd": round(st["ms_trunk_b70"] / rnds, 2),
                "ms_draft_rnd": round(st["ms_mtp_draft"] / rnds, 2),
                "ms_eng_rnd": round(st["ms_ngram_mac"] / rnds, 2),
                "ram_hit": round(st["ngram_ram_hit_rate"], 3),
            }
            print(
                f"[{name:18s}] {ct:3d} tok | dec={dec:6.2f} tok/s (eng={st['decode_tok_s']:6.2f}) "
                f"| AL={al:.2f} ({st['mtp_accepted']}/{st['mtp_drafted']}) "
                f"| trunk={out[name]['ms_trunk_rnd']:.2f}ms draft={out[name]['ms_draft_rnd']:.2f}ms "
                f"eng={out[name]['ms_eng_rnd']:.2f}ms (ram={out[name]['ram_hit']*100:.0f}%)",
                flush=True,
            )

    # Mixed Concurrent Benchmarks (C2, C4, C8: cycling Code, Math, C++, Prose!)
    mixed_pool = [
        ("Write a clean Python function to implement quicksort with type hints, edge-case handling, and a brief docstring.", "off", 256),
        ("A bakery bakes 48 loaves of bread every morning. They sell 3/4 of them by noon, then bake 20 more loaves in the afternoon, and sell 70% of all remaining loaves before closing. How many loaves are left at closing? Show your work.", "low", 256),
        ("Write a clean C++17 single-producer single-consumer lock-free ring buffer class template using std::atomic with acquire-release semantics.", "off", 256),
        ("Write a clear, detailed technical explanation of how B-trees, LSM-trees, and hash indexes work in modern storage engines, comparing read amplification, write amplification, and space amplification.", "off", 256),
        ("Implement a Python LRU cache class using collections.OrderedDict with get, put, and capacity eviction, plus unit tests.", "off", 256),
        ("Solve step by step: A train leaves Station A at 9:00 AM traveling at 72 km/h. Another train leaves Station B 360 km away at 10:00 AM traveling toward Station A at 108 km/h. At what time and distance from A do they meet?", "low", 256),
        ("Write a Rust struct implementing a fixed-capacity ring buffer with push, pop, len, and iterator support without unsafe code.", "off", 256),
        ("Explain how modern NVMe SSDs implement wear leveling, garbage collection, over-provisioning, and TRIM commands.", "off", 256),
    ]
    conc_levels = [int(x) for x in args.conc.split(",") if x.strip()]
    for C in conc_levels:
        post("/stats/reset", {})
        t0 = time.perf_counter()
        def run_one(i):
            pr, eff, mt = mixed_pool[i % len(mixed_pool)]
            return post("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": pr}],
                "max_tokens": mt,
                "temperature": 0.0,
                "reasoning_effort": eff,
            })
        with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
            res = list(ex.map(run_one, range(C)))
        wall = time.perf_counter() - t0
        st = get("/stats")
        tot_tok = sum(r["usage"]["completion_tokens"] for r in res)
        wall_tps = tot_tok / max(1e-6, wall)
        rnds = max(1, st["mtp_rounds"])
        al = 1.0 + (st["mtp_accepted"] / rnds)
        key = f"C{C}_mixed"
        out[key] = {
            "toks": tot_tok,
            "wall_tok_s": round(wall_tps, 2),
            "eng_tok_s": round(st["decode_tok_s"], 2),
            "AL": round(al, 2),
            "accepted": st["mtp_accepted"],
            "drafted": st["mtp_drafted"],
            "rounds": st["mtp_rounds"],
            "ram_hit": round(st["ngram_ram_hit_rate"], 3),
        }
        print(
            f"[{key:18s}] {tot_tok:4d} tok in {wall:5.2f}s | wall={wall_tps:6.2f} tok/s (eng={st['decode_tok_s']:6.2f}) "
            f"| AL={al:.2f} ({st['mtp_accepted']}/{st['mtp_drafted']}) | ram={st['ngram_ram_hit_rate']*100:.0f}%",
            flush=True,
        )

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved workloads JSON to", args.out, flush=True)


if __name__ == "__main__":
    main()
