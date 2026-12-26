#!/usr/bin/env python3
import argparse, concurrent.futures, json, time, urllib.request

POOL = [
    ("Write a clean Python function to implement quicksort with type hints, edge-case handling, and a brief docstring.", "off", 256),
    ("A bakery bakes 48 loaves of bread every morning. They sell 3/4 of them by noon, then bake 20 more loaves in the afternoon, and sell 70% of all remaining loaves before closing. How many loaves are left at closing? Show your work.", "low", 256),
    ("Write a clean C++17 single-producer single-consumer lock-free ring buffer class template using std::atomic with acquire-release semantics.", "off", 256),
    ("Write a clear, detailed technical explanation of how B-trees, LSM-trees, and hash indexes work in modern storage engines, comparing read amplification, write amplification, and space amplification.", "off", 256),
    ("Implement a Python LRU cache class using collections.OrderedDict with get, put, and capacity eviction, plus unit tests.", "off", 256),
    ("Solve step by step: A train leaves Station A at 9:00 AM traveling at 72 km/h. Another train leaves Station B 360 km away at 10:00 AM traveling toward Station A at 108 km/h. At what time and distance from A do they meet?", "low", 256),
    ("Write a Rust struct implementing a fixed-capacity ring buffer with push, pop, len, and iterator support without unsafe code.", "off", 256),
    ("Explain how modern NVMe SSDs implement wear leveling, garbage collection, over-provisioning, and TRIM commands.", "off", 256),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--conc", default="2,4,8")
    args = ap.parse_args()
    base = args.base

    def post(p, d):
        req = urllib.request.Request(base + p, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())

    def get(p):
        with urllib.request.urlopen(base + p, timeout=30) as r:
            return json.loads(r.read())

    for C in [int(x) for x in args.conc.split(",") if x.strip()]:
        post("/stats/reset", {})
        t0 = time.perf_counter()
        def run1(i):
            pr, eff, mt = POOL[i % len(POOL)]
            return post("/v1/chat/completions", {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": pr}],
                "max_tokens": mt,
                "temperature": 0.0,
                "reasoning_effort": eff,
            })
        with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
            res = list(ex.map(run1, range(C)))
        wall = (time.perf_counter() - t0) * 1e3
        st = get("/stats")
        toks = sum(r["usage"]["completion_tokens"] for r in res)
        rnds = max(1, st["mtp_rounds"])
        al = 1.0 + st["mtp_accepted"] / rnds
        slots_ms = sorted(int(r.get("timings", {}).get("total_ms", 0)) for r in res)
        print(
            f"C{C}: {toks:4d} tok | wall={wall:6.1f}ms ({toks*1e3/wall:6.2f} tok/s) | eng={st['decode_tok_s']:6.2f} "
            f"| pf={st['ms_prefill_total']:5.1f}ms dec={st['ms_decode_total']:6.1f}ms "
            f"trunk={st['ms_trunk_b70']:6.1f}ms draft={st['ms_mtp_draft']:5.1f}ms post={st['ms_mtp_post']:4.1f}ms "
            f"eng_mac={st['ms_ngram_mac']:4.1f}ms | slot_rnds={rnds} AL={al:.2f} | slots_ms={slots_ms}",
            flush=True,
        )

if __name__ == "__main__":
    main()
