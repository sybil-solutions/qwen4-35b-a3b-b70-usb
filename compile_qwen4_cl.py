#!/usr/bin/env python3
"""Compile b70_qwen4_kernels.cl to Battlemage Xe2 ZEBin (b70_qwen4_kernels.bin) on sero-omarchy
and strictly verify grf_count=128, spill=0, scratch=0, slm=0 for EVERY kernel!
"""
import re, struct, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC  = ROOT / "b70_qwen4_kernels.cl"
OUT  = ROOT / "b70_qwen4_kernels.bin"

def main():
    subprocess.run(["ssh", "-o", "BatchMode=yes", "sero-omarchy", "mkdir -p /tmp/qwen4_cl_build"], check=True)
    subprocess.run(["scp", "-q", str(SRC), "sero-omarchy:/tmp/qwen4_cl_build/b70_qwen4_kernels.cl"], check=True)
    cmd = """docker run --rm --entrypoint /bin/bash -v /tmp/qwen4_cl_build:/work strata-sycl-dev:latest -c '
ocloc compile -file /work/b70_qwen4_kernels.cl -device bmg -output /work/b70_qwen4_kernels \
  -output_no_suffix -options "-cl-std=CL2.0 -cl-mad-enable -cl-no-signed-zeros" \
  -internal_options "-ze-intel-128-GRF-per-thread"
'"""
    print("Compiling b70_qwen4_kernels.cl with ocloc on sero-omarchy...", flush=True)
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "sero-omarchy", cmd], capture_output=True, text=True)
    print(r.stdout, end="")
    if r.returncode != 0:
        print("OCLOC FAILED:\n", r.stderr)
        sys.exit(1)
    subprocess.run(["scp", "-q", "sero-omarchy:/tmp/qwen4_cl_build/b70_qwen4_kernels.bin", str(OUT)], check=True)

    # Verify EVERY kernel in .ze_info
    blob = OUT.read_bytes()
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shnum, e_shstrndx = struct.unpack_from("<HH", blob, 60)
    shstr_off = struct.unpack_from("<Q", blob, e_shoff + e_shstrndx * 64 + 24)[0]
    ze_text = ""
    for i in range(e_shnum):
        sh = e_shoff + i * 64
        nm_off = struct.unpack_from("<I", blob, sh)[0]
        nm_end = blob.index(b"\x00", shstr_off + nm_off)
        if blob[shstr_off + nm_off:nm_end] == b".ze_info":
            off, sz = struct.unpack_from("<QQ", blob, sh + 24)
            ze_text = blob[off:off + sz].decode("utf-8", "ignore")
            break
    main_part = ze_text.split("kernels_misc_info:")[0]
    blocks = main_part.split("  - name:")
    bad = 0
    n_k = 0
    for blk in blocks[1:]:
        nm = blk.splitlines()[0].strip().strip("'\"")
        if nm == "Intel_Symbol_Table_Void_Program":
            continue
        n_k += 1
        g  = int(m.group(1)) if (m := re.search(r"grf_count:\s*(\d+)", blk)) else -1
        sp = max(
            int(m.group(1)) if (m := re.search(r"spill_mem_size:\s*(\d+)", blk)) else 0,
            int(m.group(1)) if (m := re.search(r"spill_size:\s*(\d+)", blk)) else 0,
        )
        sc = int(m.group(1)) if (m := re.search(r"scratch_mem_size:\s*(\d+)", blk)) else 0
        sl = int(m.group(1)) if (m := re.search(r"slm_size:\s*(\d+)", blk)) else 0
        pr = int(m.group(1)) if (m := re.search(r"private_size:\s*(\d+)", blk)) else 0
        ok = (g == 128 and sp == 0 and sc == 0 and sl == 0 and pr == 0)
        print(f"  {'OK  ' if ok else 'FAIL'} {nm:34s} grf={g} spill={sp} scratch={sc} slm={sl} priv={pr}")
        if not ok: bad += 1
    print(f"Total OpenCL kernels verified: {n_k}, binary size: {len(blob)} B")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
