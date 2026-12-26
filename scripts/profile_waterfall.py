#!/usr/bin/env python3
"""Run exact per-sublayer hardware waterfall profiler on single B70 for M=1, 4, 8, 256, 512!"""
import ctypes, os, sys

def main():
    b70_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lib = ctypes.CDLL(os.path.join(b70_dir, "libqwen4.dylib"))
    lib.qw4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.qw4_create.restype = ctypes.c_void_p
    lib.qw4_destroy.argtypes = [ctypes.c_void_p]
    lib.qw4_profile_waterfall.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

    manifest = os.path.join(b70_dir, "qwen4_manifest.bin").encode()
    libusb = b"/Users/sero/tinygrad/.venv/lib/python3.12/site-packages/libusb_package/libusb-1.0.dylib"
    h = lib.qw4_create(manifest, libusb, 1048576, 4096)
    if not h:
        sys.exit(1)
    try:
        for M, pos in [(1, 0), (4, 0), (8, 0), (8, 32768), (16, 0), (32, 0), (48, 0), (512, 0), (512, 32768)]:
            lib.qw4_profile_waterfall(h, M, pos)
    finally:
        lib.qw4_destroy(h)

if __name__ == "__main__":
    main()
