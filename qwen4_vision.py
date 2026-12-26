#!/usr/bin/env python3
"""Native Apple Silicon (MLX Metal GPU) Vision Tower for Qwen4-35B-A3B (model.visual.*).
Loads directly from model-00003-of-00003.safetensors with ZERO B70 VRAM usage and ZERO duplicate disk files!
Matches exllamav3 Qwen3VLVisionModel / Qwen4MoeVisionModel exactly:
  - Qwen2VLImageProcessorFast smart resize (patch=16, spatial_merge=2 -> factor=32, min=65536, max=16777216)
  - 3D patch_embed.proj [1152, 3, 2, 16, 16] + bilinear pos_embed [2304, 1152] (48x48)
  - 27 ViT blocks (hidden=1152, heads=16, head_dim=72, intermediate=4304 [EXL3 K=6 padded 4352], 2D NEOX RoPE, GELU-tanh)
  - Spatial 2x2 merger (4608 -> 4608 -> 2048, EXL3 K=6)
  - Exact 3D MRoPE position IDs generator for interleaved section [11, 11, 10]!
"""
from __future__ import annotations
import base64, io, json, math, os, time
import numpy as np
from PIL import Image
import mlx.core as mx
import mlx.nn as nn
from safetensors import safe_open

MUL1_C = 0x83DCD12D
_K_INV = float(np.frombuffer(np.uint16(0x1EEE).tobytes(), dtype=np.float16)[0])
_K_BIAS = float(np.frombuffer(np.uint16(0xC931).tobytes(), dtype=np.float16)[0])

def _build_mul1_lut() -> np.ndarray:
    s = np.arange(65536, dtype=np.uint64)
    p = (s * np.uint64(MUL1_C)) & np.uint64(0xFFFFFFFF)
    bs = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + ((p >> 24) & 255)
    h = (1024 + bs).astype(np.float32)
    return (h * _K_INV + _K_BIAS).astype(np.float16).astype(np.float32)

_MUL1_LUT = None

def _fwht128_np(x: np.ndarray) -> np.ndarray:
    # x: (..., 128) float32 -> orthonormal FWHT128
    orig = x.shape
    y = x.reshape(-1, 128).copy()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return (y.reshape(orig) * (128.0 ** -0.5))

def reconstruct_exl3_k6(trellis_i16: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """Reconstruct EXL3 K=6 mul1 weight matrix -> (out_features, in_features) float16!
    trellis_i16: [K/16, N/16, 96] int16 (= 48 uint32 words per 16x16 tile).
    Exact match to exllamav3 reconstruct_tile<6, 2> + suh/svh Hadamard!
    """
    global _MUL1_LUT
    if _MUL1_LUT is None:
        _MUL1_LUT = _build_mul1_lut()
    tk, tn, w16 = trellis_i16.shape
    assert w16 == 96, f"Expected K=6 (96 u16/tile), got {w16}"
    K_dim, N_dim = tk * 16, tn * 16
    # View as [tk*tn, 48] uint32
    tr = np.ascontiguousarray(trellis_i16).view(np.uint32).reshape(tk * tn, 48)
    # 256 symbols per tile, 6 bits each, big-endian within 32-bit word stream!
    # Unpack all 256 16-bit states vectorized across all tiles T = tk*tn:
    T = tr.shape[0]
    t_idx = np.arange(256, dtype=np.int32)
    b1 = (t_idx + 1) * 6 + 256 * 6
    b0 = b1 - 16
    i0 = (b0 // 32) % 48
    i1 = ((b1 - 1) // 32) % 48
    s0 = ((b1 - 1) // 32 + 1) * 32 - b1
    a = tr[:, i0]  # [T, 256] u32
    b = tr[:, i1]  # [T, 256] u32
    merged = (a.astype(np.uint64) << np.uint64(32)) | b.astype(np.uint64)
    states = ((merged >> s0.astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint16)
    vals = _MUL1_LUT[states]  # [T, 256] fp32

    # Map EXL3 tile index t = (lane_id << 3) + u -> (r, c) in 16x16!
    # From reconstruct.cu: lane_id = 0..31 -> c_lo = lane_id >> 2 (0..7), tm = lane_id & 3 (0..3)
    # u=0..3 -> c = c_lo, u=4..7 -> c = c_lo + 8; rows = [2*tm, 2*tm+1, 2*tm+8, 2*tm+9]
    lane = t_idx >> 3
    u    = t_idx & 7
    c_lo = lane >> 2
    tm   = lane & 3
    c_map = c_lo + (u >> 2) * 8
    r_off = np.array([0, 1, 8, 9], dtype=np.int32)[u & 3]
    r_map = tm * 2 + r_off

    W_tiles = np.empty((T, 16, 16), dtype=np.float32)
    W_tiles[:, r_map, c_map] = vals
    # Reshape [tk, tn, 16, 16] -> [K_dim, N_dim]
    W = W_tiles.reshape(tk, tn, 16, 16).transpose(0, 2, 1, 3).reshape(K_dim, N_dim)
    # Apply input & output 128-point Hadamard + suh / svh signs!
    # Forward is: y = ((x * suh) @ H) @ W_q @ H * svh => W_eff = diag(suh) @ H @ W_q @ H @ diag(svh)
    # Apply H along N (cols): W = fwht128(W) * svh
    W = _fwht128_np(W.reshape(K_dim, N_dim // 128, 128)).reshape(K_dim, N_dim) * svh.astype(np.float32)[None, :]
    # Apply H along K (rows): W^T = fwht128(W^T) * suh -> returns [N_dim, K_dim] (PyTorch Linear weight layout!)
    WT = np.ascontiguousarray(W.T)
    WT = _fwht128_np(WT.reshape(N_dim, K_dim // 128, 128)).reshape(N_dim, K_dim) * suh.astype(np.float32)[None, :]
    return WT.astype(np.float16)

def smart_resize(width: int, height: int, factor: int = 32, min_pixels: int = 65536, max_pixels: int = 16777216):
    # Note: exllamav3 qwen2_smart_resize takes (width, height) from PIL image.size; symmetric!
    if height < factor or width < factor:
        scale = factor / min(height, width)
        width = max(factor, int(math.ceil(width * scale)))
        height = max(factor, int(math.ceil(height * scale)))
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return w_bar, h_bar

def _layernorm(x: mx.array, w: mx.array, b: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.layer_norm(x, w, b, eps)

def _gelu_tanh(x: mx.array) -> mx.array:
    return nn.gelu_approx(x)

def _apply_neox_rope_2d(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array):
    # q, k: [1, H, N, D], cos, sin: [1, 1, N, D] (full head_dim = 72 = 2 * 36)
    half = q.shape[-1] // 2
    def rot(x):
        return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    q_out = (q.astype(mx.float32) * cos + rot(q).astype(mx.float32) * sin).astype(q.dtype)
    k_out = (k.astype(mx.float32) * cos + rot(k).astype(mx.float32) * sin).astype(k.dtype)
    return q_out, k_out

class Qwen4VisionMLX:
    """27-layer Qwen4 Vision Encoder running on Mac mini M4 Metal GPU via MLX."""
    def __init__(self, model_dir: str, max_pixels: int = 1048576):
        self.model_dir = model_dir
        self.max_pixels = max_pixels
        self.loaded = False
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        vc = cfg["vision_config"]
        self.depth = vc["depth"]                    # 27
        self.hidden = vc["hidden_size"]             # 1152
        self.num_heads = vc["num_heads"]            # 16
        self.head_dim = self.hidden // self.num_heads  # 72
        self.interm = vc["intermediate_size"]       # 4304
        self.patch_size = vc["patch_size"]          # 16
        self.temporal_patch = vc["temporal_patch_size"]  # 2
        self.merge_size = vc["spatial_merge_size"]  # 2
        self.num_pos = vc["num_position_embeddings"]     # 2304
        self.grid_side = int(round(self.num_pos ** 0.5)) # 48
        self.out_hidden = vc["out_hidden_size"]     # 2048
        pp = json.load(open(os.path.join(model_dir, "preprocessor_config.json")))
        self.min_pixels = pp["size"]["shortest_edge"]
        self.pp_max_pixels = min(pp["size"]["longest_edge"], max_pixels)
        self.mean = np.array(pp["image_mean"], dtype=np.float32)
        self.std  = np.array(pp["image_std"], dtype=np.float32)
        self.shard_path = os.path.join(model_dir, "model-00003-of-00003.safetensors")

    def ensure_loaded(self):
        if self.loaded:
            return
        t0 = time.perf_counter()
        # Use MLX safetensors loader for BF16/F16 + numpy for EXL3 K=6 reconstruction
        raw_mx = mx.load(self.shard_path)
        def get_f16(key):
            return raw_mx[key].astype(mx.float16)
        def get_k6(prefix, out_trim=None, in_trim=None):
            tr = np.array(raw_mx[f"{prefix}.trellis"])
            suh = np.array(raw_mx[f"{prefix}.suh"].astype(mx.float16))
            svh = np.array(raw_mx[f"{prefix}.svh"].astype(mx.float16))
            wt = reconstruct_exl3_k6(tr, suh, svh)  # [N, K] f16
            if out_trim is not None: wt = wt[:out_trim, :]
            if in_trim  is not None: wt = wt[:, :in_trim]
            return mx.array(wt)

        # patch_embed: [1152, 3, 2, 16, 16] -> [1152, 1536]
        self.patch_w = get_f16("model.visual.patch_embed.proj.weight").reshape(self.hidden, -1)
        self.patch_b = get_f16("model.visual.patch_embed.proj.bias")
        self.pos_embed = get_f16("model.visual.pos_embed.weight")  # [2304, 1152]

        self.blocks = []
        for i in range(self.depth):
            p = f"model.visual.blocks.{i}"
            blk = {
                "n1_w": get_f16(f"{p}.norm1.weight"),
                "n1_b": get_f16(f"{p}.norm1.bias"),
                "qkv_w": get_f16(f"{p}.attn.qkv.weight"),  # [3456, 1152] exact BF16->F16!
                "qkv_b": get_f16(f"{p}.attn.qkv.bias"),
                "proj_w": get_k6(f"{p}.attn.proj"),        # [1152, 1152]
                "proj_b": get_f16(f"{p}.attn.proj.bias"),
                "n2_w": get_f16(f"{p}.norm2.weight"),
                "n2_b": get_f16(f"{p}.norm2.bias"),
                "fc1_w": get_k6(f"{p}.mlp.linear_fc1", out_trim=self.interm),
                "fc1_b": get_f16(f"{p}.mlp.linear_fc1.bias")[:self.interm],
                "fc2_w": get_k6(f"{p}.mlp.linear_fc2", in_trim=self.interm),
                "fc2_b": get_f16(f"{p}.mlp.linear_fc2.bias"),
            }
            self.blocks.append(blk)

        mp = "model.visual.merger"
        self.m_norm_w = get_f16(f"{mp}.norm.weight")
        self.m_norm_b = get_f16(f"{mp}.norm.bias")
        self.m_fc1_w  = get_k6(f"{mp}.linear_fc1")
        self.m_fc1_b  = get_f16(f"{mp}.linear_fc1.bias")
        self.m_fc2_w  = get_k6(f"{mp}.linear_fc2")
        self.m_fc2_b  = get_f16(f"{mp}.linear_fc2.bias")

        # Free non-visual tensors loaded from shard 3!
        del raw_mx
        mx.eval(self.patch_w, self.pos_embed, self.m_fc2_w)
        self._vit_compiled = mx.compile(self._vit_forward)
        self.loaded = True
        # Pre-warm Metal shaders on a tiny 32x32 dummy image so first real vision request has 0 compile latency!
        tw0 = time.perf_counter()
        _ = self.encode_pil(Image.new("RGB", (64, 64), (128, 128, 128)))
        print(f"[Qwen4VisionMLX] Loaded & warmed 27-layer ViT on Apple M4 GPU in {(time.perf_counter()-t0)*1e3:.0f} ms (warmup {(time.perf_counter()-tw0)*1e3:.0f} ms)", flush=True)

    def _vit_forward(self, flat: mx.array, pos_emb: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = flat @ self.patch_w.T + self.patch_b + pos_emb
        N = x.shape[0]
        scale = self.head_dim ** -0.5
        for blk in self.blocks:
            xn = _layernorm(x, blk["n1_w"], blk["n1_b"])
            qkv = (xn @ blk["qkv_w"].T + blk["qkv_b"]).reshape(N, 3, self.num_heads, self.head_dim)
            q = qkv[:, 0].transpose(1, 0, 2)[None, ...]
            k = qkv[:, 1].transpose(1, 0, 2)[None, ...]
            v = qkv[:, 2].transpose(1, 0, 2)[None, ...]
            q, k = _apply_neox_rope_2d(q, k, cos, sin)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)[0].transpose(1, 0, 2).reshape(N, self.hidden)
            x = x + (attn @ blk["proj_w"].T + blk["proj_b"])
            xn2 = _layernorm(x, blk["n2_w"], blk["n2_b"])
            h_mlp = _gelu_tanh(xn2 @ blk["fc1_w"].T + blk["fc1_b"])
            x = x + (h_mlp @ blk["fc2_w"].T + blk["fc2_b"])
        m = self.merge_size
        y = _layernorm(x, self.m_norm_w, self.m_norm_b).reshape(-1, self.hidden * m * m)
        y = _gelu_tanh(y @ self.m_fc1_w.T + self.m_fc1_b)
        return y @ self.m_fc2_w.T + self.m_fc2_b

    def _pos_embed_interp(self, t: int, h: int, w: int) -> mx.array:
        gs = self.grid_side
        h_idx = np.linspace(0, gs - 1, h, dtype=np.float32)
        w_idx = np.linspace(0, gs - 1, w, dtype=np.float32)
        hf = np.floor(h_idx).astype(np.int32); wf = np.floor(w_idx).astype(np.int32)
        hc = np.minimum(hf + 1, gs - 1);       wc = np.minimum(wf + 1, gs - 1)
        dh = h_idx - hf;                       dw = w_idx - wf
        bh = hf * gs;                          bhc = hc * gs
        idx0 = (bh[:, None]  + wf[None, :]).reshape(-1)
        idx1 = (bh[:, None]  + wc[None, :]).reshape(-1)
        idx2 = (bhc[:, None] + wf[None, :]).reshape(-1)
        idx3 = (bhc[:, None] + wc[None, :]).reshape(-1)
        w0 = ((1 - dh)[:, None] * (1 - dw)[None, :]).reshape(-1, 1).astype(np.float16)
        w1 = ((1 - dh)[:, None] * dw[None, :]).reshape(-1, 1).astype(np.float16)
        w2 = (dh[:, None]       * (1 - dw)[None, :]).reshape(-1, 1).astype(np.float16)
        w3 = (dh[:, None]       * dw[None, :]).reshape(-1, 1).astype(np.float16)
        pe = (self.pos_embed[mx.array(idx0)] * mx.array(w0)
            + self.pos_embed[mx.array(idx1)] * mx.array(w1)
            + self.pos_embed[mx.array(idx2)] * mx.array(w2)
            + self.pos_embed[mx.array(idx3)] * mx.array(w3))
        if t > 1:
            pe = mx.tile(pe, (t, 1))
        m = self.merge_size
        pe = pe.reshape(t, h // m, m, w // m, m, self.hidden)
        pe = pe.transpose(0, 1, 3, 2, 4, 5).reshape(-1, self.hidden)
        return pe

    def _rot_cos_sin(self, t: int, h: int, w: int):
        m = self.merge_size
        hp = np.broadcast_to(np.arange(h, dtype=np.int32)[:, None], (h, w))
        hp = hp.reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
        wp = np.broadcast_to(np.arange(w, dtype=np.int32)[None, :], (h, w))
        wp = wp.reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
        ids = np.tile(np.stack([hp, wp], axis=-1), (t, 1))  # [N, 2]
        dim = self.head_dim // 2  # 36
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))  # [18]
        seq = np.arange(max(h, w), dtype=np.float32)
        freqs = np.outer(seq, inv_freq)  # [max(h,w), 18]
        emb = freqs[ids].reshape(-1, dim)  # [N, 36]
        emb2 = np.concatenate([emb, emb], axis=-1)  # [N, 72]
        cos = mx.array(np.cos(emb2)[None, None, :, :])
        sin = mx.array(np.sin(emb2)[None, None, :, :])
        return cos, sin

    def encode_pil(self, img: Image.Image) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Returns (embeddings_f16 [n_img_toks, 2048], grid_thw=(t, h, w))."""
        self.ensure_loaded()
        img = img.convert("RGB")
        factor = self.patch_size * self.merge_size  # 32
        new_w, new_h = smart_resize(img.size[0], img.size[1], factor, self.min_pixels, self.pp_max_pixels)
        if img.size != (new_w, new_h):
            img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        arr = (np.array(img, dtype=np.float32) / 255.0 - self.mean) / self.std  # [H, W, 3]
        patches = np.tile(arr.transpose(2, 0, 1)[None, ...], (self.temporal_patch, 1, 1, 1))  # [2, 3, H, W]
        gt, gh, gw = 1, new_h // self.patch_size, new_w // self.patch_size
        m, ps = self.merge_size, self.patch_size
        patches = patches.reshape(gt, self.temporal_patch, 3, gh // m, m, ps, gw // m, m, ps)
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = patches.reshape(gt * gh * gw, 3 * self.temporal_patch * ps * ps).astype(np.float16)

        pos_emb = self._pos_embed_interp(gt, gh, gw)
        cos, sin = self._rot_cos_sin(gt, gh, gw)
        y = self._vit_compiled(mx.array(flat), pos_emb, cos, sin)
        mx.eval(y)
        return np.array(y.astype(mx.float16), copy=True), (gt, gh, gw)

    def encode_url_or_b64(self, url: str) -> tuple[np.ndarray, tuple[int, int, int]]:
        if url.startswith("data:"):
            _, b64 = url.split(",", 1)
            raw = base64.b64decode(b64)
            img = Image.open(io.BytesIO(raw))
        elif os.path.exists(url):
            img = Image.open(url)
        else:
            import urllib.request
            raw = urllib.request.urlopen(url, timeout=30).read()
            img = Image.open(io.BytesIO(raw))
        return self.encode_pil(img)

def build_mrope_pos_3d(token_ids: list[int], image_grids: list[tuple[int, int, int]],
                       image_token_id: int = 248056, merge_size: int = 2) -> tuple[np.ndarray, int]:
    """Build exact [L, 3] int32 (t, h, w) MRoPE position IDs + next_pos_id for text + images!
    Matches Qwen3-VL / Qwen4Moe get_rope_index exactly.
    """
    L = len(token_ids)
    pos3d = np.zeros((L, 3), dtype=np.int32)
    cur_pos = 0
    img_idx = 0
    i = 0
    while i < L:
        if token_ids[i] == image_token_id and img_idx < len(image_grids):
            gt, gh, gw = image_grids[img_idx]
            img_idx += 1
            llm_h, llm_w = gh // merge_size, gw // merge_size
            n_img = gt * llm_h * llm_w
            for t in range(gt):
                for r in range(llm_h):
                    for c in range(llm_w):
                        if i < L:
                            pos3d[i, 0] = cur_pos + t
                            pos3d[i, 1] = cur_pos + r
                            pos3d[i, 2] = cur_pos + c
                            i += 1
            cur_pos += max(gt, llm_h, llm_w)
        else:
            pos3d[i, 0] = cur_pos
            pos3d[i, 1] = cur_pos
            pos3d[i, 2] = cur_pos
            cur_pos += 1
            i += 1
    return pos3d, cur_pos
