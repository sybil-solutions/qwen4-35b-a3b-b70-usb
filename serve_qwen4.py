#!/usr/bin/env python3
"""OpenAI-compatible FastAPI server for Qwen4-35B-A3B (EXL3 4.17bpw_h5_ng8)
on Single Intel Arc Pro B70 (32 GB VRAM over Chestnut USB4) + Mac mini M4:
  - 100% of core 4-bit model + all 10,240 experts + MTP resident on single B70 (ZERO expert offload!)
  - Engram (19.37 GiB ngram_embedding.safetensors) on Mac mini M4 (RAM row cache + parallel F_NOCACHE NVMe)
  - Speculative decoding ON (built-in 1-layer Hybrid MTP, K=1..5)
  - Vision ON (27-layer ViT on Apple M4 MLX Metal GPU + exact 3D Interleaved MRoPE [11, 11, 10])
  - Maxed-out 8-bit (Q8_0) KV cache up to FULL 1,048,576 tokens (1M!)
  - C=1..4 continuous batching, streaming SSE, <think> reasoning_content, Qwen4 <function=...> tool_calls!
"""
import argparse
import asyncio
import ctypes
import json
import os
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import jinja2
import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from tokenizers import Tokenizer

from qwen4_vision import Qwen4VisionMLX, build_mrope_pos_3d


class Qwen4Stats(ctypes.Structure):
    _fields_ = [
        ("tokens_done",       ctypes.c_uint64),
        ("prefill_tokens",    ctypes.c_uint64),
        ("ms_decode_total",   ctypes.c_double),
        ("ms_prefill_total",  ctypes.c_double),
        ("ms_trunk_b70",      ctypes.c_double),
        ("ms_mtp_draft",      ctypes.c_double),
        ("ms_mtp_rollback",   ctypes.c_double),
        ("ms_mtp_post",       ctypes.c_double),
        ("ms_ngram_mac",      ctypes.c_double),
        ("mtp_rounds",        ctypes.c_uint64),
        ("mtp_drafted",       ctypes.c_uint64),
        ("mtp_accepted",      ctypes.c_uint64),
        ("ngram_ram_hits",    ctypes.c_uint64),
        ("ngram_nvme_misses", ctypes.c_uint64),
        ("bytes_b70_vram",    ctypes.c_uint64),
        ("bytes_ngram_ram",   ctypes.c_uint64),
        ("bytes_ngram_nvme",  ctypes.c_uint64),
        ("bytes_usb_h2d",     ctypes.c_uint64),
        ("bytes_usb_d2h",     ctypes.c_uint64),
        ("vram_used_bytes",   ctypes.c_uint64),
        ("vram_usable_bytes", ctypes.c_uint64),
        ("max_ctx",           ctypes.c_int),
        ("ngram_cache_mb",    ctypes.c_int),
    ]


TOK_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p)

MODEL_ID        = "qwen4-35b-a3b"
VOCAB           = 248320
IMAGE_PAD_ID    = 248056
EOS_IDS         = {248046, 248044}  # <|im_end|>, <|endoftext|>


def find_libusb() -> str:
    for p in [
        os.environ.get("LIBUSB_PATH", ""),
        "/Users/sero/tinygrad/.venv/lib/python3.12/site-packages/libusb_package/libusb-1.0.dylib",
        "/opt/homebrew/lib/libusb-1.0.dylib",
        "/opt/homebrew/opt/libusb/lib/libusb-1.0.dylib",
    ]:
        if p and os.path.exists(p):
            return p
    raise RuntimeError("libusb-1.0.dylib not found")


def load_chat_template(model_dir: str) -> jinja2.Template:
    path = os.path.join(model_dir, "chat_template.jinja")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    # Strip HuggingFace-specific {% generation %} / {% endgeneration %} tags for standard Jinja2
    src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)

    def raise_exception(msg: str):
        raise ValueError(msg)

    def tojson_filter(v, ensure_ascii=False):
        return json.dumps(v, ensure_ascii=ensure_ascii)

    def items_filter(d):
        return d.items() if isinstance(d, dict) else []

    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = tojson_filter
    env.filters["items"] = items_filter
    return env.from_string(src)


def normalize_messages_for_template(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Normalize OpenAI messages for Qwen4 Jinja template AND extract image URLs in exact order."""
    out = []
    image_urls: List[str] = []
    for m in messages:
        nm = dict(m)
        c = nm.get("content")
        if c is None:
            nm["content"] = ""
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype == "image_url":
                        u = part.get("image_url")
                        url = u.get("url", "") if isinstance(u, dict) else str(u or "")
                        if url:
                            image_urls.append(url)
                    elif ptype == "image":
                        url = part.get("image") or part.get("url") or ""
                        if url:
                            image_urls.append(url)
        if nm.get("tool_calls"):
            fixed_tcs = []
            for tc in nm["tool_calls"]:
                ntc = json.loads(json.dumps(tc))
                fn = ntc.get("function", ntc)
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except ValueError:
                        fn["arguments"] = {"arguments": fn["arguments"]}
                fixed_tcs.append(ntc)
            nm["tool_calls"] = fixed_tcs
        out.append(nm)
    return out, image_urls


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_FUNC_RE      = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_PARAM_RE     = re.compile(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_tool_calls(content: str, tools: Optional[List[Dict[str, Any]]] = None):
    if not tools or "<tool_call>" not in content:
        return [], content
    schema: Dict[str, Dict[str, Any]] = {}
    for t in tools:
        fn = t.get("function", t)
        schema[fn.get("name", "")] = (fn.get("parameters") or {}).get("properties") or {}
    calls = []
    for body in _TOOL_CALL_RE.findall(content):
        fm = _FUNC_RE.search(body)
        if fm:
            name = fm.group(1).strip()
            pbody = fm.group(2)
            args: Dict[str, Any] = {}
            for k, v in _PARAM_RE.findall(pbody):
                k, v = k.strip(), v.strip()
                if (schema.get(name, {}).get(k) or {}).get("type") == "string":
                    args[k] = v
                else:
                    try:
                        args[k] = json.loads(v)
                    except ValueError:
                        args[k] = v
            calls.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
        else:
            # Fallback JSON format
            try:
                j = json.loads(body)
                if isinstance(j, dict) and "name" in j:
                    calls.append({
                        "id": "call_" + uuid.uuid4().hex[:24],
                        "type": "function",
                        "function": {"name": str(j["name"]), "arguments": json.dumps(j.get("arguments", {}), ensure_ascii=False)},
                    })
            except ValueError:
                pass
    cleaned = _TOOL_CALL_RE.sub("", content).strip()
    return calls, cleaned


def split_reasoning_and_content(text: str, starts_in_think: bool):
    reasoning = ""
    content = text
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        if pre.startswith("<think>"):
            pre = pre[len("<think>"):]
        reasoning = pre.strip()
        content = post.lstrip("\r\n ").rstrip()
    elif starts_in_think:
        reasoning = text.strip()
        content = ""
    else:
        content = content.replace("<think>", "").replace("</think>", "").strip()
    content = content.replace("<think>", "").replace("</think>", "")
    return reasoning, content


@dataclass
class GenRequest:
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int
    starts_in_think: bool
    has_tools: bool
    tools: Optional[List[Dict[str, Any]]] = None
    stop_strings: List[str] = field(default_factory=list)
    img_embs_f16: Optional[np.ndarray] = None
    img_pos_idx: Optional[np.ndarray] = None
    pos_3d: Optional[np.ndarray] = None
    next_pos_3d: int = 0
    async_q: Optional[asyncio.Queue] = None
    done_fut: Optional[asyncio.Future] = None
    loop: Optional[asyncio.AbstractEventLoop] = None
    done_ev: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    error: Optional[str] = None
    out_ids: List[int] = field(default_factory=list)
    finish_reason: str = "stop"
    ttft_ms: float = 0.0
    t_submit: float = field(default_factory=time.perf_counter)
    t_first_tok: float = 0.0
    t_end: float = 0.0

    def push_tok(self, tid: Optional[int]):
        if self.async_q is not None and self.loop is not None:
            try:
                self.loop.call_soon_threadsafe(self.async_q.put_nowait, tid)
            except RuntimeError:
                pass

    def mark_done(self):
        self.done_ev.set()
        if self.done_fut is not None and self.loop is not None:
            try:
                self.loop.call_soon_threadsafe(self._resolve_fut)
            except RuntimeError:
                pass

    def _resolve_fut(self):
        if self.done_fut is not None and not self.done_fut.done():
            self.done_fut.set_result(None)


@dataclass
class ActiveSlot:
    slot: int
    kv_base: int
    req: GenRequest
    cur_tok: int
    rng: int
    pos: int
    drafts: List[int] = field(default_factory=list)


class EngineServer:
    def __init__(self, model_dir: str, b70_dir: str, max_ctx: int, ngram_cache_mb: int,
                 mtp_k: int, default_reasoning_effort: str, enable_vision: bool = True,
                 preload_vision: bool = False, run_selftest: bool = False):
        self.model_dir = model_dir
        self.default_reasoning_effort = default_reasoning_effort
        self.mtp_k = mtp_k
        self.lib = ctypes.CDLL(os.path.join(b70_dir, "libqwen4.dylib"))
        L = self.lib

        L.qw4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        L.qw4_create.restype  = ctypes.c_void_p
        L.qw4_destroy.argtypes = [ctypes.c_void_p]
        L.qw4_selftest.argtypes = [ctypes.c_void_p]
        L.qw4_selftest.restype  = ctypes.c_int
        L.qw4_max_ctx.argtypes = [ctypes.c_void_p]
        L.qw4_max_ctx.restype  = ctypes.c_int
        L.qw4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.qw4_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ]
        L.qw4_slot_prefill.restype = ctypes.c_int
        L.qw4_step_m1.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ]
        L.qw4_step_m1.restype = ctypes.c_int
        L.qw4_generate_mtp_stream.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int), TOK_CB, ctypes.c_void_p,
        ]
        L.qw4_generate_mtp_stream.restype = ctypes.c_int
        L.qw4_step_multi.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.qw4_has_dflash2.argtypes = [ctypes.c_void_p]
        L.qw4_has_dflash2.restype  = ctypes.c_int
        L.qw4_df2_draft_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        L.qw4_df2_draft_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        L.qw4_step_multi_df2.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        L.qw4_prefill_batch_short.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        L.qw4_get_stats.argtypes   = [ctypes.c_void_p, ctypes.POINTER(Qwen4Stats)]
        L.qw4_reset_stats.argtypes = [ctypes.c_void_p]

        manifest = os.path.join(b70_dir, "qwen4_manifest.bin")
        libusb   = find_libusb()
        self.handle = L.qw4_create(manifest.encode(), libusb.encode(), max_ctx, ngram_cache_mb)
        if not self.handle:
            raise RuntimeError("qw4_create failed")
        self.max_ctx = int(L.qw4_max_ctx(self.handle))
        self.has_df2 = bool(L.qw4_has_dflash2(self.handle))

        if run_selftest:
            rc = L.qw4_selftest(self.handle)
            if rc != 0:
                raise RuntimeError(f"qw4_selftest failed (rc={rc})")

        self.tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.template  = load_chat_template(model_dir)
        self.vision    = Qwen4VisionMLX(model_dir) if enable_vision else None
        if self.vision and preload_vision:
            self.vision.ensure_loaded()
        self.vision_lock = threading.Lock()

        self.tail_opt = int(os.environ.get("QW4_TAIL_OPT", "0"))
        self.b_c2 = min(8, max(2, int(os.environ.get("QW4_B_C2", "8"))))
        self.b_c4 = min(8, max(2, int(os.environ.get("QW4_B_C4", "6"))))
        self.b_c8 = max(2, int(os.environ.get("QW4_B_C8", "4")))
        self.coalesce_init_s = float(os.environ.get("QW4_COALESCE_MS", "2.0")) * 1e-3
        self.coalesce_ext_s  = float(os.environ.get("QW4_COALESCE_EXT_MS", "2.5")) * 1e-3
        self.debug_batch = bool(int(os.environ.get("QW4_DEBUG_BATCH", "0")))
        self.pending: queue.Queue[GenRequest] = queue.Queue()
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def build_prompt(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]],
                     enable_thinking: Optional[bool], reasoning_effort: Optional[str]):
        norm_msgs, img_urls = normalize_messages_for_template(messages)
        if enable_thinking is None and reasoning_effort is None:
            reasoning_effort = self.default_reasoning_effort
        rendered = self.template.render(
            messages=norm_msgs,
            tools=tools or None,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
        )
        starts_in_think = rendered.endswith("<think>") and not rendered.endswith("<think></think>")

        # Tokenize with special tokens preserved; expand each <|image_pad|> to exact N_img_tokens!
        enc = self.tokenizer.encode(rendered, add_special_tokens=False)
        raw_ids = list(enc.ids)

        if not img_urls:
            return raw_ids, starts_in_think, None, None, None, len(raw_ids)

        if self.vision is None:
            raise RuntimeError("Image input received but vision encoder is disabled")

        # Encode all images on Apple M4 MLX Metal GPU!
        img_embs_list = []
        img_grids = []
        with self.vision_lock:
            for url in img_urls:
                emb_f16, grid_thw = self.vision.encode_url_or_b64(url)
                img_embs_list.append(emb_f16)
                img_grids.append(grid_thw)

        # Expand each <|image_pad|> placeholder token to exact emb_f16.shape[0] tokens!
        expanded_ids: List[int] = []
        img_pos_indices: List[int] = []
        img_idx = 0
        for tid in raw_ids:
            if tid == IMAGE_PAD_ID and img_idx < len(img_embs_list):
                n_img = int(img_embs_list[img_idx].shape[0])
                base_p = len(expanded_ids)
                expanded_ids.extend([IMAGE_PAD_ID] * n_img)
                img_pos_indices.extend(range(base_p, base_p + n_img))
                img_idx += 1
            else:
                expanded_ids.append(tid)

        all_embs = np.ascontiguousarray(np.concatenate(img_embs_list, axis=0), dtype=np.float16)
        pos_idx  = np.ascontiguousarray(np.array(img_pos_indices, dtype=np.int32))
        pos_3d, next_pos_3d = build_mrope_pos_3d(expanded_ids, img_grids, IMAGE_PAD_ID, 2)
        pos_3d = np.ascontiguousarray(pos_3d, dtype=np.int32)
        return expanded_ids, starts_in_think, all_embs, pos_idx, pos_3d, next_pos_3d

    def _prefill_req(self, slot: int, kv_base: int, req: GenRequest, do_mtp: bool) -> int:
        L = self.lib
        n = len(req.prompt_ids)
        arr = (ctypes.c_int * n)(*req.prompt_ids)
        emb_ptr = req.img_embs_f16.ctypes.data if req.img_embs_f16 is not None else 0
        idx_ptr = req.img_pos_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if req.img_pos_idx is not None else None
        n_img   = int(req.img_embs_f16.shape[0]) if req.img_embs_f16 is not None else 0
        p3d_ptr = req.pos_3d.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if req.pos_3d is not None else None
        return int(L.qw4_slot_prefill(
            self.handle, slot, kv_base, arr, n,
            emb_ptr, idx_ptr, n_img, p3d_ptr, req.next_pos_3d,
            float(req.temperature), float(req.top_p), int(req.top_k),
            ctypes.c_uint64(req.seed), 1 if do_mtp else 0
        ))

    def _run_solo(self, req: GenRequest):
        """Solo C=1 path: full maxed-out 8-bit KV (up to 1M!) + pre-recorded MTP K-step speculative decoding!"""
        try:
            first_tok = self._prefill_req(0, 0, req, do_mtp=(self.mtp_k > 0))
            req.t_first_tok = time.perf_counter()
            req.ttft_ms = (req.t_first_tok - req.t_submit) * 1e3

            def _cb(tid: int, _ud) -> int:
                req.out_ids.append(tid)
                req.push_tok(tid)
                if req.cancelled:
                    return 1
                if tid in EOS_IDS:
                    req.finish_reason = "stop"
                    return 1
                if req.stop_strings and len(req.out_ids) % 2 == 0:
                    tail = self.tokenizer.decode(req.out_ids[-32:], skip_special_tokens=False)
                    for ss in req.stop_strings:
                        if ss in tail:
                            req.finish_reason = "stop"
                            return 1
                return 0

            cb_c = TOK_CB(_cb)
            # Use MTP speculative decoding unless another request arrives? No, solo MTP is blazingly fast!
            emitted = self.lib.qw4_generate_mtp_stream(
                self.handle, first_tok, req.max_tokens, self.mtp_k,
                float(req.temperature), float(req.top_p), int(req.top_k),
                ctypes.c_uint64(req.seed ^ 0xA5A5A5A5), None, cb_c, None
            )
            if emitted >= req.max_tokens and (not req.out_ids or req.out_ids[-1] not in EOS_IDS):
                req.finish_reason = "length"
        except Exception as e:
            req.error = str(e)
        finally:
            req.t_end = time.perf_counter()
            req.push_tok(None)
            req.mark_done()

    def _df2_draft_slot(self, slot: int, anchor_tok: int, k_want: int) -> List[int]:
        out = (ctypes.c_int * 7)()
        self.lib.qw4_df2_draft_slot(self.handle, slot, anchor_tok, k_want, out)
        return [int(out[i]) for i in range(k_want)]

    def _mblk_B_for_C(self, C: int) -> int:
        if C <= 1:
            return 8
        if C == 2:
            return self.b_c2
        if C == 3:
            if self.tail_opt >= 2:
                return 8
            if self.tail_opt == 1:
                return max(5, self.b_c4)
            return self.b_c4
        if C <= 4:
            return self.b_c4
        if self.tail_opt in (1, 2):
            if C == 5:
                return 6
            if C == 6:
                return 5
        elif self.tail_opt == 3:
            if C == 5:
                return 6
        return min(48 // C, self.b_c8)

    def _run_multi(self, reqs: List[GenRequest]):
        """Concurrent C=1..8 continuous batching with per-slot Q8_0 KV partitions + Climb 8A Multi-Slot DFlash2!"""
        stride = self.max_ctx // 8
        active: List[ActiveSlot] = []
        free_slots = list(range(8))
        use_df2 = self.has_df2 and (self.mtp_k > 0)

        def admit(r: GenRequest):
            sl = free_slots.pop(0)
            kv_b = sl * stride
            try:
                tok0 = self._prefill_req(sl, kv_b, r, do_mtp=use_df2)
                r.t_first_tok = time.perf_counter()
                r.ttft_ms = (r.t_first_tok - r.t_submit) * 1e3
                r.out_ids.append(tok0)
                r.push_tok(tok0)
                if tok0 in EOS_IDS or r.max_tokens <= 1 or r.cancelled:
                    r.finish_reason = "stop" if tok0 in EOS_IDS else "length"
                    r.t_end = time.perf_counter()
                    r.push_tok(None)
                    r.mark_done()
                    free_slots.append(sl)
                    return
                drafts = self._df2_draft_slot(sl, tok0, 7) if use_df2 else []
                active.append(ActiveSlot(
                    sl, kv_b, r, tok0,
                    (r.seed ^ (sl + 1) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1),
                    len(r.prompt_ids), drafts
                ))
            except Exception as e:
                r.error = str(e)
                r.t_end = time.perf_counter()
                r.push_tok(None)
                r.mark_done()
                free_slots.append(sl)

        def admit_batch(batch_reqs: List[GenRequest]):
            if not batch_reqs:
                return
            # Climb 12B: Ragged Zero-Padding Batched Short Prefill (sum(lens) <= 512 -> ALL 8 C8 prompts in 1 pass!)
            cand = [
                r for r in batch_reqs
                if use_df2 and r.img_embs_f16 is None and r.pos_3d is None and 1 <= len(r.prompt_ids) <= 256
            ]
            other_reqs = [r for r in batch_reqs if r not in cand]
            cand.sort(key=lambda r: len(r.prompt_ids))
            buckets: List[List[GenRequest]] = []
            cur_b: List[GenRequest] = []
            cur_sum = 0
            for r in cand:
                L = len(r.prompt_ids)
                if cur_b and (cur_sum + L) <= 512:
                    cur_b.append(r)
                    cur_sum += L
                else:
                    if cur_b:
                        buckets.append(cur_b)
                    cur_b = [r]
                    cur_sum = L
            if cur_b:
                buckets.append(cur_b)
            if self.debug_batch:
                print(f"[admit_batch] n={len(batch_reqs)} buckets={[[len(r.prompt_ids) for r in b] for b in buckets]} other={len(other_reqs)}", flush=True)

            for bk in buckets:
                if len(bk) < 2:
                    other_reqs.extend(bk)
                    continue
                C = len(bk)
                sls = [free_slots.pop(0) for _ in range(C)]
                kvbs = [sl * stride for sl in sls]
                lens = [len(r.prompt_ids) for r in bk]
                flat = []
                for r in bk:
                    flat.extend(r.prompt_ids)
                sl_a   = (ctypes.c_int * C)(*sls)
                kvb_a  = (ctypes.c_int * C)(*kvbs)
                ft_a   = (ctypes.c_int * len(flat))(*flat)
                ln_a   = (ctypes.c_int * C)(*lens)
                tm_a   = (ctypes.c_float * C)(*[float(r.temperature) for r in bk])
                tp_a   = (ctypes.c_float * C)(*[float(r.top_p) for r in bk])
                tk_a   = (ctypes.c_int * C)(*[int(r.top_k) for r in bk])
                rn_a   = (ctypes.c_uint64 * C)(*[int(r.seed) for r in bk])
                t0_out = (ctypes.c_int * C)()
                dr_out = (ctypes.c_int * (C * 7))()
                K_init = self._mblk_B_for_C(C) - 1
                try:
                    self.lib.qw4_prefill_batch_short(
                        self.handle, C, sl_a, kvb_a, ft_a, ln_a, 0,
                        tm_a, tp_a, tk_a, rn_a, t0_out, dr_out
                    )
                    t_now = time.perf_counter()
                    for ci, r in enumerate(bk):
                        sl = sls[ci]
                        kv_b = kvbs[ci]
                        tok0 = int(t0_out[ci])
                        r.t_first_tok = t_now
                        r.ttft_ms = (r.t_first_tok - r.t_submit) * 1e3
                        r.out_ids.append(tok0)
                        r.push_tok(tok0)
                        if tok0 in EOS_IDS or r.max_tokens <= 1 or r.cancelled:
                            r.finish_reason = "stop" if tok0 in EOS_IDS else "length"
                            r.t_end = t_now
                            r.push_tok(None)
                            r.mark_done()
                            free_slots.append(sl)
                            continue
                        drafts = [int(dr_out[ci * 7 + k]) for k in range(K_init)]
                        active.append(ActiveSlot(
                            sl, kv_b, r, tok0,
                            (r.seed ^ (sl + 1) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1),
                            len(r.prompt_ids), drafts
                        ))
                except Exception as e:
                    for ci, r in enumerate(bk):
                        r.error = str(e)
                        r.t_end = time.perf_counter()
                        r.push_tok(None)
                        r.mark_done()
                        free_slots.append(sls[ci])
            for r in other_reqs:
                admit(r)

        admit_batch(reqs)

        # Climb 20: Pre-allocate fixed max-8 ctypes arrays ONCE outside decode loop (zero per-round Python/ctypes allocs!)
        ds_buf  = (ctypes.c_int * 8)()
        dt_buf  = (ctypes.c_int * 8)()
        do_buf  = (ctypes.c_int * 56)()
        s_buf   = (ctypes.c_int * 8)()
        t_buf   = (ctypes.c_int * 8)()
        dr_buf  = (ctypes.c_int * 56)()
        lim_buf = (ctypes.c_int * 8)()
        tm_buf  = (ctypes.c_float * 8)()
        tp_buf  = (ctypes.c_float * 8)()
        tk_buf  = (ctypes.c_int * 8)()
        rn_buf  = (ctypes.c_uint64 * 8)()
        ot_buf  = (ctypes.c_int * 64)()
        on_buf  = (ctypes.c_int * 8)()
        od_buf  = (ctypes.c_int * 8)()
        ndr_buf = (ctypes.c_int * 56)()

        while active:
            new_reqs: List[GenRequest] = []
            while len(new_reqs) < len(free_slots) and not self.pending.empty():
                try:
                    new_reqs.append(self.pending.get_nowait())
                except queue.Empty:
                    break
            if new_reqs:
                admit_batch(new_reqs)
            if not active:
                break
            C = len(active)
            B = self._mblk_B_for_C(C)
            if use_df2 and all(a.pos + B + 1 < stride for a in active):
                K_d = B - 1
                # Climb 16: ONE batched GPU refresh when concurrency drops (saves 42ms on C8, 15ms on C4!)
                if any(len(a.drafts) < K_d for a in active):
                    if C >= 2:
                        for ci, a in enumerate(active):
                            ds_buf[ci] = a.slot
                            dt_buf[ci] = a.cur_tok
                        self.lib.qw4_df2_draft_batch(self.handle, C, ds_buf, dt_buf, do_buf)
                        for ci, a in enumerate(active):
                            if len(a.drafts) < K_d:
                                base7 = ci * 7
                                a.drafts = [int(do_buf[base7 + k]) for k in range(K_d)]
                    else:
                        active[0].drafts = self._df2_draft_slot(active[0].slot, active[0].cur_tok, K_d)
                for i, a in enumerate(active):
                    s_buf[i]   = a.slot
                    t_buf[i]   = a.cur_tok
                    r = a.req
                    rem_toks = r.max_tokens - len(r.out_ids)
                    lim_buf[i] = rem_toks if rem_toks > 1 else 1
                    tm_buf[i]  = float(r.temperature)
                    tp_buf[i]  = float(r.top_p)
                    tk_buf[i]  = int(r.top_k)
                    rn_buf[i]  = a.rng
                    base7 = i * 7
                    drs = a.drafts
                    nd = len(drs)
                    for k in range(7):
                        dr_buf[base7 + k] = drs[k] if k < nd else 0

                self.lib.qw4_step_multi_df2(
                    self.handle, C, s_buf, t_buf, dr_buf, lim_buf,
                    tm_buf, tp_buf, tk_buf, rn_buf, ot_buf, on_buf, od_buf, ndr_buf
                )

                next_active: List[ActiveSlot] = []
                for i, a in enumerate(active):
                    a.rng = int(rn_buf[i])
                    n_em = int(on_buf[i])
                    r = a.req
                    last_tid = a.cur_tok
                    hit_eos = False
                    base8 = i * 8
                    for k in range(n_em):
                        tid = int(ot_buf[base8 + k])
                        last_tid = tid
                        r.out_ids.append(tid)
                        r.push_tok(tid)
                        if tid in EOS_IDS:
                            hit_eos = True
                            break
                    a.cur_tok = last_tid
                    a.pos += n_em
                    base7 = i * 7
                    if int(ndr_buf[base7]) < 0:
                        a.drafts = []
                    else:
                        dr_out = []
                        for k in range(7):
                            v = int(ndr_buf[base7 + k])
                            if v < 0:
                                break
                            dr_out.append(v)
                        a.drafts = dr_out
                    done = bool(od_buf[i]) or hit_eos or r.cancelled or (len(r.out_ids) >= r.max_tokens) or (a.pos + 9 >= stride)
                    if done:
                        r.finish_reason = "stop" if hit_eos else "length"
                        r.t_end = time.perf_counter()
                        r.push_tok(None)
                        r.mark_done()
                        free_slots.append(a.slot)
                    else:
                        next_active.append(a)
                active = next_active
            else:
                s_arr = (ctypes.c_int * C)(*[a.slot for a in active])
                t_arr = (ctypes.c_int * C)(*[a.cur_tok for a in active])
                tm_arr = (ctypes.c_float * C)(*[float(a.req.temperature) for a in active])
                tp_arr = (ctypes.c_float * C)(*[float(a.req.top_p) for a in active])
                tk_arr = (ctypes.c_int * C)(*[int(a.req.top_k) for a in active])
                rn_arr = (ctypes.c_uint64 * C)(*[a.rng for a in active])
                out_arr = (ctypes.c_int * C)()

                self.lib.qw4_step_multi(self.handle, C, s_arr, t_arr, tm_arr, tp_arr, tk_arr, rn_arr, out_arr)

                next_active = []
                for i, a in enumerate(active):
                    a.rng = int(rn_arr[i])
                    a.pos += 1
                    tid = int(out_arr[i])
                    a.cur_tok = tid
                    r = a.req
                    r.out_ids.append(tid)
                    r.push_tok(tid)
                    done = r.cancelled or (tid in EOS_IDS) or (len(r.out_ids) >= r.max_tokens) or (a.pos + 2 >= stride)
                    if done:
                        r.finish_reason = "stop" if tid in EOS_IDS else "length"
                        r.t_end = time.perf_counter()
                        r.push_tok(None)
                        r.mark_done()
                        free_slots.append(a.slot)
                    else:
                        next_active.append(a)
                active = next_active

    def _worker_loop(self):
        while True:
            first = self.pending.get()
            batch = [first]
            # Short 4 ms coalesce window (extends +6 ms once >=2 requests arrive so all C=4..8 batch into 1 prefill!)
            t_start = time.perf_counter()
            t_dead = t_start + self.coalesce_init_s
            while len(batch) < 8:
                rem = t_dead - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    batch.append(self.pending.get(timeout=rem))
                    t_dead = min(t_start + 0.025, time.perf_counter() + self.coalesce_ext_s)
                except queue.Empty:
                    break
            if len(batch) == 1:
                self._run_solo(batch[0])
            else:
                self._run_multi(batch)

    def submit(self, req: GenRequest):
        self.pending.put(req)

    def get_stats(self) -> Dict[str, Any]:
        st = Qwen4Stats()
        self.lib.qw4_get_stats(self.handle, ctypes.byref(st))
        d = {f[0]: getattr(st, f[0]) for f in Qwen4Stats._fields_}
        d["decode_tok_s"] = (st.tokens_done / (st.ms_decode_total * 1e-3)) if st.ms_decode_total > 0 else 0.0
        d["prefill_tok_s"] = (st.prefill_tokens / (st.ms_prefill_total * 1e-3)) if st.ms_prefill_total > 0 else 0.0
        d["mtp_accept_rate"] = (st.mtp_accepted / st.mtp_drafted) if st.mtp_drafted > 0 else 0.0
        tot_ng = st.ngram_ram_hits + st.ngram_nvme_misses
        d["ngram_ram_hit_rate"] = (st.ngram_ram_hits / tot_ng) if tot_ng > 0 else 0.0
        dec_s = st.ms_decode_total * 1e-3
        d["bw_b70_gb_s"]  = (st.bytes_b70_vram / 1e9 / dec_s) if dec_s > 0 else 0.0
        d["bw_ram_mb_s"]  = (st.bytes_ngram_ram / 1e6 / dec_s) if dec_s > 0 else 0.0
        d["bw_nvme_mb_s"] = (st.bytes_ngram_nvme / 1e6 / dec_s) if dec_s > 0 else 0.0
        return d

    def reset_stats(self):
        self.lib.qw4_reset_stats(self.handle)


def create_app(srv: EngineServer) -> FastAPI:
    app = FastAPI(title="Qwen4-35B-A3B Single-B70 + Mac mini Engram Engine")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": MODEL_ID, "max_ctx": srv.max_ctx, "mtp_k": srv.mtp_k, "vision": srv.vision is not None}

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "sybil-solutions",
                "max_model_len": srv.max_ctx,
            }],
        }

    @app.get("/stats")
    def stats():
        return srv.get_stats()

    @app.post("/stats/reset")
    def stats_reset():
        srv.reset_stats()
        return {"ok": True}

    @app.post("/tokenize")
    async def tokenize(request: Request):
        body = await request.json()
        txt = body.get("prompt") or body.get("text") or ""
        ids = srv.tokenizer.encode(txt, add_special_tokens=False).ids
        return {"tokens": ids, "count": len(ids)}

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        ids = srv.tokenizer.encode(prompt, add_special_tokens=False).ids
        max_tokens = int(body.get("max_tokens", 128))
        temp = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20))
        seed = int(body.get("seed", int(time.time_ns()) & 0xFFFFFFFF))
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stream = bool(body.get("stream", False))

        req = GenRequest(
            prompt_ids=ids, max_tokens=max_tokens, temperature=temp, top_p=top_p, top_k=top_k,
            seed=seed, starts_in_think=False, has_tools=False, stop_strings=list(stop),
        )
        cid = "cmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        if stream:
            req.loop = asyncio.get_running_loop()
            req.async_q = asyncio.Queue()
            srv.submit(req)

            async def gen():
                prev = ""
                cur_ids: List[int] = []
                while True:
                    tid = await req.async_q.get()
                    if tid is None:
                        break
                    if tid in EOS_IDS:
                        continue
                    cur_ids.append(tid)
                    full = srv.tokenizer.decode(cur_ids, skip_special_tokens=True)
                    delta = full[len(prev):]
                    prev = full
                    if delta:
                        chunk = {"id": cid, "object": "text_completion", "created": created, "model": MODEL_ID,
                                 "choices": [{"index": 0, "text": delta, "finish_reason": None}]}
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                fin = {"id": cid, "object": "text_completion", "created": created, "model": MODEL_ID,
                       "choices": [{"index": 0, "text": "", "finish_reason": req.finish_reason}],
                       "usage": {"prompt_tokens": len(ids), "completion_tokens": len(req.out_ids),
                                 "total_tokens": len(ids) + len(req.out_ids)}}
                yield f"data: {json.dumps(fin, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        loop = asyncio.get_running_loop()
        req.loop = loop
        req.done_fut = loop.create_future()
        srv.submit(req)
        await req.done_fut
        if req.error:
            return JSONResponse({"error": req.error}, status_code=500)
        clean_ids = [t for t in req.out_ids if t not in EOS_IDS]
        text = srv.tokenizer.decode(clean_ids, skip_special_tokens=True)
        for ss in stop:
            if ss in text:
                text = text.split(ss, 1)[0]
        return {
            "id": cid, "object": "text_completion", "created": created, "model": MODEL_ID,
            "choices": [{"index": 0, "text": text, "finish_reason": req.finish_reason}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(req.out_ids),
                      "total_tokens": len(ids) + len(req.out_ids)},
            "timings": {"ttft_ms": round(req.ttft_ms, 2), "total_ms": round((req.t_end - req.t_submit) * 1e3, 2)},
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages", [])
        tools = body.get("tools")
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 2048)
        temp = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20))
        seed = int(body.get("seed", int(time.time_ns()) & 0xFFFFFFFF))
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stream = bool(body.get("stream", False))

        # Support reasoning_effort / enable_thinking / chat_template_kwargs!
        ctk = body.get("chat_template_kwargs") or {}
        enable_thinking = body.get("enable_thinking", ctk.get("enable_thinking", None))
        reasoning_effort = body.get("reasoning_effort", ctk.get("reasoning_effort", None))
        if reasoning_effort == "none":
            reasoning_effort = "off"

        try:
            ids, starts_in_think, img_embs, img_pos, pos_3d, next_p3d = srv.build_prompt(
                messages, tools, enable_thinking, reasoning_effort
            )
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        req = GenRequest(
            prompt_ids=ids, max_tokens=max_tokens, temperature=temp, top_p=top_p, top_k=top_k,
            seed=seed, starts_in_think=starts_in_think, has_tools=bool(tools), tools=tools,
            stop_strings=list(stop), img_embs_f16=img_embs, img_pos_idx=img_pos,
            pos_3d=pos_3d, next_pos_3d=next_p3d,
        )
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        if stream:
            req.loop = asyncio.get_running_loop()
            req.async_q = asyncio.Queue()
            srv.submit(req)

            async def gen():
                in_think = starts_in_think
                prev_r, prev_c = "", ""
                cur_ids: List[int] = []
                while True:
                    tid = await req.async_q.get()
                    if tid is None:
                        break
                    if tid in EOS_IDS:
                        continue
                    cur_ids.append(tid)
                    full = srv.tokenizer.decode(cur_ids, skip_special_tokens=False)
                    r_txt, c_txt = split_reasoning_and_content(full, in_think)
                    delta: Dict[str, Any] = {}
                    if len(r_txt) > len(prev_r):
                        delta["reasoning_content"] = r_txt[len(prev_r):]
                        prev_r = r_txt
                    if len(c_txt) > len(prev_c) and not tools:
                        delta["content"] = c_txt[len(prev_c):]
                        prev_c = c_txt
                    if delta:
                        chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                if tools:
                    full = srv.tokenizer.decode([t for t in req.out_ids if t not in EOS_IDS], skip_special_tokens=False)
                    _, c_txt = split_reasoning_and_content(full, in_think)
                    tcs, cleaned = parse_tool_calls(c_txt, tools)
                    delta = {}
                    if cleaned:
                        delta["content"] = cleaned
                    if tcs:
                        delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(tcs)]
                        req.finish_reason = "tool_calls"
                    if delta:
                        chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                fin = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": req.finish_reason}],
                       "usage": {"prompt_tokens": len(ids), "completion_tokens": len(req.out_ids),
                                 "total_tokens": len(ids) + len(req.out_ids)}}
                yield f"data: {json.dumps(fin, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        loop = asyncio.get_running_loop()
        req.loop = loop
        req.done_fut = loop.create_future()
        srv.submit(req)
        await req.done_fut
        if req.error:
            return JSONResponse({"error": req.error}, status_code=500)
        clean_ids = [t for t in req.out_ids if t not in EOS_IDS]
        raw_text = srv.tokenizer.decode(clean_ids, skip_special_tokens=False)
        for ss in stop:
            if ss in raw_text:
                raw_text = raw_text.split(ss, 1)[0]
        reasoning, content = split_reasoning_and_content(raw_text, starts_in_think)
        tool_calls, content = parse_tool_calls(content, tools)
        finish_reason = "tool_calls" if tool_calls else req.finish_reason

        msg: Dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls

        return {
            "id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(req.out_ids),
                      "total_tokens": len(ids) + len(req.out_ids)},
            "timings": {"ttft_ms": round(req.ttft_ms, 2), "total_ms": round((req.t_end - req.t_submit) * 1e3, 2)},
        }

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/qwen4-35b-a3b-exl3-4.17bpw"))
    ap.add_argument("--b70-dir",   default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--host",      default="0.0.0.0")
    ap.add_argument("--port",      type=int, default=8080)
    ap.add_argument("--max-ctx",   type=int, default=1048576, help="Max Q8_0 KV context (0=auto max up to 1M)")
    ap.add_argument("--ngram-cache-mb", type=int, default=4096, help="Mac mini RAM cache MiB for 19.37 GiB Engram")
    ap.add_argument("--mtp-k",     type=int, default=4, help="MTP speculative draft depth (0..5)")
    ap.add_argument("--default-reasoning-effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--lazy-vision", action="store_true", help="Defer ViT preload until first image request")
    ap.add_argument("--preload-vision", action="store_true")
    ap.add_argument("--selftest",  action="store_true")
    args = ap.parse_args()

    srv = EngineServer(
        model_dir=os.path.abspath(args.model_dir),
        b70_dir=os.path.abspath(args.b70_dir),
        max_ctx=args.max_ctx,
        ngram_cache_mb=args.ngram_cache_mb,
        mtp_k=args.mtp_k,
        default_reasoning_effort=args.default_reasoning_effort,
        enable_vision=not args.no_vision,
        preload_vision=(not args.no_vision and not args.lazy_vision),
        run_selftest=args.selftest,
    )
    app = create_app(srv)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
