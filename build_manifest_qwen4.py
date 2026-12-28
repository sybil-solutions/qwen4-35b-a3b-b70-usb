#!/usr/bin/env python3
"""Build compact binary manifest qwen4_manifest.bin for qwen4_engine.cpp.
Parses model-00001..00003.safetensors, mtp4.safetensors, ngram_embedding.safetensors (all 128 shards!),
b70_qwen4_kernels.bin, and esimd_bins/*.bin in < 1 second.
Zero weight duplication on disk!
"""
import argparse, glob, json, os, struct, sys
from pathlib import Path

def _yaml(text):
    lines = [(len(l) - len(l.lstrip(" ")), l.strip()) for l in text.splitlines()
             if l.strip() and l.strip() not in ("---", "...")]
    def scalar(s):
        s = s.strip()
        if s.startswith("[") and s.endswith("]"):
            return [scalar(x) for x in s[1:-1].split(",") if x.strip()]
        if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
            return s[1:-1]
        if s in ("true", "false"): return s == "true"
        try: return int(s, 0)
        except ValueError: return s
    def block(i, ind):
        if lines[i][1].startswith("- "):
            out = []
            while i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
                lines[i] = (ind + 2, lines[i][1][2:])
                item, i = block(i, ind + 2)
                out.append(item)
            return out, i
        out = {}
        while i < len(lines) and lines[i][0] == ind:
            k, _, v = lines[i][1].partition(":")
            i += 1
            if v.strip(): out[k] = scalar(v)
            elif i < len(lines) and (lines[i][0] > ind or (lines[i][0] == ind and lines[i][1].startswith("- "))):
                out[k], i = block(i, lines[i][0])
            else: out[k] = None
        return out, i
    return block(0, lines[0][0])[0]

TYPE_MAP = {
    "global_id_offset": 0, "local_size": 1, "enqueued_local_size": 1,
    "num_work_groups": 2, "group_count": 2, "global_size": 3, "work_dimensions": 4,
    "arg_bypointer": 5, "arg_byvalue": 6, "const_base": 7,
}

def parse_zebin_kernel(path: str, name: str | None = None, short_name: str | None = None):
    elf = Path(path).read_bytes()
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
    def nm(s, tab=secs[shstrndx]):
        return elf[tab[4] + s[0] : elf.index(0, tab[4] + s[0])].decode()
    sec = {nm(s): s for s in secs}
    def body(s): return elf[s[4] : s[4] + s[5]]
    ze = _yaml(body(sec[".ze_info"]).decode())
    if name is None:
        info = ze["kernels"][0]
        kname = info["name"]
    else:
        info = next(k for k in ze["kernels"] if k["name"] == name)
        kname = name
    isa = bytearray(body(sec[f".text.{kname}"]))
    symtab, strtab = sec.get(".symtab"), sec.get(".strtab")
    if f".rel.text.{kname}" in sec:
        rel = body(sec[f".rel.text.{kname}"])
        for k in range(len(rel) // 16):
            off, rinfo = struct.unpack_from("<QQ", rel, 16 * k)
            st_name = struct.unpack_from("<I", elf, symtab[4] + (rinfo >> 32) * 24)[0]
            sym = elf[strtab[4] + st_name : elf.index(0, strtab[4] + st_name)].decode()
            if sym != "__INTEL_PATCH_CROSS_THREAD_OFFSET_OFF_R0":
                raise NotImplementedError(f"{kname}: unsupported relocation {sym}")
            struct.pack_into("<I", isa, off, 0)
    env = info["execution_env"]
    for chk in ("has_stack_calls", "private_size", "spill_size", "spill_mem_size", "scratch_mem_size", "slm_size"):
        if env.get(chk):
            raise RuntimeError(f"{kname}: execution_env.{chk} = {env[chk]} != 0")
    if env.get("grf_count", 128) != 128:
        raise RuntimeError(f"{kname}: grf_count = {env.get('grf_count')} != 128")
    payload = info.get("payload_arguments", [])
    pt = info.get("per_thread_payload_arguments") or []
    local_channels = 0
    if pt:
        if len(pt) == 1 and pt[0].get("arg_type") == "packed_local_ids":
            local_channels = 0
        elif (len(pt) == 1 and pt[0].get("arg_type") == "local_id" and pt[0].get("offset") == 0
              and pt[0].get("size") in (64, 128, 192)):
            local_channels = pt[0]["size"] // 64
        else:
            raise NotImplementedError(f"{kname}: per_thread_payload_arguments={pt}")
    ct_size = max((a["offset"] + a["size"] for a in payload), default=0)
    const_bytes = body(sec[".const"]) if ".const" in sec else b""
    return {
        "name": short_name or kname,
        "isa": bytes(isa),
        "const": bytes(const_bytes),
        "simd": env["simd_size"],
        "inline_size": env.get("inline_data_payload_size", 0),
        "skip": env.get("offset_to_skip_per_thread_data_load", 0),
        "local_channels": local_channels,
        "ct_size": ct_size,
        "payload": payload,
    }

CL_KERNELS = [
    "copy_u4", "zero_u4", "copy_i32",
    "decode_embed_k6_batch", "init_streams_and_ple_sram", "init_streams_from_vram_f16",
    "f16_gemm_f16in_act_batch", "f16_gemm_f16in_act_b4",
    "gr_rmsnorm_f16_batch", "gr_apply_and_rmsnorm_f16", "gr_rmsnorm_f16_q8_batch", "gr_apply_and_rmsnorm_f16_q8",
    "gr_rmsnorm_f16_i8s_batch", "gr_apply_and_rmsnorm_f16_i8s", "gr_red_apply_and_rmsnorm_f16_i8s", "quant_f16_to_i8_row", "gr_up_mix_coal_b4", "gr_apply_batch",
    "ple_gate_norm_batch", "ple_dilated_conv_add_batch", "ple_conv_replay_only", "ple_dilated_conv_add_multi",
    "gdn_conv_silu_batch", "gdn_conv_silu_pf", "gdn_conv_state_save", "gdn_pre_norm_ab_pf",
    "gdn_delta_norm_batch_fast", "gdn_rmsnorm_gate_batch",
    "gdn_rmsnorm_gate_had_blk", "gdn_conv_silu_prenorm_batch", "gdn_conv_silu_prenorm_mblk",
    "gdn_conv_replay_batch", "gdn_conv_replay_prenorm_batch", "gdn_delta_replay_batch",
    "gdn_conv_silu_multi", "gdn_delta_norm_multi",
    "qsa_norm_rope_kv_q8_batch", "qsa_kv_only_q8_batch",
    "qsa_idx_qk_update_ring", "qsa_idx_pool_blocks_ring",
    "qsa_idx_score_blocks_f16", "qsa_idx_select_top512_f16",
    "qsa_causal_attn_q8_gqa4_dp4a_v2",
    "qsa_causal_attn_q8_gqa4_dp4a_split", "qsa_split_combine",
    "qsa_norm_rope_kv_q8_multi", "qsa_causal_attn_q8_multi",
    "shared_swiglu_hadd_batch_blk",
    "router_topk8_m1", "router_topk8_group_batch",
    "moe_k4_had_gu_m1", "moe_k4_swiglu_hadd_m1", "moe_k4_combine_apply_m1",
    "moe_k4_had_gu_grp", "moe_k4_swiglu_hadd_grp", "moe_k4_combine_apply_grp_batch",
    "mtp_pre_fc_norms_exact", "mtp_add_eh_batch",
    "argmax_stage1_batch", "argmax_stage2_batch",
    "topk32_stage1_batch", "topk32_stage2_batch",
    "df2_capture_tap", "df2_prepare_block_ids", "df2_f16_reduce",
    "df2_rmsnorm_f16", "df2_rmsnorm_compact_mblk", "df2_grouped_conv_f16", "df2_qk_norm_rope_kv",
    "df2_swa_attn_split", "df2_swa_attn_combine", "df2_swiglu_f16",
    "gr_up_sum4", "gr_up_sum4_f32", "router_topk8_par", "router_pack_cnt", "router_pack_groups",
    "copy_slots_u4",
    "ple_dilated_conv_add_mblk", "ple_conv_replay_mblk",
    "gdn_conv_silu_mblk", "gdn_delta_norm_mblk",
    "gdn_conv_replay_mblk", "gdn_conv_replay_prenorm_mblk", "gdn_delta_replay_mblk",
    "qsa_norm_rope_kv_q8_mblk", "qsa_causal_attn_q8_mblk_split",
    "df2_prepare_mblk_ids", "df2_qk_norm_rope_kv_mblk", "df2_swa_attn_split_mblk",
    "ple_dilated_conv_add_mblk_wr", "gdn_conv_silu_prenorm_mblk_wr", "gather_last_streams_mblk",
    "df2_rmsnorm_f16_i8", "df2_rmsnorm_compact_mblk_i8", "df2_grouped_conv_i8",
    "df2_swa_attn_combine_i8", "df2_swiglu_i8", "gr_red_silu_i8_inj", "lm_red_topk32_stage1",
    "moe_k4_had_gu_grp_dual", "gr_red_silu_f16_inj", "df2_conv_res_rmsnorm_i8", "qsa_split_combine_had",
    "df2_conv_res_rmsnorm_f16", "router_red_topk8_par",
    "vnni_fwht_k_pass", "vnni_fwht_n_pass", "shared_swiglu_i8", "gdn_rmsnorm_gate_i8",
    "quant_f16_to_q8g128_vnni", "shared_swiglu_f16", "router_pack_1wg",
    "quant_f16_to_i8_g128_w", "quant_f16_to_i8_g128_x", "gdn_rmsnorm_gate_i8_g128",
    "qsa_split_combine_i8_g128", "shared_swiglu_i8_g128", "lm_red_topk32_stage1_f16",
    "quant_f16_to_q4_g128_w", "df2_rmsnorm_f16_i8_p", "df2_grouped_conv_i8_p",
    "df2_qk_norm_rope_kv_mblk_p", "df2_conv_res_rmsnorm_i8_p", "df2_finish_conv_res_p", "topk32_stage1_f16",
    "quant_f16_to_q4_g32_w", "quant_f16_to_i8_g32_x", "df2_rmsnorm_f16_p",
    "df2_grouped_conv_f16_prep_p", "df2_conv_res_rmsnorm_f16_p",
    "gdn_rmsnorm_gate_f16_am", "qsa_split_combine_am", "quant_f16_to_i8_from_am", "quant_f16_to_i8_g128_xt",
    "df2_qk_norm_rope_kv_p", "gdn_conv_advance_batch", "gdn_conv_advance_mblk",
    "quant_f16_am_blk", "df2_swiglu_f16_am_p", "df2_swac_f16_am", "df2_conv_prep_f16_am_p",
    "df2_conv_res_ss_am_p", "df2_rmsnorm_ss_am_p", "df2_rmsnorm_from_ss_am_i8",
    "df2_fin_conv_cm_p", "df2_rmsnorm_cm_i8_g128",
    "pack_i8_vnni512",
    "gr_up_split4_red_f16_i8", "gr_up_split4_red_f16_am",
    "gr_up_split4_red_f16_am16", "quant_f16_to_i8_from_am128",
    "gdn_conv_silu_prenorm_mblk_par", "gdn_conv_silu_prenorm_batch_par",
    "topk32_stage2_fast",
    "gr_red_silu_am8", "quant_f32_to_i8_256",
    "gr_rmsnorm_i8s_p1", "gr_apply_rmsnorm_i8s_p1", "gr_rmsnorm_i8s_p2",
    "router_red_topk8_shg_par",
    "df2_swa_attn_gqa2_split", "df2_swa_attn_gqa2_mblk_split",
    "df2_swa_attn_gqa4_split", "df2_swa_attn_gqa4_mblk_split",
]

ESIMD_KERNELS = [
    "EsimdHadInBatch", "EsimdReduceFwhtBatch", "EsimdReduceFwhtF16Batch", "EsimdReduceSiluF16",
    "EsimdGemvK4", "EsimdGemvK5", "EsimdGemvK6", "EsimdGemvK8",
    "EsimdDpasK8MB4", "EsimdDpasK8MB8", "EsimdDpasK8MB32", "EsimdDpasK8MB64",
    "EsimdDpasK6MB4", "EsimdDpasK6MB8", "EsimdDpasK6MB32",
    "EsimdDpasK5MB4", "EsimdDpasK5MB8", "EsimdDpasK5MB16", "EsimdDpasK5MB32",
    "EsimdDpasK4MB4", "EsimdDpasK4MB8", "EsimdDpasK4MB64",
    "EsimdDequantK8Vnni", "EsimdDequantK4Vnni", "EsimdGemmVnniDirect32x32",
    "EsimdMoeK4GuM1", "EsimdMoeK4DownM1",
    "EsimdMoeK4GuMB4", "EsimdMoeK4DownMB4",
    "EsimdMoeK4GuMB8", "EsimdMoeK4DownMB8", "EsimdMoeK4GuMB8NT4", "EsimdMoeK4DownMB8NT4",
    "EsimdMoeK4GuGrp16", "EsimdMoeK4DownGrp16", "EsimdMoeK4GuGrp16NT4", "EsimdMoeK4DownGrp16NT4",
    "EsimdMoeK4GuGrp32", "EsimdMoeK4DownGrp32",
    "EsimdMoeK4GuGrp64", "EsimdMoeK4DownGrp64",
    "EsimdF16Gemm2D32x32", "EsimdF16Gemm2D64x16", "EsimdF16GemvM1", "EsimdF16Gemm2D8x16",
    "EsimdGrUpMix2D32x16", "EsimdGrUpMix2D8x16", "EsimdGrUpMix2D8x16Split",
    "EsimdGdnDeltaPrefill4Fast", "EsimdGdnDeltaMblk4Fast", "EsimdGdnDeltaReplay4Fast", "EsimdGdnDeltaReplayMblk4Fast",
    "EsimdIdxScoreDpas8x16H4F16", "EsimdQsaAttnGqa8Dpas",
    "EsimdQ8Gemm8x16", "EsimdQ8Gemm16x16", "EsimdQ8Gemm32x32", "EsimdGrUpMixQ8_8x16", "EsimdGrUpMixQ8_32x16",
    "EsimdReduceSiluF16Inj", "EsimdF16Gemm2D8x16Inj", "EsimdF16Gemm2D16x16Inj", "EsimdGrUpMix2D16x16Split",
    "EsimdMoeK4GuGrp8SwiGlu", "EsimdMoeK4GuGrp16SwiGlu",
    "EsimdF16Gemm2D32x16Inj", "EsimdGrUpMix2D8x16Batched",
    "EsimdQ8G128Gemm8x16Inj", "EsimdQ8G128Gemm16x16Inj", "EsimdQ8G128Gemm32x16Inj", "EsimdGrUpMixQ8G128_8x16Batched",
    "EsimdGdnDeltaPrefill4FastBf16", "EsimdGdnDeltaMblk4FastBf16", "EsimdGdnDeltaReplay4FastBf16", "EsimdGdnDeltaReplayMblk4FastBf16",
    "EsimdInt8G128Gemm8x16Inj", "EsimdInt8G128Gemm16x16Inj", "EsimdInt8G128Gemm32x16Inj", "EsimdGrUpMixInt8G128_8x16Batched",
    "EsimdGdnDeltaMblk4FastBf16Wr", "EsimdGdnDeltaCommit4Bf16", "EsimdGdnDeltaCommitMblk4Bf16", "EsimdReduceSiluI8Inj",
    "EsimdInt82DGemm8x16Inj", "EsimdInt82DGemm16x16Inj", "EsimdInt82DGemm32x16Inj", "EsimdGrUpMixInt82D8x16Batched",
    "EsimdInt82DGemm8x16", "EsimdInt82DGemm16x16", "EsimdInt82DGemm32x16",
    "EsimdHadInDual", "EsimdDpasK8MB16", "EsimdDpasK8MB32NT2", "EsimdDpasK5MB32NT2", "EsimdGrUpMixInt82D32x16Batched",
    "EsimdInt82DG128Gemm8x16", "EsimdInt82DG128Gemm16x16", "EsimdInt82DG128Gemm32x16", "EsimdInt82DG128Gemm16x32",
    "EsimdInt82DGemm16x32", "EsimdDpasK5MB16F16", "EsimdDpasK5MB32NT2F16",
    "EsimdDequantK5Vnni", "EsimdGrUpMixInt82D16x16Batched",
    "EsimdLmHeadI8G128Topk8x16", "EsimdLmHeadI8G128Topk16x16", "EsimdLmHeadI8G128Topk32x16",
    "EsimdLmHeadQ4G128Topk8x16", "EsimdLmHeadQ4G128Topk16x16", "EsimdLmHeadQ4G128Topk32x16",
    "EsimdInt82DG128Gemm8x16F16", "EsimdInt82DG128Gemm16x16F16", "EsimdInt82DG128Gemm32x16F16",
    "EsimdQ4G128Gemm8x16F16", "EsimdQ4G128Gemm16x16F16", "EsimdQ4G128Gemm32x16F16",
    "EsimdGrUpMix2D16x16Batched", "EsimdGrUpMixQ8G128_16x16Batched",
    "EsimdQ4G32Gemm8x32F16", "EsimdQ4G32Gemm16x32F16", "EsimdQ4G32Gemm32x32F16",
    "EsimdInt82DGemm32x32",
    "EsimdInt82DGemm8x16L2C", "EsimdInt82DGemm16x16L2C", "EsimdInt82DGemm32x16L2C",
    "EsimdInt82DGemm16x32L2C", "EsimdInt82DGemm32x32L2C",
    "EsimdQ4G128Gemm8x32F16", "EsimdQ4G128Gemm16x32F16", "EsimdQ4G128Gemm32x32F16",
    "EsimdGrUpMixInt82D8x16Split4", "EsimdGrUpMixInt82D16x16Split4", "EsimdGrUpMixInt82D32x16Split4", "EsimdGrUpMixInt82D32x16Split4L2C",
    "EsimdHcInjF16", "EsimdInt82DGemm32x16HcDown", "EsimdInt82DGemm32x16HcDownL2C",
    "EsimdMoeHadGuDual", "EsimdMoeSwigluHadd", "EsimdMoeCombineApply", "EsimdDpasK5LmTopk8", "EsimdLmRedTopk32",
    "EsimdRouterPackCnt", "EsimdRouterPackGroups", "EsimdRouterPack1Pass64",
    "EsimdRouterPack1Pass128", "EsimdRouterPack1Pass256",
    "EsimdTopk1F16",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/qwen4-35b-a3b-exl3-4.17bpw"))
    ap.add_argument("--dflash2-dir", default=os.path.expanduser("~/models/qwen4-35b-a3b-dflash2"))
    ap.add_argument("--b70-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model_dir   = os.path.abspath(args.model_dir)
    dflash2_dir = os.path.abspath(args.dflash2_dir)
    b70_dir     = os.path.abspath(args.b70_dir)
    out_path    = args.out or os.path.join(b70_dir, "qwen4_manifest.bin")

    shard_files = sorted(glob.glob(f"{model_dir}/model-*.safetensors"))
    mtp_file    = os.path.join(model_dir, "mtp4.safetensors")
    ngram_file  = os.path.join(model_dir, "ngram_embedding.safetensors")
    df2_file    = os.path.join(dflash2_dir, "model.safetensors")
    if os.path.exists(mtp_file):   shard_files.append(mtp_file)
    if os.path.exists(ngram_file): shard_files.append(ngram_file)
    has_df2 = os.path.exists(df2_file)
    if has_df2:                    shard_files.append(df2_file)
    shard_id = {p: i for i, p in enumerate(shard_files)}

    hdrs = {}
    key_to_bn = {}
    for p in shard_files:
        with open(p, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(hl))
            hdrs[p] = (8 + hl, h)
            if p != df2_file:
                for k in h:
                    if k != "__metadata__":
                        key_to_bn[k] = p

    DTYPE_MAP = {"F16": 0, "BF16": 1, "F32": 2, "I16": 3, "I32": 4, "I64": 5, "U8": 6}
    def loc(key, force_bn=None):
        if force_bn == "ngram_embedding.safetensors":
            bn = ngram_file
        elif force_bn == "dflash2":
            bn = df2_file
        else:
            bn = force_bn or key_to_bn[key]
        base, h = hdrs[bn]
        a, b = h[key]["data_offsets"]
        dt = DTYPE_MAP.get(h[key]["dtype"], 0)
        return (shard_id[bn], dt, base + a, b - a)

    named = {}
    def add(alias, key, force_bn=None):
        named[alias] = loc(key, force_bn)

    add("embed_tokens.trellis", "model.language_model.embed_tokens.trellis")
    add("embed_tokens.signs",   "model.language_model.embed_tokens.signs")
    add("lm_head.trellis",      "lm_head.trellis")
    add("lm_head.suh",          "lm_head.suh")
    add("lm_head.svh",          "lm_head.svh")
    add("final_hc.hc_norm",     "model.language_model.hyper_connection_mixer.hc_norm.weight")
    add("final_hc.down",        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
    add("final_hc.up",          "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")

    # PLE dense tensors (Layer 1)
    pp = "model.language_model.layers.1.ple"
    for suf in ("conv1d.weight", "key_proj.weight", "value_proj.weight",
                "norm_conv.weight", "norm_key.weight", "norm_query.weight"):
        add(f"ple.{suf}", f"{pp}.{suf}")

    # Engram n-gram table on Mac mini (128 shards + aux!)
    npfx = f"{pp}.ple_embedding.ngram_embedding"
    for suf in ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers"):
        add(f"ngram.{suf}", f"{npfx}.{suf}", force_bn="ngram_embedding.safetensors")
    for s_i in range(128):
        add(f"ngram.shard_{s_i}", f"{npfx}.shard_{s_i}.trellis", force_bn="ngram_embedding.safetensors")

    # All 40 trunk layers dense tensors
    for l in range(40):
        lp = f"model.language_model.layers.{l}"
        for site in ("attn_hyper_connection", "mlp_hyper_connection"):
            add(f"L{l}.{site}.hc_norm", f"{lp}.{site}.hc_norm.weight")
            add(f"L{l}.{site}.down",    f"{lp}.{site}.input_mix_weight_down.weight")
            add(f"L{l}.{site}.up",      f"{lp}.{site}.input_mix_weight_up.weight")
            add(f"L{l}.{site}.inject",  f"{lp}.{site}.block_inject_weight.weight")
        if l % 4 != 3:
            for p in ("in_proj_qkv", "in_proj_z", "out_proj"):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.gdn.{p}.{s}", f"{lp}.linear_attn.{p}.{s}")
            for p in ("in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"):
                add(f"L{l}.gdn.{p}", f"{lp}.linear_attn.{p}")
        else:
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                for s in ("trellis", "suh", "svh"):
                    add(f"L{l}.qsa.{p}.{s}", f"{lp}.self_attn.{p}.{s}")
            add(f"L{l}.qsa.q_norm", f"{lp}.self_attn.q_norm.weight")
            add(f"L{l}.qsa.k_norm", f"{lp}.self_attn.k_norm.weight")
            for s in ("trellis", "suh", "svh"):
                add(f"L{l}.qsa.idx_qk.{s}", f"{lp}.self_attn.indexer.index_qk_proj.{s}")
            add(f"L{l}.qsa.idx_qln", f"{lp}.self_attn.indexer.q_layernorm.weight")
            add(f"L{l}.qsa.idx_kln", f"{lp}.self_attn.indexer.k_layernorm.weight")
        add(f"L{l}.router",      f"{lp}.mlp.gate.weight")
        add(f"L{l}.shared_gate", f"{lp}.mlp.shared_expert_gate.weight")
        for p in ("gate_proj", "up_proj", "down_proj"):
            for s in ("trellis", "suh", "svh"):
                add(f"L{l}.shared.{p}.{s}", f"{lp}.mlp.shared_expert.{p}.{s}")

    # MTP layer (mtp4.safetensors)
    has_mtp = "mtp.pre_fc_norm_embedding.weight" in key_to_bn
    if has_mtp:
        add("mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_embedding.weight")
        add("mtp.pre_fc_norm_hidden",    "mtp.pre_fc_norm_hidden.weight")
        for fc in ("fc_embedding", "fc_hidden"):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.{fc}.{s}", f"mtp.{fc}.{s}")
        add("mtp.final_hc.hc_norm", "mtp.hyper_connection_mixer.hc_norm.weight")
        add("mtp.final_hc.down",    "mtp.hyper_connection_mixer.input_mix_weight_down.weight")
        add("mtp.final_hc.up",      "mtp.hyper_connection_mixer.input_mix_weight_up.weight")
        mp = "mtp.layers.0"
        for site in ("attn_hyper_connection", "mlp_hyper_connection"):
            add(f"mtp.L0.{site}.hc_norm", f"{mp}.{site}.hc_norm.weight")
            add(f"mtp.L0.{site}.down",    f"{mp}.{site}.input_mix_weight_down.weight")
            add(f"mtp.L0.{site}.up",      f"{mp}.{site}.input_mix_weight_up.weight")
            add(f"mtp.L0.{site}.inject",  f"{mp}.{site}.block_inject_weight.weight")
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.L0.qsa.{p}.{s}", f"{mp}.self_attn.{p}.{s}")
        add("mtp.L0.qsa.q_norm", f"{mp}.self_attn.q_norm.weight")
        add("mtp.L0.qsa.k_norm", f"{mp}.self_attn.k_norm.weight")
        for s in ("trellis", "suh", "svh"):
            add(f"mtp.L0.qsa.idx_qk.{s}", f"{mp}.self_attn.indexer.index_qk_proj.{s}")
        add("mtp.L0.qsa.idx_qln", f"{mp}.self_attn.indexer.q_layernorm.weight")
        add("mtp.L0.qsa.idx_kln", f"{mp}.self_attn.indexer.k_layernorm.weight")
        add("mtp.L0.router",      f"{mp}.mlp.gate.weight")
        add("mtp.L0.shared_gate", f"{mp}.mlp.shared_expert_gate.weight")
        for p in ("gate_proj", "up_proj", "down_proj"):
            for s in ("trellis", "suh", "svh"):
                add(f"mtp.L0.shared.{p}.{s}", f"{mp}.mlp.shared_expert.{p}.{s}")

    # RadixArk Qwen4-35B-A3B-Dflash2 (7-token parallel block-diffusion drafter!)
    if has_df2:
        add("df2.fc.weight",               "fc.weight",                                      force_bn="dflash2")
        add("df2.hidden_norm.weight",      "hidden_norm.weight",                             force_bn="dflash2")
        add("df2.norm.weight",             "norm.weight",                                    force_bn="dflash2")
        add("df2.sel.hidden_proj",         "candidate_selector.hidden_projection.weight",    force_bn="dflash2")
        add("df2.sel.pred_codebook",       "candidate_selector.predecessor_codebook",        force_bn="dflash2")
        add("df2.sel.succ_codebook",       "candidate_selector.successor_codebook",          force_bn="dflash2")
        for l in range(5):
            dp = f"layers.{l}"
            for alias, k in [
                ("in_ln",     f"{dp}.input_layernorm.weight"),
                ("post_ln",   f"{dp}.post_attention_layernorm.weight"),
                ("ac_base",   f"{dp}.attention_conv.base_kernel"),
                ("ac_proj",   f"{dp}.attention_conv.kernel_projection.weight"),
                ("mc_base",   f"{dp}.mlp_conv.base_kernel"),
                ("mc_proj",   f"{dp}.mlp_conv.kernel_projection.weight"),
                ("q_proj",    f"{dp}.self_attn.q_proj.weight"),
                ("k_proj",    f"{dp}.self_attn.k_proj.weight"),
                ("v_proj",    f"{dp}.self_attn.v_proj.weight"),
                ("o_proj",    f"{dp}.self_attn.o_proj.weight"),
                ("q_norm",    f"{dp}.self_attn.q_norm.weight"),
                ("k_norm",    f"{dp}.self_attn.k_norm.weight"),
                ("gate_proj", f"{dp}.mlp.gate_proj.weight"),
                ("up_proj",   f"{dp}.mlp.up_proj.weight"),
                ("down_proj", f"{dp}.mlp.down_proj.weight"),
            ]:
                add(f"df2.L{l}.{alias}", k, force_bn="dflash2")

    # All 40*256 = 10,240 trunk experts + 256 MTP experts -> 9 sub-tensors per expert:
    # (down.suh, down.svh, down.trellis, gate.suh, gate.svh, gate.trellis, up.suh, up.svh, up.trellis)
    experts = []
    def collect_exp(prefix):
        for e in range(256):
            ep = f"{prefix}.mlp.experts.{e}"
            rec = []
            for p in ("down_proj", "gate_proj", "up_proj"):
                for s in ("suh", "svh", "trellis"):
                    rec.append(loc(f"{ep}.{p}.{s}"))
            experts.append(rec)
    for l in range(40):
        collect_exp(f"model.language_model.layers.{l}")
    if has_mtp:
        collect_exp("mtp.layers.0")

    # Parse all OpenCL + ESIMD ZEBin kernels
    cl_bin = os.path.join(b70_dir, "b70_qwen4_kernels.bin")
    kernels = [parse_zebin_kernel(cl_bin, kn, kn) for kn in CL_KERNELS]
    for ek in ESIMD_KERNELS:
        ep = os.path.join(b70_dir, "esimd_bins", f"{ek}.bin")
        kernels.append(parse_zebin_kernel(ep, None, ek))

    # Write binary manifest: magic "QW4B70M1"
    with open(out_path, "wb") as f:
        f.write(b"QW4B70M1")
        f.write(struct.pack("<IIII", len(shard_files), len(named), len(experts), len(kernels)))
        # 1. Shard paths
        for p in shard_files:
            pb = p.encode()
            f.write(struct.pack("<I", len(pb)))
            f.write(pb)
        # 2. Named tensors
        for k, (sid, dt, off, nb) in sorted(named.items()):
            kb = k.encode()
            f.write(struct.pack("<HIIQQ", len(kb), sid, dt, off, nb))
            f.write(kb)
        # 3. Experts (each has 9 (sid:u32, off:u64, nb:u64))
        for rec in experts:
            for sid, _dt, off, nb in rec:
                f.write(struct.pack("<IQQ", sid, off, nb))
        # 4. Kernels
        for k in kernels:
            nb = k["name"].encode()
            pargs = [a for a in k["payload"] if a["arg_type"] in TYPE_MAP]
            f.write(struct.pack("<HIIIIIIII",
                len(nb), k["simd"], k["inline_size"], k["skip"], k["local_channels"],
                k["ct_size"], len(pargs), len(k["isa"]), len(k["const"])))
            f.write(nb)
            for a in pargs:
                at = TYPE_MAP[a["arg_type"]]
                f.write(struct.pack("<iiIII",
                    at, a.get("arg_index", -1), a["offset"], a["size"], a.get("source_offset", 0)))
            f.write(k["isa"])
            if k["const"]:
                f.write(k["const"])

    print(f"Wrote {out_path}: {len(shard_files)} shards, {len(named)} named tensors, "
          f"{len(experts)} experts ({40*256} trunk + {256 if has_mtp else 0} MTP), "
          f"{len(kernels)} kernels ({os.path.getsize(out_path)/1e6:.2f} MB)!")

if __name__ == "__main__":
    main()
