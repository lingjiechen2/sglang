"""Quantized copies of UNO's folded draft weights (``--uno-draft-weight-quant``).

With ``--uno-fused-lora`` every draft GEMM reads one folded weight ``[W; A]``
(see lora/backend/uno_fused_lora.py). A quantized draft replaces that GEMM with a
weight-only INT4 Humming GEMM (group-128 scales) over the same folded rows, so the
base weight and the LoRA-A rows are read in the low-precision copy. Verify forwards
keep reading the bf16 rows ``W``, and the
worker verifies the seed row and the clean token in that bf16 verify, so
committed tokens still follow the target model exactly.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

#
# The kinds --uno-draft-weight-quant takes are declared on the field itself
# (arg_groups/fields/spec.py); "bf16" runs the quantized verify layout with unquantized
# drafts and never reaches this module.



# Env switches removed with the features they drove, as name -> (why, values that asked for
# what this code still does). A value that asked for something else is rejected rather than
# ignored: a stale script that still passes one would otherwise start cleanly and quietly
# produce numbers for a different configuration than the caller believes they asked for. A
# value that happens to name the surviving behaviour only gets a warning -- sbatch inherits
# the submitting shell, so a leftover export must not be able to fail an unrelated job.
_REMOVED_ENV = {
    "UNO_DRAFT_INT4_ACT": (
        "W4A8 draft activations were removed on 2026-11-18; the INT4 draft GEMMs are "
        "weight-only (W4A16). It cut one forward's draft GEMMs from 7.49 to 6.52 ms at 64 "
        "rows but cost ~1.8-2% acceptance length, and nothing shipped with it on.",
        ("bf16",),
    ),
    "UNO_DRAFT_HUMMING_PDL": (
        "the Humming PDL patch was removed on 2026-11-18. Its +1.2% at c=8 was a single "
        "seed, smaller than the baseline's own 4-seed spread, and it rewrote the installed "
        "humming package at runtime.",
        ("0",),
    ),
    "UNO_DRAFT_INT4_GROUP": (
        "the INT4 scale group is fixed at 128 since 2026-11-18. Per-channel scales only "
        "ever won on the removed W4A8 path.",
        ("128",),
    ),
    "UNO_DRAFT_INT4_KERNEL": (
        "the Marlin INT4 draft GEMM was removed on 2026-11-26; Humming is the only INT4 "
        "kernel left. Measured end to end on H200 (TP=1, 5 datasets x 3 seeds, paired on "
        "one node): Humming-only over Marlin-only is +11-12% at 64 draft rows (c=8, B8 and "
        "tree 8-16-16) and -1 to -1.6% at 8-16 rows (c=1), where the 8/16-row buckets are "
        "simply untuned for Humming -- untuned against untuned, Humming already won at 8 "
        "rows (5.54 vs 5.90 ms per forward).",
        ("humming",),
    ),
    "UNO_DRAFT_MARLIN_TUNED": (
        "the Marlin launch table went away with Marlin on 2026-11-26.",
        ("0",),
    ),
    "UNO_DRAFT_HUMMING_MIN_ROWS": (
        "there is no Marlin/Humming crossover left to place since 2026-11-26: Humming "
        "runs at every row count.",
        (),
    ),
    "UNO_DRAFT_QUANT_LM_HEAD": (
        "the draft lm_head is always quantized since 2026-11-26. Measured both ways "
        "(skip75 B8 int4, H200, 5 datasets, 1 seed, paired): bf16 costs 1.4% throughput at "
        "c=1 and gains 0.9% at c=8, both inside the single-seed spread, so there was nothing "
        "for the switch to decide and every result we report was taken with it quantized.",
        ("1",),
    ),
    "UNO_DRAFT_LM_HEAD_MAX_ROWS": (
        "the draft lm_head shares the folded GEMMs' row limit since 2026-11-26. Its own "
        "limit existed because Marlin lost on the lm_head shape at 36 rows while still "
        "winning on the GEMMs at 64; with Marlin gone both are 256 and the min() was a no-op. "
        "Use UNO_DRAFT_QUANT_MAX_ROWS to move both together.",
        ("256",),
    ),
    "UNO_DRAFT_QUANT_SKIPPED": (
        "the env switch was removed on 2026-11-26, when --uno-draft-quant-skipped moved its "
        "default to 'auto'. =1 forced it on, which is now what you get without asking. =0 "
        "did not mean 'off' -- it only declined to force -- so a script setting it to 0 to "
        "get the plain base path must now pass --uno-draft-quant-skipped off instead.",
        ("1",),
    ),
    "UNO_DRAFT_HUMMING_TUNED": (
        "the Humming launch table is always on since 2026-11-27. Measured end to end on "
        "H200 (TP=1, linear B8, 5 datasets, one seed, both arms paired on one GPU): at 64 "
        "draft rows (c=8) the table is +1.8% throughput at 0.997x acceptance length, i.e. "
        "+2.1% speed once acceptance is divided out, and all 5 datasets gain (+1.1 to "
        "+3.6%). At 8 draft rows (c=1) it is a no-op, as the code says it should be -- the "
        "table only replaces the (56, 64] bucket -- and the arms there differ by 0.9993 to "
        "1.0016x once acceptance is divided out.",
        ("1",),
    ),
    "UNO_DRAFT_FP8_KEYS": (
        "the FP8 draft weights were removed on 2026-11-26 together with Marlin, which was "
        "the only kernel that ran them. FP8 never beat INT4 (c=1 x1.06-1.12 vs x1.14-1.17) "
        "and the mixed-precision path never shipped on.",
        (),
    ),
}


def _reject_removed_env() -> None:
    for name, (why, kept) in _REMOVED_ENV.items():
        value = os.environ.get(name)
        if value in (None, ""):
            continue
        if value in kept:
            logger.warning("%s is no longer read: %s Unset it.", name, why)
            continue
        raise ValueError(f"{name}={value!r} is no longer supported: {why} Unset it.")


_reject_removed_env()


# The Humming draft GEMMs are weight-only: INT4 weights, bf16 activations (W4A16). A W4A8
# variant (UNO_DRAFT_INT4_ACT=int8, per-row int8 activations on the int8 wgmma path) was
# measured and dropped on 2026-11-18: it cut one forward's draft GEMMs from 7.49 to 6.52 ms
# at 64 rows but cost ~1.8-2% acceptance length, and nothing shipped with it on.
#
# Largest draft row count that reads the quantized weight; wider drafts fall back to the
# bf16 folded GEMM. Humming beats that bf16 GEMM (13.9 ms per forward) out to 256 rows.
# UNO_DRAFT_QUANT_MAX_ROWS overrides it.
DRAFT_QUANT_MAX_ROWS = 256


# Humming tuning configs for the draft GEMMs in the row bucket (56, 64] (linear B8
# at 8 running requests drafts 64 rows): (N, K) -> Humming TuningConfig. Humming's
# own sm90 heuristic picks block (64, 256, 64) / warp (64, 32, 64) with stream-K for
# every shape. A sweep over tile geometry, pipeline stages, CTAs per SM, stream-K,
# raster order and activation multicast on H200 (Qwen3.8-27B folded draft shapes,
# 6 weight copies per shape in one CUDA graph) cut one forward's draft GEMMs from
# 8.30 to 7.49 ms at 64 rows. Other row buckets keep the heuristic; the table is
# used only on 132-SM devices (num_sms is part of each config), and any shape, rank or
# device it does not cover falls back to the heuristic on its own, so it is always on.
_HUMMING_TUNED_ROWS = 64
_HUMMING_TUNED_SMS = 132
_HUMMING_COMMON = {
    "use_f16_accum": False,
    "use_warp_spec": True,
    "use_tma": True,
    "use_mbarrier": True,
    "num_sms": _HUMMING_TUNED_SMS,
    "multi_cast_size_a": 1,
}
_HUMMING_TUNED = {
    (14464, 5120): dict(  # attention qkv: 27.0 -> 23.9 us
        _HUMMING_COMMON, block_shape=[64, 128, 128], warp_shape=[64, 32, 64], use_stream_k=False,
        num_stages=5, num_ctas_per_sm=1, raster_group_m=1, reduce_overlap_last_stage_only=True,
    ),
    (16640, 5120): dict(  # GDN in_proj: 28.7 -> 24.2 us
        _HUMMING_COMMON, block_shape=[64, 128, 128], warp_shape=[64, 32, 64], use_stream_k=False,
        num_stages=5, num_ctas_per_sm=1, raster_group_m=1, reduce_overlap_last_stage_only=False,
    ),
    (5248, 6144): dict(  # attention o_proj, GDN out_proj: 15.9 -> 15.3 us
        _HUMMING_COMMON, block_shape=[64, 128, 128], warp_shape=[64, 32, 64], use_stream_k=True,
        num_stages=4, num_ctas_per_sm=1, raster_group_m=1, reduce_overlap_last_stage_only=True,
    ),
    (34944, 5120): dict(  # MLP gate_up: 54.0 -> 48.0 us
        _HUMMING_COMMON, block_shape=[64, 256, 64], warp_shape=[64, 64, 64], use_stream_k=True,
        num_stages=3, num_ctas_per_sm=2, raster_group_m=77, reduce_overlap_last_stage_only=True,
    ),
    (5248, 17408): dict(  # MLP down: 31.4 -> 29.7 us
        _HUMMING_COMMON, block_shape=[64, 128, 128], warp_shape=[64, 32, 64], use_stream_k=True,
        num_stages=4, num_ctas_per_sm=1, raster_group_m=22, reduce_overlap_last_stage_only=True,
    ),
    (248320, 5120): dict(  # draft lm_head (once per forward): 351 -> 286 us
        _HUMMING_COMMON, block_shape=[64, 512, 64], warp_shape=[64, 64, 64], use_stream_k=True,
        num_stages=6, num_ctas_per_sm=1, raster_group_m=1, reduce_overlap_last_stage_only=True,
    ),
    # Rank-0 folds of skip-adapter layers (--uno-draft-quant-skipped), own sweep at 64 rows
    # (multicast winners left out). qkv / o / in_proj rank-0 shapes keep the folded-shape configs
    # (same winners); MLP shapes differ:
    (34816, 5120): dict(  # MLP gate_up, rank 0: heuristic 54.0 -> 46.4 us
        _HUMMING_COMMON, block_shape=[64, 512, 64], warp_shape=[64, 64, 64], use_stream_k=True,
        num_stages=6, num_ctas_per_sm=1, raster_group_m=1, reduce_overlap_last_stage_only=True,
    ),
    (5120, 17408): dict(  # MLP down, rank 0: heuristic 30.7 -> 28.5 us
        _HUMMING_COMMON, block_shape=[64, 256, 64], warp_shape=[64, 32, 64], use_stream_k=True,
        num_stages=6, num_ctas_per_sm=1, raster_group_m=1, reduce_overlap_last_stage_only=True,
    ),
}


def _humming_tuning(layer, n: int, k: int):
    """Humming's heuristic table with the tuned (56, 64] bucket replaced, as JSON, or None."""
    # A base-only (rank 0) fold of a layer the adapter skips is the folded shape minus its
    # LoRA-A rows (128 per block); the tiles of the folded shape divide it as well.
    cfg = None
    for extra_rows in (0, 128, 256):
        cfg = _HUMMING_TUNED.get((n + extra_rows, k))
        if cfg is not None:
            break
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if cfg is None or sms != _HUMMING_TUNED_SMS:
        return None
    import json

    from humming.tune import get_heuristics_config

    buckets = [list(entry) for entry in get_heuristics_config(layer.humming_config)]
    hits = [b for b in buckets if b[0] < _HUMMING_TUNED_ROWS <= b[1]]
    if len(hits) != 1:
        return None
    hits[0][2] = dict(cfg)
    return json.dumps(buckets)




def _pad_rows(weight: torch.Tensor, multiple: int) -> torch.Tensor:
    pad = -weight.size(0) % multiple
    if pad == 0:
        return weight
    return torch.cat([weight, weight.new_zeros(pad, weight.size(1))], dim=0)


def _pack_int4_rows(q: torch.Tensor) -> torch.Tensor:
    """[K, N] values in [0, 16) -> GPTQ int32 [K / 8, N]; row 8r + i sits at bits 4i of row r."""
    k, n = q.shape
    q = q.to(torch.int64).view(k // 8, 8, n)
    packed = torch.zeros(k // 8, n, dtype=torch.int64, device=q.device)
    for i in range(8):
        packed |= q[:, i, :] << (4 * i)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed)
    return packed.to(torch.int32).contiguous()


class UnoHessianCollector:
    """Draft-GEMM stand-in that also accumulates X^T X (fp32) of its inputs and saves
    the mean once UNO_DRAFT_HESSIAN_ROWS rows were seen (eager forwards only)."""

    max_rows = 1 << 30

    def __init__(self, weight: torch.Tensor, key: str, out_dir: str) -> None:
        self.weight, self.key, self.out_dir = weight, key, out_dir
        k = weight.size(1)
        limit = int(os.environ.get("UNO_DRAFT_HESSIAN_MAX_K", "8192"))
        self.hessian = (
            torch.zeros(k, k, dtype=torch.float32, device=weight.device) if k <= limit else None
        )
        self.rows = 0
        self.target = int(os.environ.get("UNO_DRAFT_HESSIAN_ROWS", "50000"))
        self.saved = False

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.saved:
            xf = x.float()
            self.hessian.addmm_(xf.t(), xf)
            self.rows += x.size(0)
            if self.rows >= self.target:
                os.makedirs(self.out_dir, exist_ok=True)
                torch.save((self.hessian / self.rows).cpu(), os.path.join(self.out_dir, f"{self.key}.pt"))
                self.saved = True
                self.hessian = None
        return torch.mm(x, self.weight.t())


def _gptq_int4(weight: torch.Tensor, hessian: torch.Tensor, group: int, dtype, block: int = 128):
    """GPTQ (Frantar et al.) for symmetric INT4, group-wise scales chosen from the
    error-compensated weights at each group start. weight [N, K]; returns
    (q codes [K, N] in [0, 16), scales [K / group, N] rounded to ``dtype``)."""
    w = weight.float().clone()
    n, k = w.shape
    h = hessian.float().clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    w[:, dead] = 0
    h.diagonal().add_(0.01 * torch.diag(h).mean())
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    q_all = torch.empty(n, k, dtype=torch.int32, device=w.device)
    scales = torch.empty(k // group, n, dtype=torch.float32, device=w.device)
    assert block % group == 0 or group % block == 0
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        h1 = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                g_end = col + group
                seg = torch.cat([w1[:, i:], w[:, i2:g_end]], dim=1) if g_end > i2 else w1[:, i : i + group]
                sc = (seg.abs().amax(dim=1).clamp_min(1e-12) / 7.0).to(dtype).float()
                scales[col // group] = sc
            sc = scales[col // group]
            wc = w1[:, i]
            qc = (wc / sc).round().clamp(-8, 7)
            q_all[:, col] = (qc + 8).to(torch.int32)
            e = (wc - qc * sc) / h1[i, i]
            w1[:, i:] -= e[:, None] * h1[i, i:][None, :]
            err1[:, i] = e
        w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    return q_all.t().contiguous(), scales


class UnoInt4DraftWeight:
    """A weight-only INT4 copy of a ``[N, K]`` bf16 weight; ``__call__(x) == x @ W.T``."""

    # INT4 scale group along K. Fixed since 2026-11-18, when
    # UNO_DRAFT_INT4_GROUP and the per-channel (group = 0) path went away with W4A8:
    # per-channel scales only ever won there, because the int8 kernel could then accumulate
    # int32 over all of K and rescale once instead of once per group (one forward 6.31 vs
    # 6.72 ms). On the W4A16 path they just lose accuracy and have no tuned table.
    group = 128

    def __init__(
        self,
        weight: torch.Tensor,
        kind: str,
        hessian: torch.Tensor = None,
        cache_path: str = None,
    ) -> None:
        if kind != "int4":
            raise ValueError(f"No quantized UNO draft weight for {kind!r}")
        self.max_rows = int(os.environ.get("UNO_DRAFT_QUANT_MAX_ROWS", DRAFT_QUANT_MAX_ROWS))
        self.humming_tuning = None
        self.out_features = weight.size(0)
        # Pad N to 64 so self.n keeps the value it had while Marlin set the padding, which is
        # what _HUMMING_TUNED is keyed on. Every folded shape that table lists is already a
        # multiple of 64, so this is a no-op in production; Humming pads N to its own tile
        # multiple on top of it either way.
        weight = _pad_rows(weight.detach(), 64)
        self.n, self.k = weight.shape
        self.group = type(self).group
        if self.k % self.group:
            raise ValueError(f"INT4 draft weights need K % {self.group} == 0, got K={self.k}")
        cached = (
            torch.load(cache_path, map_location=weight.device)
            if cache_path is not None and os.path.exists(cache_path)
            else None
        )
        if cached is not None:
            # GPTQ codes and group scales saved by an earlier run of this weight. Before
            # 2026-11-26 the cache held Marlin-layout tensors under "qweight"/"scales" and
            # Humming was built by reading the codes back out of Marlin; those files cannot
            # be read without Marlin, so they are rejected rather than silently mis-read.
            if "codes_packed" not in cached:
                raise ValueError(
                    f"{cache_path} is a pre-2026-11-26 Marlin-layout GPTQ cache. The INT4 "
                    "draft now caches raw GPTQ codes; re-run the GPTQ pass (the Hessians "
                    "next to it are unchanged) or convert the file."
                )
            packed, scale = cached["codes_packed"], cached["scales"]
        else:
            if hessian is not None:
                # weight was padded to N; the Hessian is over K and unaffected.
                codes, scale = _gptq_int4(weight, hessian, self.group, weight.dtype)
            else:
                w = weight.t().float().contiguous()  # [K, N]
                groups = w.view(self.k // self.group, self.group, self.n)
                scale = groups.abs().amax(dim=1).clamp_min(1e-12) / 7.0  # [K / group, N]
                codes = (groups / scale[:, None, :]).round().clamp(-8, 7) + 8
                codes = codes.view(self.k, self.n).to(torch.int32)
            packed = _pack_int4_rows(codes)
            del codes
            if hessian is not None and cache_path is not None:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                torch.save({"codes_packed": packed, "scales": scale}, cache_path)
        self.humming = self._build_humming(packed, scale, weight.dtype)

    def _build_humming(self, codes_packed, scales, dtype) -> torch.nn.Module:
        from humming.layer import HummingLayer

        layer = HummingLayer(
            shape_n=self.n,
            shape_k=self.k,
            weight_config={"quant_method": "gptq", "bits": 4, "group_size": self.group, "sym": True},
            input_config=None,  # weight-only: bf16 activations (W4A16)
            torch_dtype=dtype,
            pad_n_to_multiple=256,  # Humming's N tiles must divide N
        ).to(scales.device)
        layer.load_from_tensors({"qweight": codes_packed, "scales": scales.to(dtype)})
        layer.transform()
        self.humming_tuning = _humming_tuning(layer, self.n, self.k)
        return layer

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.humming_tuning is not None:
            y = self.humming(x, tuning_config=self.humming_tuning)
        else:
            y = self.humming(x)
        # Consumers read rows through stride(0), so the padded columns stay a view.
        return y if y.size(1) == self.out_features else y[:, : self.out_features]

    def nbytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.humming.parameters())
