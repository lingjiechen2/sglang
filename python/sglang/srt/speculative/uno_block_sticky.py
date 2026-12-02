"""Block-sticky routing (L2) for the UNO draft forward of a Qwen3-MoE target.

The L2 training recipe (``trainers/qwen3moe``, ``Q3M_BLOCK_M``) lets every draft row of a
block choose only among the ``block_m`` experts that the block's HEAD ranked highest, so the
rows of one block read far fewer distinct expert weights than free routing would. In training
the head is the clean copy of the last committed position before the block; at inference that
position is exactly UNO's seed token, and the draft forward already carries it as row 0 of
each block -- ``uno_single_adapter_route`` describes the forward as ``batch_size`` blocks of
``[seed, F - 1 draft rows]``, with the seed row routed around the adapter. So the constraint
needs nothing cached across steps: the ranking it reads is produced in the same forward, one
row above the rows it constrains.

Mirror of ``xllm/modules/moe/block_locality.py:apply_block_sticky_mask``, with two
simplifications that the inference layout allows:

  * the mask is applied to the ROUTER LOGITS, not to the post-softmax scores. Because
    Qwen3-MoE sets ``norm_topk_prob`` (the selected experts' gates are renormalised to sum to
    one), the full softmax denominator cancels and the resulting gates are identical to
    training's "mask the scores, gather from the unmasked ones, renormalise". Masking the
    input also means every TopK route -- fused_topk, the JIT topk_softmax kernel, the torch
    native fallback -- is constrained, without touching a kernel.
  * ``torch.topk`` runs on the head rows only (one per block) instead of on all rows, since
    every row of a block is constrained by the same set.

The seed row itself is left unconstrained, as in training (there ``head_index == column``
marks a row no predecessor constrains).

OFF unless the adapter's ``adapter_config.json`` carries a positive ``block_m``; an adapter
trained without L2 has no such key and this module then costs one ``is None`` test per MoE
forward. ``SGLANG_UNO_BLOCK_STICKY`` overrides the adapter (``0`` disables, ``N`` forces N),
for A/B runs on one adapter.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_NEG_INF = float("-inf")


class _State:
    __slots__ = ("backend", "block_m", "checked", "warned")

    def __init__(self, backend, block_m: int):
        self.backend = backend
        self.block_m = block_m
        self.checked = False
        self.warned = False


_STATE: Optional[_State] = None


def _env_override() -> Optional[int]:
    raw = os.environ.get("SGLANG_UNO_BLOCK_STICKY", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"SGLANG_UNO_BLOCK_STICKY must be an integer, got {raw!r}.")
    if value < 0:
        raise ValueError("SGLANG_UNO_BLOCK_STICKY must be >= 0 (0 disables).")
    return value


def configure(lora_backend, block_m) -> None:
    """Arm block-sticky routing for this server, or leave it off.

    Called once from ``attach_uno_mova_lora`` with the adapter's ``block_m`` (None when the
    adapter was not trained with L2).
    """
    global _STATE
    _STATE = None
    override = _env_override()
    value = override if override is not None else block_m
    source = "SGLANG_UNO_BLOCK_STICKY" if override is not None else "adapter_config.json"
    if value is None:
        logger.info("UNO block-sticky routing off (no block_m in adapter_config.json).")
        return
    value = int(value)
    if value <= 0:
        logger.info("UNO block-sticky routing off (block_m=%d from %s).", value, source)
        return

    # The routes this mask has no definition for must fail loudly rather than run unconstrained.
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.layers.moe.utils import is_deepep_class_backend

    if is_deepep_class_backend() or get_moe_a2a_backend().is_megamoe():
        raise ValueError(
            "UNO block-sticky routing (block_m) is implemented for the plain fused-MoE "
            "forward only; deepep / megamoe MoE backends are not supported."
        )
    _STATE = _State(lora_backend, value)
    logger.info("UNO block-sticky routing ON: block_m=%d (from %s).", value, source)


try:  # triton ships with sglang's CUDA wheels; the ref/lean paths do not need it
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None


_IMPL: Optional[str] = None


def _impl() -> str:
    """Which mask implementation to use. ``ref`` (default) keeps the original behaviour.

    All three produce the SAME expert selection and the same gates; they differ only in how many
    kernels they launch, which is what the c=1 profile says the mask actually costs: job 4517396
    measured the draft forward's MoE time fall 3.87 -> 2.68 ms while its kernel count rose
    1391 -> 1775, i.e. 8 extra launches per MoE layer, and only 0.34 ms of the 1.19 ms saving
    reached the wall clock.
    """
    global _IMPL
    if _IMPL is None:
        raw = (os.environ.get("SGLANG_UNO_BLOCK_STICKY_IMPL", "") or "ref").strip().lower()
        if raw not in ("ref", "lean", "triton"):
            raise ValueError(
                f"SGLANG_UNO_BLOCK_STICKY_IMPL must be ref|lean|triton, got {raw!r}."
            )
        if raw == "triton" and triton is None:
            raise RuntimeError("SGLANG_UNO_BLOCK_STICKY_IMPL=triton but triton is not importable.")
        _IMPL = raw
        logger.info("UNO block-sticky mask implementation: %s.", _IMPL)
    return _IMPL


if triton is not None:

    @triton.jit
    def _sticky_mask_kernel(
        logits_ptr,
        out_ptr,
        allowed_ptr,
        width,
        n_experts,
        block_m,
        BLOCK_E: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """One row per program: copy the allowed logits, write -inf everywhere else."""
        row = tl.program_id(0)
        blk = row // width
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < n_experts
        x = tl.load(logits_ptr + row * n_experts + offs_e, mask=mask_e, other=0.0)
        offs_m = tl.arange(0, BLOCK_M)
        a = tl.load(allowed_ptr + blk * block_m + offs_m, mask=offs_m < block_m, other=-1).to(tl.int32)
        keep = tl.sum((offs_e[:, None] == a[None, :]).to(tl.int32), axis=1) > 0
        tl.store(out_ptr + row * n_experts + offs_e, tl.where(keep, x, float("-inf")), mask=mask_e)


def _triton_mask(view, allowed, rows, width, n_experts, block_m):
    flat = view.reshape(rows, n_experts)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    out = torch.empty_like(flat)
    _sticky_mask_kernel[(rows,)](
        flat,
        out,
        allowed.contiguous(),
        width,
        n_experts,
        block_m,
        BLOCK_E=triton.next_power_of_2(n_experts),
        BLOCK_M=triton.next_power_of_2(block_m),
        num_warps=4,
    )
    return out


def active() -> bool:
    return _STATE is not None


def apply(router_logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Constrain each block's draft rows to its head row's top-``block_m`` experts.

    Returns ``router_logits`` untouched outside a UNO draft forward, which covers prefill,
    the verify forward, and every forward of a server that did not arm this module.
    """
    state = _STATE
    if state is None:
        return router_logits
    route = getattr(state.backend.batch_info, "uno_single_adapter_route", None)
    if route is None:
        return router_logits  # prefill / verify / base-only forward

    rows, num_experts = router_logits.shape
    width, blocks = route.forward_width, route.batch_size
    if rows != blocks * width or rows != route.total_rows or width < 2:
        # Not the flat [seed, F-1] block layout this constraint is defined on (a tree draft,
        # for one). Stay out of the way, but say so -- a silent pass would look like a result.
        if not state.warned:
            state.warned = True
            logger.warning(
                "UNO block-sticky routing skipped: %d router rows do not form %d blocks of "
                "%d. Block-sticky is defined for linear UNO drafts only.",
                rows, blocks, width,
            )
        return router_logits

    block_m = state.block_m
    if not state.checked:
        state.checked = True
        if block_m < top_k:
            raise ValueError(
                f"block_m={block_m} is smaller than the router's top_k={top_k}: the draft "
                "rows could not fill their top-k from the allowed set."
            )
        logger.info(
            "UNO block-sticky routing active: %d blocks x %d rows, block_m=%d of %d experts.",
            blocks, width, block_m, num_experts,
        )
    if block_m >= num_experts:
        return router_logits  # every expert allowed; the mask would be a no-op

    # top_k of softmax(logits) == top_k of logits (softmax is monotone and this router has no
    # correction bias), so the allowed set matches training's top-m over the scores exactly.
    view = router_logits.reshape(blocks, width, num_experts)
    allowed = view[:, 0].topk(block_m, dim=-1).indices              # [blocks, block_m]
    impl = _impl()
    if impl == "ref":
        keep = torch.zeros(
            (blocks, 1, num_experts), dtype=torch.bool, device=router_logits.device
        ).scatter_(2, allowed.unsqueeze(1), True)
        masked = view.masked_fill(~keep, _NEG_INF)                  # broadcasts over the rows
        masked[:, 0] = view[:, 0]                                   # the seed row is unconstrained
        return masked.reshape(rows, num_experts)
    if impl == "triton":
        out = _triton_mask(view, allowed, rows, width, num_experts, block_m)
        return out.reshape(rows, num_experts)
    # "lean": one allocation and one scatter instead of zeros + scatter + invert + masked_fill.
    # The seed row is NOT restored, and does not need to be: its allowed set is its OWN top-m and
    # block_m >= top_k, so its top-k survives the mask untouched, and with norm_topk_prob the gates
    # are renormalised over just those top-k entries. Dropping the restore removes one full-tensor
    # write and the [:, 0] index, and leaves the selection and the gates bit-identical to "ref".
    idx = allowed.unsqueeze(1).expand(blocks, width, block_m)
    out = torch.full_like(view, _NEG_INF)
    out.scatter_(2, idx, view.gather(2, idx))
    return out.reshape(rows, num_experts)
