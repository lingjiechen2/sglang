"""Loading for UNO's draft LoRA."""

from __future__ import annotations

import logging
import os

from typing import TYPE_CHECKING, Optional

from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.runtime_context import get_spec

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


logger = logging.getLogger(__name__)

# This name is internal to the model-execution process. It is never exposed as
# a request-selectable serving adapter.
_UNO_INTERNAL_LORA_NAME = "__uno_draft__"

# LoRA pool capacity includes the base-model slot.
_UNO_LORA_POOL_CAPACITY = 2


def init_uno_lora_manager(
    model_runner: ModelRunner,
) -> tuple[LoRAManager, str]:
    """Load and pin the single UNO draft adapter."""

    lora_path = get_spec().uno_lora_path

    uno_ref = LoRARef(
        lora_id=LoRARef.deterministic_id(
            _UNO_INTERNAL_LORA_NAME,
            lora_path,
        ),
        lora_name=_UNO_INTERNAL_LORA_NAME,
        lora_path=lora_path,
        pinned=True,
    )

    manager = LoRAManager(
        base_model=model_runner.model,
        base_hf_config=model_runner.model_config.hf_config,
        max_loras_per_batch=_UNO_LORA_POOL_CAPACITY,
        load_config=model_runner.load_config,
        dtype=model_runner.dtype,
        server_args=model_runner.server_args,
        lora_backend="uno_cublas",  # fast path
        # Infer these from the one trained adapter.
        max_lora_rank=None,
        target_modules=None,
        lora_paths=[uno_ref],
    )

    # LoRAManager construction initially makes only the base slot resident.
    # UNO always needs both fixed choices resident:
    #
    #   None             -> base model
    #   uno_ref.lora_id  -> base model + UNO draft LoRA
    manager.fetch_new_loras({None, uno_ref.lora_id})
    # MoVA routed/value LoRA attaches its own per-layer tensors; leave that path exactly as before.
    # --uno-draft-quant-skipped {auto,on,off} (with --uno-fused-lora and a quantized draft).
    #
    # Quantization only reaches weights that went through the fold, and only layers the
    # adapter carries LoRA for are folded. On a skip adapter (skip75 leaves 48 of 64 layers
    # without LoRA) that means 'off' quantizes a quarter of the model and the draft keeps
    # reading full-size bf16 weights for the rest -- the draft is bandwidth-bound, so three
    # quarters of the bottleneck stays untouched.
    #
    # 'auto'/'on' give those layers a rank-0 fold: no LoRA rows are merged in (there are
    # none), so nothing is "folded" in the usual sense. The fold is what carries the draft/
    # verify split -- UnoFusedLoRA.forward reads the quantized copy, base_forward keeps the
    # bf16 one -- and a plain nn.Linear has a single forward that cannot tell the two apart.
    # So this is how a weight becomes draft-quantizable at all, not an optimization on top.
    #
    # Default since 2026-11-26 is 'auto'; it is a no-op for an adapter that covers every
    # layer, and the whole feature sits behind --uno-draft-weight-quant (default 'none').
    # 'auto' and 'on' behave identically and are kept distinct so the default does not read
    # as a demand.
    skipped_mode = get_spec().uno_draft_quant_skipped
    # Since 2026-11-30 this also runs under --uno-mova-lora: the layers whose q/k/v/o
    # the adapter skips are still folded base-only, so the quantized draft covers
    # every decoder layer's attention rather than only the ones the adapter touches.
    quant_skipped = (
        skipped_mode in ("auto", "on")
        and get_spec().uno_fused_lora
        and get_spec().uno_draft_weight_quant == "int4"
    )
    base_only_draft_layers = frozenset()
    if quant_skipped:
        skipped_layers = frozenset()
        base_only_draft_layers = _uno_lora_skipped_layers(manager, uno_ref.lora_id)
        logger.info(
            "UNO LoRA layer skip: %d/%d layers fold base-only for the quantized draft %s.",
            len(base_only_draft_layers), len(manager.lora_modules), sorted(base_only_draft_layers),
        )
    else:
        if (
            skipped_mode == "off"
            and get_spec().uno_fused_lora
            and get_spec().uno_draft_weight_quant == "int4"
        ):
            _unquantized = _uno_lora_skipped_layers(manager, uno_ref.lora_id)
            if _unquantized:
                logger.warning(
                    "UNO draft INT4 with --uno-draft-quant-skipped off: %d of %d decoder layers "
                    "carry no LoRA, so they are not folded, not quantized, and their draft GEMMs "
                    "keep reading full-size bf16 weights. The 'N of M GEMMs quantized' line below "
                    "counts folded GEMMs only, so it will read 100%% while the draft actually "
                    "covers %d of %d layers. Pass 'auto' (the default) to quantize every layer.",
                    len(_unquantized), len(manager.lora_modules),
                    len(manager.lora_modules) - len(_unquantized), len(manager.lora_modules),
                )
        skipped_layers = (
            frozenset()
            if get_spec().uno_mova_lora
            else _bypass_uno_lora_skipped_layers(manager, uno_ref.lora_id)
        )
    if get_spec().uno_fused_lora:
        _fold_uno_lora(manager, uno_ref.lora_id, skipped_layers, base_only_draft_layers)
        hessian_out = os.environ.get("UNO_DRAFT_HESSIAN_OUT")
        if get_spec().uno_draft_weight_quant == "int4":
            _quantize_uno_fused(manager, get_spec().uno_draft_weight_quant, lora_path)
        elif hessian_out:
            # A calibration run is bf16 + UNO_DRAFT_HESSIAN_OUT, and now that the flag
            # exists it may well also pass --uno-draft-gptq-dir (the directory it writes
            # into). Collection has to win over the warning below: behind it the collectors
            # were never attached and the run finished having written no Hessian at all.
            _attach_hessian_collectors(manager, hessian_out, lora_path)
        elif get_spec().uno_draft_gptq_dir:
            logger.warning(
                "--uno-draft-gptq-dir is set but --uno-draft-weight-quant is %r, so no GPTQ "
                "artefacts are read. Pass 'int4' to use them.",
                get_spec().uno_draft_weight_quant,
            )
    if get_spec().uno_mova_lora:
        from sglang.srt.speculative.uno_mova_lora import attach_uno_mova_lora

        attach_uno_mova_lora(manager, model_runner.model, lora_path)

    return manager, uno_ref.lora_id


def _uno_lora_skipped_layers(manager: LoRAManager, lora_id: str) -> frozenset[int]:
    """Decoder layers the UNO adapter carries no weights for (LoRA layer skip).

    Empty for an adapter trained on every layer. A layer counts as skipped only when the
    adapter has no tensor at all for it; such a layer's LoRA buffers are all zero.
    """
    adapter = manager.loras[lora_id]
    return frozenset(
        layer_id
        for layer_id, layer in enumerate(adapter.layers)
        if layer_id < len(manager.lora_modules) and not layer.weights
    )


def _bypass_uno_lora_skipped_layers(manager: LoRAManager, lora_id: str) -> frozenset[int]:
    """Send skipped layers down the plain base path for draft rows too.

    Their LoRA delta is exactly zero, so this only removes the zero LoRA GEMMs; layers the
    adapter covers (every layer, for a full adapter) are left untouched.
    """
    skipped = _uno_lora_skipped_layers(manager, lora_id)
    if not skipped:
        return skipped
    for layer_id in skipped:
        for module in manager.lora_modules[layer_id].values():
            module.set_lora = False
    logger.info(
        "UNO LoRA layer skip: adapter has no weights for %d/%d layers %s; they run the base path.",
        len(skipped),
        len(manager.lora_modules),
        sorted(skipped),
    )
    return skipped


def _fold_uno_lora(
    manager: LoRAManager,
    lora_id: str,
    skipped_layers: frozenset[int] = frozenset(),
    base_only_draft_layers: frozenset[int] = frozenset(),
) -> None:
    """Fold the resident UNO adapter's LoRA-A rows into each base GEMM.

    Layers in ``skipped_layers`` (no adapter weights) are not folded and keep the base GEMM.
    Layers in ``base_only_draft_layers`` are folded with rank 0: the base weight only, no LoRA expand.
    """
    from sglang.srt.lora.backend.uno_fused_lora import (
        fold_uno_lora_group,
        fold_uno_lora_layer,
    )
    from sglang.srt.lora.layers import BaseLayerWithLoRA
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    adapter = manager.loras[lora_id]
    fold_kwargs = dict(
        weight_index=manager.memory_pool.uid_to_buffer_id[lora_id],
        rank=adapter.config.r,
        scaling=adapter.scaling,
    )
    base_only_kwargs = dict(fold_kwargs, rank=0)

    def kwargs_for(layer_id):
        return base_only_kwargs if layer_id in base_only_draft_layers else fold_kwargs

    grouped: set[int] = set()
    num_groups = 0
    # GDN input projections share one input; fold qkvz|ba like the base fused GEMM.
    for module in manager.base_model.modules():
        if not isinstance(module, Qwen3_5GatedDeltaNet):
            continue
        if getattr(module, "layer_id", None) in skipped_layers:
            continue
        members = [module.in_proj_qkvz, module.in_proj_ba]
        fused = fold_uno_lora_group(members, **kwargs_for(getattr(module, "layer_id", None)))
        if fused is None:
            continue
        module.uno_fused_in_proj = fused
        grouped.update(id(member) for member in members)
        num_groups += 1

    num_folded = num_kept = 0
    for layer_id, layer_modules in enumerate(manager.lora_modules):
        if layer_id in skipped_layers:
            continue
        for module in layer_modules.values():
            if id(module) in grouped:
                continue
            fused = fold_uno_lora_layer(module, **kwargs_for(layer_id))
            if fused is None:
                num_kept += 1
                continue
            module.uno_fused = fused
            num_folded += 1
    # Dense MLPs fuse the folded gate_up expand with SiLU*mul on draft rows.
    num_mlps = 0
    for module in manager.base_model.modules():
        if not isinstance(module, Qwen2MoeMLP) or not isinstance(
            module.gate_up_proj, BaseLayerWithLoRA
        ):
            continue
        fused = module.gate_up_proj.uno_fused
        if fused is None or len(fused.gate_up_blocks) != 2 or fused.out_features % 2:
            continue
        module.uno_fused_gate_up = fused
        num_mlps += 1
    logger.info(
        "UNO fused LoRA: %d GDN input groups, %d single layers folded, "
        "%d keep the unfused path, %d MLPs fuse SiLU*mul.",
        num_groups,
        num_folded,
        num_kept,
        num_mlps,
    )


def _uno_fused_slots(manager: LoRAManager):
    """(key, fused, setter) for every folded draft GEMM, in a fixed order; keys are
    stable across runs (module names), e.g. for saved calibration statistics."""
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    grouped: set[int] = set()
    slots = []
    for name, module in manager.base_model.named_modules():
        if isinstance(module, Qwen3_5GatedDeltaNet) and module.uno_fused_in_proj is not None:
            grouped.update((id(module.in_proj_qkvz), id(module.in_proj_ba)))
            slots.append((f"{name}.uno_fused_in_proj", module.uno_fused_in_proj,
                          lambda f, m=module: setattr(m, "uno_fused_in_proj", f)))
    num_unfolded = 0
    for layer_id, layer_modules in enumerate(manager.lora_modules):
        for name, module in layer_modules.items():
            if id(module) in grouped:
                continue
            fused = getattr(module, "uno_fused", None)
            if fused is None:
                num_unfolded += 1
                continue
            slots.append((f"layers.{layer_id}.{name}.uno_fused", fused,
                          lambda f, m=module: setattr(m, "uno_fused", f)))
    return slots, num_unfolded


def _refresh_fused_gate_up(manager: LoRAManager) -> None:
    """The MLP holds the same folded gate_up object; point it at the replaced one."""
    from sglang.srt.lora.layers import BaseLayerWithLoRA
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

    for module in manager.base_model.modules():
        if isinstance(module, Qwen2MoeMLP) and module.uno_fused_gate_up is not None:
            if isinstance(module.gate_up_proj, BaseLayerWithLoRA):
                module.uno_fused_gate_up = module.gate_up_proj.uno_fused


def _tp_artefact_suffix() -> str:
    """Per-rank suffix for the GPTQ artefacts of a folded GEMM at TP>1.

    Every rank folds a different shard of the same module under one module key, and
    the shards all have the same [N, K], so a rank-blind file name would have rank 0's
    Hessian and INT4 codes read back on every rank -- silently drafting on another
    rank's weights -- with all ranks writing that one file at once. TP=1 keeps the
    historical names, so caches collected before 2026-11-30 stay readable.
    """
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    return "" if tp.world_size == 1 else f".tp{tp.rank_in_group}of{tp.world_size}"


def _tp_rank() -> int:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_group.rank_in_group


def _attach_hessian_collectors(
    manager: LoRAManager, out_dir: str, lora_path: Optional[str] = None
) -> None:
    """Calibration for --uno-draft-weight-quant int4 + UNO_DRAFT_GPTQ_DIR: with the
    bf16 seed layout (quant 'bf16') and no CUDA graph, accumulate X^T X of every
    folded draft GEMM input and save it once UNO_DRAFT_HESSIAN_ROWS rows were seen."""
    import msgspec

    from sglang.srt.speculative.uno_draft_quant import UnoHessianCollector

    import re

    pattern = re.compile(os.environ.get("UNO_DRAFT_HESSIAN_FILTER", ".*"))
    # Record which adapter these Hessians (and the INT4 codes later built from them) belong
    # to, so a server pointed at the wrong directory fails instead of drafting on another
    # adapter's weights. Written on every calibration run, including a partial one that only
    # fills in some modules, since every run targets the same adapter.
    suffix = _tp_artefact_suffix()
    # One rank writes the stamp: it names the adapter, which every rank shares.
    if lora_path and _tp_rank() == 0:
        import json

        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "adapter.json"), "w") as f:
            json.dump({"adapter_path": os.path.abspath(lora_path)}, f, indent=2)
    slots, _ = _uno_fused_slots(manager)
    num = 0
    oversized: dict[int, int] = {}
    for key, fused, setter in slots:
        if not pattern.search(key):
            continue
        # The file name carries the rank: each rank calibrates its own shard.
        collector = UnoHessianCollector(fused.weight_cat, key + suffix, out_dir)
        if collector.hessian is None:
            # K > UNO_DRAFT_HESSIAN_MAX_K: a [K, K] fp32 accumulator would not fit next to
            # the others. Counted and reported below, because a module skipped here has no
            # Hessian to quantize with later and falls back to plain round-to-nearest
            # without saying so.
            oversized[fused.weight_cat.size(1)] = oversized.get(fused.weight_cat.size(1), 0) + 1
            continue
        setter(msgspec.structs.replace(fused, draft_weight=collector))
        num += 1
    _refresh_fused_gate_up(manager)
    matched = num + sum(oversized.values())
    logger.info(
        "UNO draft Hessian collection: %d of %d GEMMs (%d matched the filter) -> %s",
        num, len(slots), matched, out_dir,
    )
    if oversized:
        limit = os.environ.get("UNO_DRAFT_HESSIAN_MAX_K", "8192")
        logger.warning(
            "UNO draft Hessian collection skips %d GEMM(s) whose K exceeds "
            "UNO_DRAFT_HESSIAN_MAX_K=%s (%s). They get no Hessian, so --uno-draft-weight-quant "
            "int4 will quantize them by plain round-to-nearest. Raise the limit and collect "
            "them in batches with UNO_DRAFT_HESSIAN_FILTER: one [K, K] fp32 accumulator is "
            "%.2f GB at K=%d.",
            sum(oversized.values()), limit,
            ", ".join(f"{c} with K={k}" for k, c in sorted(oversized.items())),
            max(oversized) ** 2 * 4 / 1e9, max(oversized),
        )


def _resolve_gptq_dir(lora_path: Optional[str]) -> Optional[str]:
    """--uno-draft-gptq-dir, else the superseded UNO_DRAFT_GPTQ_DIR, checked against the
    adapter it was built for. Nothing in an int4_cache file name records the adapter, and
    two adapters of the same rank fold to the same shapes, so a directory built for another
    adapter would be loaded silently and the draft would run on its weights."""
    import json

    gptq_dir = get_spec().uno_draft_gptq_dir
    if not gptq_dir:
        gptq_dir = os.environ.get("UNO_DRAFT_GPTQ_DIR")
        if gptq_dir:
            logger.warning(
                "UNO_DRAFT_GPTQ_DIR is superseded by --uno-draft-gptq-dir and will go away; "
                "the flag is checked against --uno-lora-path, the env var is not."
            )
    if not gptq_dir:
        return None
    if not os.path.isdir(gptq_dir):
        # Only the top directory: int4_cache/ is created on the first start that builds a
        # codebook, so requiring it would break building one from the Hessians.
        raise ValueError(
            f"--uno-draft-gptq-dir {gptq_dir} is not a directory. Every int4_cache and "
            f"Hessian lookup under it would miss and the folded GEMMs would quantize by "
            f"plain round-to-nearest, which shows up only as '0 of N GEMMs quantized "
            f"with GPTQ' in the log."
        )
    stamp = os.path.join(gptq_dir, "adapter.json")
    if not os.path.exists(stamp):
        logger.warning(
            "%s has no adapter.json, so it cannot be checked against --uno-lora-path (%s). "
            "A GPTQ directory built for a different adapter of the same LoRA rank folds to "
            "the same shapes and would be loaded without complaint.",
            gptq_dir, lora_path,
        )
        return gptq_dir
    with open(stamp) as f:
        built_for = json.load(f).get("adapter_path")
    if built_for and lora_path and not _same_adapter(built_for, lora_path):
        raise ValueError(
            f"--uno-draft-gptq-dir {gptq_dir} was built for adapter {built_for}, but "
            f"--uno-lora-path is {lora_path}. Its INT4 codes carry that adapter's folded "
            f"LoRA-A rows, so the draft would run on the wrong weights. Point at the "
            f"directory built for this adapter, or rebuild it."
        )
    return gptq_dir


def _same_adapter(a: str, b: str) -> bool:
    """True when two adapter paths name the same checkpoint, allowing for a moved tree."""
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    return os.path.basename(a.rstrip("/")) == os.path.basename(b.rstrip("/"))


def _quantize_uno_fused(
    manager: LoRAManager, kind: str, lora_path: Optional[str] = None
) -> None:
    """Give every folded draft GEMM a quantized copy of its ``[W; A]`` weight.

    Only draft forwards read it (UnoFusedLoRA.forward / forward_silu_mul); verify
    forwards keep the bf16 rows W. Modules left unfolded keep bf16 drafts.
    """
    import msgspec
    import torch

    from sglang.srt.speculative.uno_draft_quant import UnoInt4DraftWeight

    gptq_dir = _resolve_gptq_dir(lora_path) if kind == "int4" else None
    tp_suffix = _tp_artefact_suffix()
    num_gemms = num_bytes = num_gptq = 0
    slots, num_unfolded = _uno_fused_slots(manager)
    for key, fused, setter in slots:
        hessian = cache = None
        if gptq_dir:
            # GPTQ codes and scales are cached next to the Hessians; a cached weight needs
            # no Hessian (and no GPTQ pass) on later starts. The directory is "int4_cache"
            # and not the old "marlin_cache": until 2026-11-26 the cache held Marlin-layout
            # tensors, which cannot be read now that Marlin is gone, so the two formats are
            # kept apart by name instead of being told apart by a reader.
            # The file name carries the folded shape: the same module key maps to
            # different [N, K] under different folds (rank-128 vs the rank-0 fold of
            # UNO_DRAFT_QUANT_SKIPPED), and the cached codes/scales are shape-specific.
            # Without N in the name those configs collided on one file and the reader
            # crashed ("shape '[-1, 16512]' is invalid for input of size 665600", a file
            # written when that weight was N=16640). The Hessian below is a [K, K] input
            # covariance, so it is N-independent and stays keyed on `key`.
            # At TP>1 every rank folds a different shard of this module under the same
            # key and the same [N, K], so the rank goes in the name as well (see
            # _tp_artefact_suffix); TP=1 names are unchanged.
            n_cat, k_cat = fused.weight_cat.shape
            cache = os.path.join(
                gptq_dir,
                "int4_cache",
                f"{key}{tp_suffix}.n{n_cat}k{k_cat}.int4g{UnoInt4DraftWeight.group}.pt",
            )
            path = os.path.join(gptq_dir, f"{key}{tp_suffix}.pt")
            if os.path.exists(cache):
                num_gptq += 1
            elif os.path.exists(path):
                hessian = torch.load(path, map_location=fused.weight_cat.device)
                num_gptq += 1
            else:
                cache = None
        weight = UnoInt4DraftWeight(fused.weight_cat, kind, hessian=hessian, cache_path=cache)
        del hessian
        setter(msgspec.structs.replace(fused, draft_weight=weight))
        num_gemms += 1
        num_bytes += weight.nbytes()
    _refresh_fused_gate_up(manager)
    if gptq_dir:
        logger.info(
            "UNO draft INT4: %d of %d GEMMs quantized with GPTQ (%s).",
            num_gptq, num_gemms, gptq_dir,
        )
    # The draft's lm_head (no LoRA) gets a quantized copy too; LogitsProcessor
    # reads it only for UNO draft forwards; verify forwards keep the bf16 lm_head.
    lm_head = getattr(manager.base_model, "lm_head", None)
    lm_head_bytes = 0
    if (
        lm_head is not None
        and isinstance(getattr(lm_head, "weight", None), torch.Tensor)
        and lm_head.weight.dtype in (torch.bfloat16, torch.float16)
    ):
        # Unconditional since 2026-11-26, and it keeps the folded GEMMs' row limit.
        # Measured both ways (skip75 B8 int4, H200, 5 datasets, 1 seed, the two arms paired
        # back to back on one GPU): leaving lm_head in bf16 costs 1.4% throughput at c=1
        # (5/5 datasets) and gains 0.9% at c=8 (4/5, from +1.3% acceptance). Both sit inside
        # the single-seed spread, so the switch decided nothing and went away, together with
        # the separate row limit it carried. That limit was 32 while the draft ran on Marlin,
        # which lost at 36 rows (32.6 vs 31.7 ms); Humming wins out to 256, which is what
        # UnoInt4DraftWeight already sets, so the min() against it had become a no-op.
        lm_head.uno_draft_weight = UnoInt4DraftWeight(lm_head.weight, kind)
        lm_head_bytes = lm_head.uno_draft_weight.nbytes()
    torch.cuda.empty_cache()
    logger.info(
        "UNO draft weights (%s): %d folded GEMMs quantized, %.2f GB; "
        "%d LoRA modules outside the folded groups keep bf16 drafts; lm_head %s (%.2f GB).",
        kind,
        num_gemms,
        num_bytes / 1e9,
        num_unfolded,
        "quantized" if lm_head_bytes else "bf16",
        lm_head_bytes / 1e9,
    )


class UnoCudaGraphLoRAState:
    """Retained token-row LoRA routing for UNO draft graph buckets."""

    def __init__(
        self,
        manager: LoRAManager,
        uno_lora_id: str,
        forward_width: int,
    ):
        self.manager = manager
        self.uno_lora_id = uno_lora_id
        self.forward_width = forward_width
        self._draft_batch_infos = {}
        from sglang.srt.speculative.uno_draft_window import draft_window

        # --uno-draft-kv-window: the windowed seed row carries the adapter too.
        self._seed_lora_id = uno_lora_id if draft_window()[0] > 0 else None

    def capture_draft(self, batch_size: int) -> None:
        if batch_size not in self._draft_batch_infos:
            self.manager.prepare_lora_token_segments(
                lora_ids=[self._seed_lora_id, self.uno_lora_id] * batch_size,
                segment_lens=[1, self.forward_width - 1] * batch_size,
            )
            batch_info = self.manager.lora_backend.batch_info
            batch_info.use_cuda_graph = True
            self._draft_batch_infos[batch_size] = batch_info

        self.activate_draft(batch_size)

    def activate_draft(self, batch_size: int) -> None:
        self.manager.reset_lora_batch()
        self.manager.lora_backend.batch_info = self._draft_batch_infos[batch_size]

    def reset(self) -> None:
        self.manager.reset_lora_batch()
