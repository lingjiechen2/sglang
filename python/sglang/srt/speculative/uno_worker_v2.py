from __future__ import annotations

import contextlib
import copy
import logging
import os
import time
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.hybrid_arch import hybrid_gdn_config, mambaish_config
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_utils import default_tree_mask_mode
from sglang.srt.speculative.eagle_worker_common import (
    build_eagle_verify_input,
    run_eagle_verify,
)
from sglang.srt.speculative.spec_info import SpecInputType, SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    commit_mamba_states_after_verify,
    get_plan_stream,
    prepare_mamba_track_for_verify,
)
from sglang.srt.speculative.uno_cuda_graph_runner import (
    UnoDecodeCudaGraphRunner,
)
from sglang.srt.speculative.uno_draft_window import (
    check_layers,
    draft_window,
    full_attention_backend,
    seed_row_carries_lora,
)
from sglang.srt.speculative.uno_info import UnoDraftInput, UnoForwardInput
from sglang.srt.speculative.uno_rectifier import UnoRectifier, load_uno_rectifier
from sglang.srt.speculative.uno_tree import build_uno_tree_proposal
from sglang.srt.speculative.uno_tree_gdn import enable_uno_tree_gdn, get_uno_tree_gdn
from sglang.srt.speculative.uno_utils import (
    build_uno_draft_input,
    extract_uno_recycle_tail,
    pack_uno_tree_result,
    rectify_uno_greedy_candidates,
    run_uno_sampling,
    sample_uno_candidates,
    sample_uno_clean_root,
    shift_uno_seed_into_verify,
    simulate_uno_acceptance,
    uno_mamba_track_steps,
)
from sglang.srt.utils.common import (
    get_available_gpu_memory,
    log_info_on_rank0,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.server_args import ServerArgs


logger = logging.getLogger(__name__)


class UnoWorkerV2(BaseSpecWorker):
    """Single-model UNO worker with linear and native-EAGLE tree decode."""

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()

        self.server_args = server_args
        self.gpu_id = gpu_id
        self.nccl_port = nccl_port

        self._target_worker = target_worker
        self._draft_worker = None

        self.model_runner = target_worker.model_runner
        self.lora_manager = self.model_runner.lora_manager
        self.uno_lora_id = self.model_runner.uno_lora_id
        self.device = target_worker.device

        self.enable_overlap = not get_schedule().disable_overlap_schedule
        configured_topk = int(get_spec().speculative_eagle_topk or 1)
        self.tree_mode = configured_topk > 1
        # Linear UNO stores F in speculative_num_draft_tokens.  Tree UNO reuses
        # EAGLE's native dimensions: F=steps+1, K=eagle_topk, Q=draft_tokens.
        default_forward_width = (
            int(get_spec().speculative_num_steps) + 1
            if self.tree_mode
            else int(get_spec().speculative_num_draft_tokens)
        )
        self.forward_width = default_forward_width
        self.verify_width = int(get_spec().speculative_num_draft_tokens)
        self.candidate_top_k = (
            int(get_spec().speculative_eagle_topk) if self.tree_mode else 1
        )
        self.tree_depth = int(get_spec().speculative_num_steps) if self.tree_mode else 1
        self.num_speculative_proposals = self.forward_width - 1
        self.tail_width = self.forward_width + 1
        # --uno-draft-weight-quant: drafts may read quantized weights, so the seed
        # row and the clean token are verified in bf16: the verify runs
        # forward_width = F + 1 rows (resolved from the F-token block),
        # [seed, clean, drafts], and the draft runs draft_width = F rows.
        self.draft_weight_quant = get_spec().uno_draft_weight_quant
        self.seed_in_verify = (not self.tree_mode) and self.draft_weight_quant != "none"
        # Draft KV window in tokens (--uno-draft-kv-window, 0 = off; see uno_draft_window.py). With a window the seed
        # row is windowed and carries the adapter too, so its KV is recomputed by the verify pass. Linear UNO runs
        # draft and verify on the same backend, so the window is switched on only around the draft pass (eager path)
        # and baked into the draft ("lora") CUDA graph only (UnoDecodeCudaGraphRunner.capture_one_shape); the verify
        # pass starts at the seed row. Tree UNO keeps the window on its private draft backend and verifies the seed
        # as the tree root.
        self._uno_draft_window, self._uno_draft_window_layers = draft_window()
        self._uno_window_seed = self._uno_draft_window > 0
        # --uno-seed-row-lora (seed-in-verify layout only): the seed row carries the adapter without a window.
        self._uno_seed_lora_id = self.uno_lora_id if seed_row_carries_lora() else None
        # --uno-loop-draft-passes: looped targets draft with fewer passes of their layer stack.
        self._uno_loop_draft_passes = int(get_spec().uno_loop_draft_passes or 0)
        if self._uno_loop_draft_passes and not getattr(
            self.model_runner.model, "supports_uno_loop_draft", False
        ):
            raise ValueError(
                "--uno-loop-draft-passes needs a looped target model that supports it (Ouro)."
            )
        # Tree mode with a quantized or windowed draft cannot take the seed's KV, GDN
        # inputs or the clean token from the draft: the seed becomes the verify tree's
        # root and the clean row the first tree level (Q >= F + 1).
        self.tree_seed_root = self.tree_mode and (
            self.draft_weight_quant != "none" or self._uno_window_seed
        )
        # Above this many draft rows every draft GEMM and lm_head run in bf16, the
        # draft is exact, and the cheaper clean-root tree applies again (chosen per
        # batch; see UnoTreeGdnState.dynamic).
        self._tree_seed_root_max_rows = 1 << 30
        # Seed-root trees: couple the first level with the root's target sample
        # through shared Gumbel noise (UNO_TREE_COUPLED_ROOT, default 2; 0 = off,
        # 1 = couple only, 2 = also give the first noisy candidate the first
        # level's mass when shaping the tree; see _forward_decode_tree).
        self.tree_coupled_root = (
            int(os.environ.get("UNO_TREE_COUPLED_ROOT", "2")) if self.tree_seed_root else 0
        )
        if self.tree_mode and self.draft_weight_quant == "int4":
            from sglang.srt.speculative.uno_draft_quant import DRAFT_QUANT_MAX_ROWS

            self._tree_seed_root_max_rows = int(
                os.environ.get("UNO_DRAFT_QUANT_MAX_ROWS", DRAFT_QUANT_MAX_ROWS)
            )
        self.block_width = (
            self.forward_width - 1 if self.seed_in_verify else self.forward_width
        )
        # Seed-in-verify drafts are [seed, noise x (F - 1)]: F rows, one fewer than
        # the verify, so they run on a private F-wide attention backend and CUDA
        # graph (as tree drafts do). Otherwise drafts share the verify width.
        self.draft_width = self.block_width if self.seed_in_verify else self.forward_width
        self._private_draft = self.tree_mode or self.seed_in_verify

        # Compatibility fields read by speculative infrastructure.
        self.speculative_num_draft_tokens = self.verify_width
        self.speculative_num_steps = self.tree_depth
        self.topk = self.candidate_top_k

        # Ordinary scheduler overlap still serializes model work on the
        # forward stream, so one persistent proposal workspace is sufficient:
        # the next reuse is ordered after this step's tree build and verify.
        self._uno_tree_workspace = {} if self.tree_mode else None
        # The scheduler constructs speculative workers before allocating the
        # target KV pools. Build the private tree-draft backend later, from
        # init_attention_backends(), after those pools exist.
        self._uno_draft_attn_backend = None
        self._uno_draft_cuda_graph_runner = None
        if SIMULATE_ACC_LEN > 0 and self.tree_mode:
            # Tree UNO hands verify and acceptance to run_eagle_verify, so the knob is
            # applied by EAGLE's own simulation (eagle_utils ->
            # generate_simulated_accept_index), which replaces accept_index; the KV
            # free, the tree-path compaction, prepare_verify_commit_outputs,
            # new_seq_lens and the GDN path commit all read that same replacement, so
            # the cache stays consistent.  EAGLE refuses "real-draft-token" unless
            # topk == 1, so on a tree this is a throughput-only knob: every committed
            # token is the placeholder id.
            # The knob counts the nodes EAGLE commits.  A clean-root tree also commits
            # the exact clean token (pack_uno_tree_result adds 1), so the reported
            # accept length is SGLANG_SIMULATE_ACC_LEN + 1; a seed-root tree reports it
            # unchanged.
            if SIMULATE_ACC_TOKEN_MODE != "fixed":
                raise NotImplementedError(
                    "SGLANG_SIMULATE_ACC_LEN on tree UNO measures speed only: set "
                    "SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed.  Real draft tokens need "
                    "linear UNO (--speculative-eagle-topk 1)."
                )
        self.plan_stream, self.plan_stream_ctx = (
            get_plan_stream(self.device)
            if self.tree_mode
            else (None, contextlib.nullcontext())
        )

        self._tail_offsets = torch.arange(
            self.tail_width,
            dtype=torch.int64,
            device=self.device,
        )
        self.rectifier = self._load_rectifier()
        # Draft recycling keeps each request's unchecked tail in a worker-side buffer
        # indexed by req_pool_idx (allocated on first use, once the pools exist),
        # so nothing is relayed through UnoDraftInput or the overlap FutureMap.
        self.recycle = bool(get_spec().uno_enable_recycle)
        if self.recycle:
            if self.tree_mode:
                raise ValueError("--uno-enable-recycle supports linear UNO only.")
            if self.forward_width < 3:
                raise ValueError(
                    "--uno-enable-recycle needs a block size (speculative_num_draft_tokens) >= 3."
                )
        self._recycle_tokens = None
        self._recycle_lens = None
        # Set once the target pools exist (init_attention_backends).
        self._commits_mamba_state = False

    def _recycle_buffers(self):
        if self._recycle_tokens is None:
            slots = int(self.model_runner.req_to_token_pool.req_to_token.shape[0])
            self._recycle_tokens = torch.zeros(
                (slots, self.forward_width - 2), dtype=torch.int64, device=self.device
            )
            self._recycle_lens = torch.zeros(slots, dtype=torch.int64, device=self.device)
        return self._recycle_tokens, self._recycle_lens

    def _load_rectifier(self) -> Optional[UnoRectifier]:
        if not get_spec().uno_enable_rectifier:
            return None
        rectifier = load_uno_rectifier(
            adapter_path=get_spec().uno_lora_path,
            vocab_size=self.model_runner.model_config.vocab_size,
            dtype=self.model_runner.dtype,
            device=self.device,
        )
        if rectifier is None:
            raise ValueError(
                "--uno-enable-rectifier found no rectifier_config.json next to "
                f"the UNO LoRA at {get_spec().uno_lora_path}."
            )
        return rectifier

    def _build_uno_draft_attn_backend(self):
        """Build only the F/1 backend absent from the native Q/K target role."""

        model_runner = self.model_runner
        original_workspace_flag = model_runner.init_new_workspace
        try:
            with get_spec().override(
                speculative_num_steps=1,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=self.draft_width,
            ):
                return model_runner._get_attention_backend(init_new_workspace=True)
        finally:
            model_runner.init_new_workspace = original_workspace_flag

    def init_attention_backends(self):
        """Initialize only UNO's private backend after target pool allocation."""

        if self._private_draft:
            self._uno_draft_attn_backend = self._build_uno_draft_attn_backend()
            if self._uno_window_seed:
                # The private draft backend (tree drafts, or the F-wide seed-in-verify drafts of
                # --uno-seed-row-lora / --uno-loop-draft-passes) never runs the verify pass, so the
                # window stays on (and is traced into the private draft CUDA graph, captured after this).
                self._draft_window_backend(self._uno_draft_attn_backend).uno_draft_window = self._uno_draft_window
                logger.info(
                    "UNO draft KV window: %d tokens (%s).",
                    self._uno_draft_window,
                    "tree draft backend, seed-root verify" if self.tree_mode
                    else "seed-in-verify draft backend, verify recomputes the seed row",
                )
        # Linear-attention layers keep a recurrent state that TARGET_VERIFY
        # never advances; UNO commits it after each of its two passes.
        self._commits_mamba_state = (
            mambaish_config(self.model_runner.model_config) is not None
        )
        if self._commits_mamba_state and self._uno_window_seed:
            # The windowed seed row would advance the recurrent state from a windowed input.
            raise NotImplementedError("--uno-draft-kv-window does not support linear-attention models yet.")
        if self._commits_mamba_state and (get_spec().uno_seed_row_lora or self._uno_loop_draft_passes):
            raise NotImplementedError(
                "--uno-seed-row-lora and --uno-loop-draft-passes do not support linear-attention models yet."
            )
        if (
            self._commits_mamba_state
            and self.tree_mode
            and get_exec().mamba.enable_linear_replayssm_spec
        ):
            # Tree verify keeps one recurrent state per node; ReplaySSM's ring
            # only represents a linear chain.
            raise NotImplementedError(
                "UNO tree mode on linear-attention models needs the recurrent "
                "verify; drop --enable-linear-replayssm-spec."
            )
        if self._commits_mamba_state and self.tree_mode:
            if hybrid_gdn_config(self.model_runner.model_config) is None:
                raise NotImplementedError(
                    "UNO tree mode supports GDN linear attention only."
                )
            # Tree verify without per-node recurrent states; see uno_tree_gdn.
            enable_uno_tree_gdn(
                self.model_runner.req_to_token_pool,
                self.verify_width,
                max_depth=self.forward_width if self.tree_seed_root else self.forward_width - 1,
            )
            if self.tree_seed_root:
                if get_exec().mamba.enable_mamba_extra_buffer:
                    raise NotImplementedError(
                        "UNO tree mode with --uno-draft-weight-quant does not track "
                        "prefix-cache states; add --disable-radix-cache."
                    )
                tree_gdn = get_uno_tree_gdn(self.model_runner.req_to_token_pool)
                tree_gdn.seed_in_tree = True
                tree_gdn.seed_flag.zero_()
                # Quantized drafts choose the layout per batch through the device
                # flag; a bf16 seed-root draft (validation) stays fixed.
                tree_gdn.dynamic = self.draft_weight_quant == "int4"
        if self._commits_mamba_state and get_exec().mamba.enable_mamba_extra_buffer:
            log_info_on_rank0(
                logger,
                "UNO with the radix cache on a linear-attention model: speculative "
                "verify states share the linear-attention state pool, so fewer "
                "prefix snapshots stay cached than with AR. Raise "
                "--max-mamba-cache-size to keep more of them.",
            )

    def _commit_mamba_state(
        self,
        *,
        batch: ScheduleBatch,
        num_commit_rows: torch.Tensor,
        track_from: Optional[torch.Tensor] = None,
    ) -> None:
        """Advance each request's linear-attention state past the first
        ``num_commit_rows`` rows of the forward that just ran.

        ``track_from`` is the sequence length before row 0. When given and the
        prefix cache tracks states, the state at a track boundary crossed by
        these rows is also snapshotted (the scheduler records the same
        crossing, see ``_mamba_check_track_boundary``)."""
        steps_to_track = None
        if batch.mamba_track_indices is not None:
            steps_to_track = torch.full_like(num_commit_rows, -1)  # no snapshot
            if track_from is not None:
                steps_to_track = uno_mamba_track_steps(
                    track_from,
                    num_commit_rows,
                    mamba_track_grid(batch.tree_cache.page_size),
                )
        commit_mamba_states_after_verify(
            target_worker=self.target_worker,
            batch=batch,
            accept_lens=num_commit_rows,
            # Only checked for emptiness once the step indices are supplied.
            accept_index=num_commit_rows,
            draft_token_num=self.forward_width,
            prepared_step_indices=(num_commit_rows - 1, steps_to_track),
        )
    def init_cuda_graphs(self):
        """Capture only the private F-wide tree-draft graph."""

        self._uno_draft_cuda_graph_runner = None
        if not self._private_draft or self.model_runner.decode_cuda_graph_runner is None:
            return None
        if self._uno_draft_attn_backend is None:
            raise RuntimeError(
                "UNO tree draft graph capture requires its attention backend."
            )

        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(
            self.device,
            self.gpu_id,
            empty_cache=False,
        )
        log_info_on_rank0(
            logger,
            "Capture UNO tree draft CUDA graph begin. "
            f"num_tokens_per_req={self.draft_width}, "
            f"avail mem={before_mem:.2f} GB",
        )
        with self._bind_uno_draft_runtime():
            self._uno_draft_cuda_graph_runner = UnoDecodeCudaGraphRunner(
                self.model_runner,
                tree_draft_attn_backend=self._uno_draft_attn_backend,
                tree_draft_width=self.draft_width,
            )

        after_mem = get_available_gpu_memory(
            self.device,
            self.gpu_id,
            empty_cache=False,
        )
        capture_time = time.perf_counter() - tic
        self._additional_graph_memory_usage["draft_decode"] = before_mem - after_mem
        self._additional_graph_time_usage["draft_decode"] = capture_time
        log_info_on_rank0(
            logger,
            "Capture UNO tree draft CUDA graph end. "
            f"elapsed={capture_time:.2f} s, "
            f"mem usage={(before_mem - after_mem):.2f} GB, "
            f"avail mem={after_mem:.2f} GB.",
        )

        return None

    @property
    def draft_worker(self):
        # Both passes use the target runner and its KV pool.
        return None

    @property
    def last_shared_read_runner(self):
        # The target verify is the final phase that reads shared scheduler
        # buffers, so its runner owns the WAR-barrier completion event.
        return self._target_worker.model_runner

    @property
    def spec_v2_attn_backends(self) -> tuple:
        """Return every attention backend touched by one UNO step.

        Linear UNO uses only the target runner's native backend. Tree UNO adds
        one private F-wide draft backend before finishing on the native Q-wide
        target backend. The scheduler ORs these capabilities when deciding
        whether FutureMap must carry a CPU sequence-length mirror.
        """

        target_backend = self._target_worker.model_runner.attn_backend
        if not self._private_draft:
            return (target_backend,)
        return (target_backend, self._uno_draft_attn_backend)

    def __getattr__(self, name):
        # Scheduler-facing methods not implemented by this wrapper belong to
        # the target worker. Guard initialization to avoid recursive lookup.
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    def _sync_tp(self, **tensors: torch.Tensor) -> None:
        """Every TP rank adopts rank 0's tensors (sampling draws per-rank random numbers).

        With SGLANG_UNO_TP_CHECK=1 a rank logs each tensor that differed from rank 0 before adopting it."""
        group = get_parallel().tp_group
        if group.world_size == 1:
            return
        check = os.environ.get("SGLANG_UNO_TP_CHECK") == "1"
        for name, tensor in tensors.items():
            mine = tensor.clone() if check else None
            group.broadcast(tensor, src=0)
            if check and not torch.equal(mine, tensor):
                logger.warning(
                    "UNO TP check: rank %d differed from rank 0 on %s", group.rank_in_group, name
                )

    def _validate_batch(self, batch: ScheduleBatch) -> None:
        if batch.forward_mode.is_idle():
            raise NotImplementedError("UNO does not support idle batches.")

        if batch.forward_mode.is_mixed() or (
            batch.forward_mode.is_decode() and batch.is_extend_in_batch
        ):
            raise NotImplementedError(
                "UNO does not support mixed extend/decode batches."
            )

        if not batch.spec_algorithm.is_uno():
            raise RuntimeError(
                "UnoWorkerV2 received a batch whose speculative algorithm is not UNO."
            )

        sampling_info = batch.sampling_info
        if sampling_info is None:
            raise RuntimeError("UNO requires sampling metadata.")

        if sampling_info.need_min_p_sampling:
            raise NotImplementedError("UNO does not support min-p sampling.")

        if batch.has_grammar:
            raise NotImplementedError("UNO does not support grammar decoding.")

        if batch.return_logprob:
            raise NotImplementedError("UNO does not support returned logprobs.")

        if batch.return_hidden_states:
            raise NotImplementedError("UNO does not support returned hidden states.")

        penalizer = sampling_info.penalizer_orchestrator
        penalties_active = (
            (penalizer is not None and penalizer.is_required)
            or sampling_info.acc_additive_penalties is not None
            or sampling_info.acc_scaling_penalties is not None
        )
        if penalties_active:
            raise NotImplementedError("UNO does not support sampling penalties.")

        if sampling_info.logit_bias is not None:
            raise NotImplementedError("UNO does not support logit bias.")

        if sampling_info.has_custom_logit_processor:
            raise NotImplementedError("UNO does not support custom logit processors.")

        if any(req.lora_id is not None for req in batch.reqs):
            raise NotImplementedError("UNO does not support multi-LoRA.")

    def _make_forward_batch(
        self,
        *,
        spec_input_type: SpecInputType,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        prefix_lens: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        seq_lens_sum: Optional[int],
        req_pool_indices: torch.Tensor,
        draft_token_num: Optional[int] = None,
    ) -> ForwardBatch:
        input_ids = input_ids.reshape(-1)
        positions = positions.reshape(-1)
        out_cache_loc = out_cache_loc.reshape(-1)

        spec_info = UnoForwardInput(
            spec_input_type=spec_input_type,
            positions=positions,
            draft_token_num=draft_token_num or self.forward_width,
        )

        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=len(prefix_lens),
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=prefix_lens,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            spec_algorithm=SpeculativeAlgorithm.UNO,
            spec_info=spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        if self.model_runner.model_config.model_is_mrope:
            # mrope models (e.g. Qwen3.5 / Qwen3.8) read forward_batch.mrope_positions
            # instead of positions. UNO rows are text-only, so every mrope axis
            # carries the 1-D position (as compute_spec_mrope_positions does for
            # text-only batches). Without this, eager forwards crash on None and
            # CUDA-graph replays keep whatever the shared buffer last held.
            forward_batch.mrope_positions = positions.to(torch.int64).unsqueeze(0).repeat(3, 1)
        self.model_runner.kv_index_translator.bind_own_plan(forward_batch)
        return forward_batch

    def _run_target_block(
        self,
        forward_batch: ForwardBatch,
        *,
        need_top1: bool = True,
    ) -> tuple:
        result = self.target_worker.forward_batch_generation(
            batch=None,
            forward_batch=forward_batch,
            is_verify=True,
        )

        if result.logits_output is None:
            raise RuntimeError("UNO target block returned no logits output.")

        logits = result.logits_output.next_token_logits
        if logits is None:
            raise RuntimeError("UNO target block returned no next-token logits.")

        width = getattr(forward_batch.spec_info, "draft_token_num", None) or self.forward_width
        expected_rows = forward_batch.batch_size * width
        if logits.ndim != 2 or logits.shape[0] != expected_rows:
            raise RuntimeError(
                "UNO target block returned an invalid logits shape: "
                f"expected ({expected_rows}, vocab_size), got "
                f"{tuple(logits.shape)}."
            )

        # DFlash consumes logits directly; only greedy acceptance needs top-1.
        if not need_top1:
            return result, None

        predictions = torch.argmax(logits, dim=-1).view(
            forward_batch.batch_size,
            width,
        )
        return result, predictions

    @staticmethod
    def _accept_and_pack(
        *,
        candidates: torch.Tensor,
        target_top1: torch.Tensor,
        committed_seq_lens: torch.Tensor,
    ) -> tuple:
        if candidates.ndim != 2:
            raise RuntimeError(
                f"UNO candidates must be rank 2, got shape={tuple(candidates.shape)}."
            )
        if target_top1.shape != candidates.shape:
            raise RuntimeError(
                "UNO candidate and target shapes differ: "
                f"{tuple(candidates.shape)} versus {tuple(target_top1.shape)}."
            )

        batch_size, forward_width = candidates.shape
        device = candidates.device

        # forward_width is static configuration, so this branch does not inspect
        # or synchronize a device tensor.
        if forward_width == 1:
            accepted_specs = torch.zeros(
                batch_size,
                dtype=torch.int32,
                device=device,
            )
        else:
            matches = candidates[:, 1:] == target_top1[:, :-1]
            accepted_specs = (
                matches.to(torch.int32).cumprod(dim=1).sum(dim=1).to(torch.int32)
            )

        accepted_specs_long = accepted_specs.to(torch.int64)
        correction = target_top1.gather(
            1,
            accepted_specs_long[:, None],
        ).squeeze(1)

        output_ids = torch.zeros(
            (batch_size, forward_width + 1),
            dtype=torch.int64,
            device=device,
        )
        output_ids[:, :forward_width].copy_(candidates)
        output_ids.scatter_(
            1,
            (accepted_specs_long + 1)[:, None],
            correction[:, None],
        )

        accept_lens = accepted_specs + 2
        new_seq_lens = committed_seq_lens + accept_lens.to(committed_seq_lens.dtype)

        return output_ids, accept_lens, new_seq_lens, correction

    def _reset_replayssm_spec_cursors(self, batch: ScheduleBatch) -> None:
        """Empty the ReplaySSM spec ring of every request in a prefill batch.

        The allocator also zeroes these cursors when a request slot is handed out,
        but that write is not ordered after the previous owner's last verify
        commit on the forward stream, which can then leave stale cursors behind.
        A prefilling request has no ring entries, so resetting here (in stream
        order, before its prefill) is always safe.
        """
        mamba_pool = getattr(self.model_runner.req_to_token_pool, "mamba_pool", None)
        write_pos = getattr(mamba_pool, "replayssm_spec_write_pos", None)
        if write_pos is None:
            return
        rows = batch.req_pool_indices.to(device=write_pos.device, dtype=torch.int64)
        write_pos[rows] = 0
        mamba_pool.replayssm_cache_base[rows] = 0
        mamba_pool.replayssm_is_flush[rows] = 0

    def _forward_prefill(
        self,
        batch: ScheduleBatch,
        on_publish,
    ) -> GenerationBatchResult:
        self._reset_replayssm_spec_cursors(batch)
        result = self.target_worker.forward_batch_generation(batch)
        if not isinstance(result.next_token_ids, torch.Tensor):
            raise RuntimeError("UNO target prefill returned no sampled seed tensor.")

        seed_tokens = result.next_token_ids.reshape(-1)
        if seed_tokens.shape[0] != len(batch.reqs):
            raise RuntimeError(
                "UNO prefill seed count does not match batch size: "
                f"{seed_tokens.shape[0]} versus {len(batch.reqs)}."
            )

        result.new_seq_lens = batch.seq_lens
        result.next_draft_input = UnoDraftInput(
            bonus_tokens=seed_tokens,
            new_seq_lens=batch.seq_lens,
            forward_width=self.forward_width,
        )
        if self.recycle:  # a (re)started request has no tail yet; slots are reused
            self._recycle_buffers()[1][batch.req_pool_indices.to(torch.int64)] = 0

        if on_publish is not None:
            on_publish(result.new_seq_lens)
        return result

    def _forward_decode_tree(
        self,
        batch: ScheduleBatch,
        on_publish,
    ) -> GenerationBatchResult:
        """Run UNO's F-wide proposal pass, then native EAGLE Q-node verify."""

        draft_state = batch.spec_info

        if batch.seq_lens.is_cuda:
            batch.seq_lens.record_stream(
                torch.get_device_module(self.device).current_stream()
            )

        batch_size = len(batch.seq_lens)
        committed_seq_lens = batch.seq_lens.clone()
        seed_tokens = draft_state.bonus_tokens.reshape(-1).to(
            device=self.device,
            dtype=torch.int64,
        )

        committed_seq_lens_cpu = None
        if batch.seq_lens_cpu is not None:
            committed_seq_lens_cpu = batch.seq_lens_cpu.to(
                device="cpu",
                dtype=torch.int64,
            )
            draft_seq_lens_cpu = committed_seq_lens_cpu + self.forward_width
            draft_seq_lens_sum = int(draft_seq_lens_cpu.sum())
        elif draft_state.reserved_seq_lens_cpu is not None:
            # This host tensor is a planning upper bound only.  The device
            # frontier below remains the exact committed length.
            draft_seq_lens_cpu = draft_state.reserved_seq_lens_cpu
            draft_seq_lens_sum = draft_state.reserved_seq_lens_sum
        else:
            draft_seq_lens_cpu = None
            draft_seq_lens_sum = None

        draft_positions = (
            committed_seq_lens.to(torch.int64)[:, None]
            + (self._tail_offsets[None, : self.forward_width])
        )
        req_pool_indices_long = batch.req_pool_indices.to(torch.int64)
        req_to_token = self.model_runner.req_to_token_pool.req_to_token
        draft_locs = req_to_token[
            req_pool_indices_long[:, None],
            draft_positions,
        ].to(torch.int64)

        draft_input_ids = build_uno_draft_input(
            seed_tokens=seed_tokens,
            forward_width=self.forward_width,
            vocab_size=self.model_runner.model_config.vocab_size,
        )
        draft_forward_batch = self._make_forward_batch(
            spec_input_type=SpecInputType.UNO_DRAFT,
            input_ids=draft_input_ids,
            positions=draft_positions,
            out_cache_loc=draft_locs,
            prefix_lens=committed_seq_lens,
            seq_lens_cpu=draft_seq_lens_cpu,
            seq_lens_sum=draft_seq_lens_sum,
            req_pool_indices=batch.req_pool_indices,
        )
        draft_result, _ = self._run_draft_block(
            draft_forward_batch,
            need_top1=False,
        )
        draft_logits = draft_result.logits_output.next_token_logits.reshape(
            batch_size,
            self.forward_width,
            -1,
        )
        # On GDN models the draft seed's state is not committed here: the tree
        # verify starts from it and the verify commit replays seed + path.

        sampling_info = batch.sampling_info
        # Seed-root only while the draft can read quantized weights (padding a
        # graph batch only adds rows, which keeps the draft in bf16 beyond this).
        seed_root = self.tree_seed_root and (
            batch_size * self.forward_width <= self._tree_seed_root_max_rows
        )
        tree_gdn = get_uno_tree_gdn(self.model_runner.req_to_token_pool)
        if tree_gdn is not None and tree_gdn.dynamic:
            tree_gdn.seed_in_tree = seed_root
            tree_gdn.seed_flag.fill_(0 if seed_root else 1)
        if seed_root:
            # The seed is the root (its KV and GDN state come from the verify) and
            # the clean row is the first tree level, accepted like any other.
            clean_root_tokens = None
            tree_root_tokens = seed_tokens
            tree_logits = draft_logits
        else:
            if sampling_info.is_all_greedy:
                clean_root_tokens = torch.argmax(
                    draft_logits[:, 0, :],
                    dim=-1,
                )
            else:
                clean_root_tokens = sample_uno_clean_root(
                    seed_tokens=seed_tokens,
                    draft_logits=draft_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_state.max_top_k,
                    uniform_top_k_value=draft_state.uniform_top_k_value,
                )
            self._sync_tp(clean_root_tokens=clean_root_tokens)
            tree_root_tokens = clean_root_tokens
            tree_logits = draft_logits[:, 1:, :]

        # Coupled root: the draft ranks its first-level candidates by score + G and
        # the verify takes argmax(log p + G) at the root (an exact sample of p), so
        # the first level is accepted with probability ~1 - TV(p, q) instead of the
        # mass p puts on fixed candidates. Single rank, unseeded sampling only.
        root_noise = None
        if (
            seed_root
            and self.tree_coupled_root
            and self.rectifier is not None
            and self.forward_width > 1
            and not sampling_info.is_all_greedy
            and sampling_info.sampling_seed is None
            and get_parallel().tp_size == 1
        ):
            root_noise = torch.empty(
                (batch_size, draft_logits.size(-1)), dtype=torch.float32, device=self.device
            ).exponential_().log_().neg_()

        rectified_children = None
        if self.rectifier is not None and self.forward_width > 1:
            # Each tree node's children are rectified on the node's own token; the
            # clean row (first level of a seed-root tree) is never rectified.
            rectified_children = self.rectifier.tree_children(
                draft_logits=tree_logits,
                root_tokens=tree_root_tokens,
                temperatures=sampling_info.temperatures,
                top_k=self.candidate_top_k,
                first_row_bias=not seed_root,
                root_noise=root_noise,
                noise_mass=self.tree_coupled_root >= 2,
            )
        proposal = build_uno_tree_proposal(
            tree_root_tokens,
            tree_logits,
            max_nodes=self.verify_width,
            candidate_top_k=self.candidate_top_k,
            temperature=sampling_info.temperatures,
            workspace=self._uno_tree_workspace,
            rectified_children=rectified_children,
        )
        self._sync_tp(
            root_tokens=proposal.root_tokens,
            parent_list=proposal.parent_list,
            top_scores_index=proposal.top_scores_index,
            draft_tokens=proposal.draft_tokens,
        )

        # Clean-root trees: the first pass wrote the carried seed at C, so EAGLE
        # gets a shallow batch whose KV-ready prefix is C+1; its allocator assigns
        # all Q tree slots at C+1 and its compactor can stay unchanged. Seed-root
        # trees verify the seed too: the prefix is the committed C.
        prefix_shift = 0 if seed_root else 1
        if self._commits_mamba_state:
            prepare_mamba_track_for_verify(batch)  # no-op without extra_buffer
        verify_batch = copy.copy(batch)
        verify_batch.seq_lens = committed_seq_lens + prefix_shift
        if committed_seq_lens_cpu is None:
            verify_batch.seq_lens_cpu = None
            verify_batch.seq_lens_sum = None
        else:
            verify_batch.seq_lens_cpu = committed_seq_lens_cpu + prefix_shift
            verify_batch.seq_lens_sum = int(verify_batch.seq_lens_cpu.sum())

        verify_input = build_eagle_verify_input(
            verify_batch,
            EagleDraftInput(bonus_tokens=proposal.root_tokens),
            proposal.parent_list,
            proposal.top_scores_index,
            proposal.draft_tokens,
            None,
            target_worker=self.target_worker,
            topk=self.candidate_top_k,
            num_steps=self.tree_depth + (1 if seed_root else 0),
            num_draft_tokens=self.verify_width,
            tree_mask_mode=default_tree_mask_mode(),
            device=self.device,
        )
        verify_batch.spec_info = verify_input
        if self.plan_stream is not None:
            # C+1 was produced on the forward stream immediately above.  The
            # generic EAGLE path receives an older, already-visible frontier;
            # UNO must explicitly order its freshly derived tensor before the
            # plan stream assigns Q verify cache locations from it.
            self.plan_stream.wait_stream(
                torch.get_device_module(self.device).current_stream()
            )
        eagle_result = run_eagle_verify(
            verify_batch,
            target_worker=self.target_worker,
            req_to_token_pool=self.model_runner.req_to_token_pool,
            token_to_kv_pool_allocator=(self.model_runner.token_to_kv_pool_allocator),
            plan_stream=self.plan_stream,
            plan_stream_ctx=self.plan_stream_ctx,
            topk=self.candidate_top_k,
            num_draft_tokens=self.verify_width,
            device=self.device,
            metadata_ready_pre_pad=False,
            finalize_tree_path=True,
            uno_target_max_top_k=draft_state.max_top_k,
            uno_root_noise=root_noise,
        )

        packed = pack_uno_tree_result(
            clean_root_tokens=clean_root_tokens,
            eagle_predict=eagle_result.next_token_ids,
            eagle_accept_lens=eagle_result.accept_lens,
            draft_width=self.forward_width,
            batch_size=batch_size,
        )
        new_seq_lens = eagle_result.new_seq_lens
        next_draft_input = UnoDraftInput(
            bonus_tokens=eagle_result.next_draft_input.bonus_tokens,
            new_seq_lens=new_seq_lens,
            forward_width=self.forward_width,
        )

        if on_publish is not None:
            on_publish(new_seq_lens)

        # Preserve EAGLE's verify ForwardBatch keep-alive refs verbatim. FutureMap
        # relays the wrapped bonus; on_publish above relays the new frontier.
        return GenerationBatchResult(
            logits_output=eagle_result.logits_output,
            next_token_ids=packed.output_ids.reshape(-1),
            accept_lens=packed.accept_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.forward_width,
            speculative_output_stride=self.forward_width + 1,
            num_non_draft_tokens_per_req=1 if seed_root else 2,
            new_seq_lens=new_seq_lens,
            can_run_cuda_graph=eagle_result.can_run_cuda_graph,
            routed_experts_output=eagle_result.routed_experts_output,
            indexer_topk_output=eagle_result.indexer_topk_output,
            extra_keep_alive_refs=eagle_result.extra_keep_alive_refs,
        )

    def _forward_decode(
        self,
        batch: ScheduleBatch,
        on_publish,
    ) -> GenerationBatchResult:
        if self.tree_mode:
            return self._forward_decode_tree(batch, on_publish)

        draft_state = batch.spec_info

        if batch.seq_lens.is_cuda:
            batch.seq_lens.record_stream(
                torch.get_device_module(self.device).current_stream()
            )

        batch_size = len(batch.seq_lens)
        committed_seq_lens = batch.seq_lens.clone()
        if self._commits_mamba_state:
            prepare_mamba_track_for_verify(batch)  # no-op without extra_buffer

        seed_tokens = draft_state.bonus_tokens.reshape(-1).to(
            device=self.device,
            dtype=torch.int64,
        )

        if batch.seq_lens_cpu is not None:
            committed_seq_lens_cpu = batch.seq_lens_cpu.to(
                device="cpu",
                dtype=torch.int32,
            )
            draft_seq_lens_cpu = committed_seq_lens_cpu + self.forward_width
            verify_seq_lens_cpu = committed_seq_lens_cpu + self.tail_width
            draft_seq_lens_sum = int(draft_seq_lens_cpu.sum())
            verify_seq_lens_sum = int(verify_seq_lens_cpu.sum())
            # The draft pass itself spans draft_width rows (F with the seed in verify).
            draft_pass_seq_lens_cpu = committed_seq_lens_cpu + self.draft_width
            draft_pass_seq_lens_sum = int(draft_pass_seq_lens_cpu.sum())
        elif draft_state.reserved_seq_lens_cpu is not None:
            # Triton only needs a safe host planning bound. The allocator's
            # retained reservation avoids a D2H copy when FutureMap keeps the
            # exact committed frontier on GPU.
            draft_seq_lens_cpu = draft_state.reserved_seq_lens_cpu
            verify_seq_lens_cpu = draft_state.reserved_seq_lens_cpu
            draft_seq_lens_sum = draft_state.reserved_seq_lens_sum
            verify_seq_lens_sum = draft_state.reserved_seq_lens_sum
            draft_pass_seq_lens_cpu = draft_seq_lens_cpu
            draft_pass_seq_lens_sum = draft_seq_lens_sum
        else:
            draft_seq_lens_cpu = None
            verify_seq_lens_cpu = None
            draft_seq_lens_sum = None
            verify_seq_lens_sum = None
            draft_pass_seq_lens_cpu = None
            draft_pass_seq_lens_sum = None

        logical_positions = (
            committed_seq_lens.to(torch.int64)[:, None] + (self._tail_offsets[None, :])
        )
        req_pool_indices_long = batch.req_pool_indices.to(torch.int64)
        req_to_token = self.model_runner.req_to_token_pool.req_to_token
        tail_locs = req_to_token[
            req_pool_indices_long[:, None],
            logical_positions,
        ].to(torch.int64)

        recycle_slots = None
        recycle_kwargs = {}
        if self.recycle:
            recycle_slots = batch.req_pool_indices.to(torch.int64)
            tail_tokens, tail_lens = self._recycle_buffers()
            recycle_kwargs = dict(
                hint_tokens=tail_tokens[recycle_slots],
                hint_lens=tail_lens[recycle_slots],
            )
        draft_input_ids = build_uno_draft_input(
            seed_tokens=seed_tokens,
            forward_width=self.draft_width,
            vocab_size=self.model_runner.model_config.vocab_size,
            **recycle_kwargs,
        )
        draft_forward_batch = self._make_forward_batch(
            spec_input_type=SpecInputType.UNO_DRAFT,
            input_ids=draft_input_ids,
            positions=logical_positions[:, : self.draft_width],
            out_cache_loc=tail_locs[:, : self.draft_width],
            prefix_lens=committed_seq_lens,
            seq_lens_cpu=draft_pass_seq_lens_cpu,
            seq_lens_sum=draft_pass_seq_lens_sum,
            req_pool_indices=batch.req_pool_indices,
            draft_token_num=self.draft_width,
        )
        sampling_info = batch.sampling_info
        all_greedy = sampling_info.is_all_greedy
        max_top_k = draft_state.max_top_k
        uniform_top_k_value = draft_state.uniform_top_k_value
        draft_result, candidates = self._run_draft_block(
            draft_forward_batch,
            need_top1=all_greedy,
        )
        if self._commits_mamba_state and not self.seed_in_verify:
            # Only the seed row of the draft pass is a real token.
            self._commit_mamba_state(
                batch=batch,
                num_commit_rows=torch.ones(
                    batch_size, dtype=torch.int64, device=self.device
                ),
            )
        if self.seed_in_verify:
            return self._verify_with_seed_row(
                batch=batch,
                draft_result=draft_result,
                draft_top1=candidates,
                seed_tokens=seed_tokens,
                committed_seq_lens=committed_seq_lens,
                logical_positions=logical_positions,
                tail_locs=tail_locs,
                seq_lens_cpu=draft_seq_lens_cpu,
                seq_lens_sum=draft_seq_lens_sum,
                max_top_k=max_top_k,
                uniform_top_k_value=uniform_top_k_value,
                on_publish=on_publish,
            )
        if not all_greedy:
            draft_logits = draft_result.logits_output.next_token_logits.reshape(
                batch_size,
                self.forward_width,
                -1,
            )
            candidates, draft_distribution = sample_uno_candidates(
                draft_logits=draft_logits,
                sampling_info=sampling_info,
                max_top_k=max_top_k,
                uniform_top_k_value=uniform_top_k_value,
                rectifier=self.rectifier,
                include_clean=self._uno_window_seed,
            )
            self._sync_tp(candidates=candidates)
        elif self.rectifier is not None:
            candidates = rectify_uno_greedy_candidates(
                candidates=candidates,
                draft_logits=draft_result.logits_output.next_token_logits.reshape(
                    batch_size,
                    self.forward_width,
                    -1,
                ),
                rectifier=self.rectifier,
            )
            self._sync_tp(candidates=candidates)

        # Usual layout: the seed row stays from the draft pass and verify covers the F tokens after it. With the
        # window the seed row was windowed, so verify starts at the seed row instead: the same layout shifted back
        # by one token, and the seed row's token c0 becomes a verified draft.
        shift = 1 if self._uno_window_seed else 0
        if shift:
            candidates, draft_distribution = shift_uno_seed_into_verify(
                seed_tokens=seed_tokens,
                candidates=candidates,
                draft_distribution=None if all_greedy else draft_distribution,
            )
            self._sync_tp(candidates=candidates)
        accept_base = committed_seq_lens - shift
        verify_forward_batch = self._make_forward_batch(
            spec_input_type=SpecInputType.UNO_VERIFY,
            input_ids=candidates,
            positions=logical_positions[:, 1 - shift : self.tail_width - shift],
            out_cache_loc=tail_locs[:, 1 - shift : self.tail_width - shift],
            prefix_lens=accept_base + 1,
            seq_lens_cpu=verify_seq_lens_cpu,
            seq_lens_sum=verify_seq_lens_sum,
            req_pool_indices=batch.req_pool_indices,
        )
        verify_result, target_top1 = self._run_target_block(
            verify_forward_batch,
            need_top1=all_greedy,
        )

        if all_greedy:
            output_ids, accept_lens, new_seq_lens, correction = self._accept_and_pack(
                candidates=candidates,
                target_top1=target_top1,
                committed_seq_lens=accept_base,
            )
        else:
            sampling_result = run_uno_sampling(
                candidates=candidates,
                next_token_logits=verify_result.logits_output.next_token_logits,
                sampling_info=sampling_info,
                committed_frontiers=accept_base,
                draft_distribution=draft_distribution,
                max_top_k=max_top_k,
                uniform_top_k_value=uniform_top_k_value,
            )
            output_ids = sampling_result.output_ids
            accept_lens = sampling_result.accept_lens
            new_seq_lens = sampling_result.new_seq_lens
            correction = sampling_result.next_seed_tokens
            self._sync_tp(
                output_ids=output_ids,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                correction=correction,
            )

        if SIMULATE_ACC_LEN > 0:
            # Benchmark knob: both passes and the real acceptance ran above; only the committed length is forced.
            output_ids, accept_lens, new_seq_lens, correction = simulate_uno_acceptance(
                candidates=candidates,
                next_token_logits=verify_result.logits_output.next_token_logits,
                committed_seq_lens=accept_base,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                shift=shift,
            )
            self._sync_tp(
                output_ids=output_ids,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                correction=correction,
            )

        if shift:
            # Slot 0 is the seed, which the previous round already emitted.
            output_ids = torch.nn.functional.pad(output_ids[:, 1:], (0, 1))
            accept_lens = accept_lens - 1

        if self.recycle:
            tail, tail_lens = extract_uno_recycle_tail(candidates, accept_lens)
            self._recycle_tokens[recycle_slots] = tail
            self._recycle_lens[recycle_slots] = tail_lens

        if self._commits_mamba_state:
            # Verify row 0 is the clean root; rows 1..k are the accepted drafts.
            self._commit_mamba_state(
                batch=batch,
                num_commit_rows=accept_lens.to(torch.int64) - 1,
                track_from=committed_seq_lens.to(torch.int64) + 1,
            )

        next_draft_input = UnoDraftInput(
            bonus_tokens=correction,
            new_seq_lens=new_seq_lens,
            forward_width=self.forward_width,
        )

        if on_publish is not None:
            on_publish(new_seq_lens)

        return GenerationBatchResult(
            logits_output=verify_result.logits_output,
            next_token_ids=output_ids.reshape(-1),
            accept_lens=accept_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.forward_width,
            speculative_output_stride=self.tail_width,
            num_non_draft_tokens_per_req=2 - shift,
            new_seq_lens=new_seq_lens,
            can_run_cuda_graph=verify_result.can_run_cuda_graph,
            routed_experts_output=verify_result.routed_experts_output,
            indexer_topk_output=verify_result.indexer_topk_output,
        )

    def _verify_with_seed_row(
        self,
        *,
        batch: ScheduleBatch,
        draft_result,
        draft_top1,
        seed_tokens: torch.Tensor,
        committed_seq_lens: torch.Tensor,
        logical_positions: torch.Tensor,
        tail_locs: torch.Tensor,
        seq_lens_cpu,
        seq_lens_sum,
        max_top_k: int,
        uniform_top_k_value,
        on_publish,
    ) -> GenerationBatchResult:
        """Linear decode for --uno-draft-weight-quant: verify [seed, clean, drafts].

        The draft pass (draft_width = F rows, [seed, noise x (F - 1)]) committed no
        KV or recurrent state. The bf16 verify writes the seed row and accepts the
        clean token by rejection sampling against its q, like the drafts; dropping
        the seed column leaves the regular UNO result layout.
        """
        batch_size = len(committed_seq_lens)
        block = self.block_width
        sampling_info = batch.sampling_info
        all_greedy = sampling_info.is_all_greedy
        draft_logits = draft_result.logits_output.next_token_logits.reshape(
            batch_size, self.draft_width, -1
        )[:, :block, :]
        if all_greedy:
            candidates = draft_top1[:, :block]
            if self.rectifier is not None:
                candidates = rectify_uno_greedy_candidates(
                    candidates=candidates,
                    draft_logits=draft_logits,
                    rectifier=self.rectifier,
                )
            draft_distribution = None
        else:
            candidates, draft_distribution = sample_uno_candidates(
                draft_logits=draft_logits,
                sampling_info=sampling_info,
                max_top_k=max_top_k,
                uniform_top_k_value=uniform_top_k_value,
                rectifier=self.rectifier,
                include_clean=True,
            )
        self._sync_tp(candidates=candidates)

        verify_input = torch.cat(
            (seed_tokens.to(candidates.dtype)[:, None], candidates), dim=1
        )
        verify_forward_batch = self._make_forward_batch(
            spec_input_type=SpecInputType.UNO_VERIFY,
            input_ids=verify_input,
            positions=logical_positions[:, : self.forward_width],
            out_cache_loc=tail_locs[:, : self.forward_width],
            prefix_lens=committed_seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_sum=seq_lens_sum,
            req_pool_indices=batch.req_pool_indices,
        )
        verify_result, target_top1 = self._run_target_block(
            verify_forward_batch,
            need_top1=all_greedy,
        )
        if all_greedy:
            output_ids, accept_lens, new_seq_lens, correction = self._accept_and_pack(
                candidates=verify_input,
                target_top1=target_top1,
                committed_seq_lens=committed_seq_lens,
            )
        else:
            sampling_result = run_uno_sampling(
                candidates=verify_input,
                next_token_logits=verify_result.logits_output.next_token_logits,
                sampling_info=sampling_info,
                committed_frontiers=committed_seq_lens,
                draft_distribution=draft_distribution,
                max_top_k=max_top_k,
                uniform_top_k_value=uniform_top_k_value,
            )
            output_ids = sampling_result.output_ids
            accept_lens = sampling_result.accept_lens
            new_seq_lens = sampling_result.new_seq_lens
            correction = sampling_result.next_seed_tokens
            self._sync_tp(
                output_ids=output_ids,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                correction=correction,
            )
        # The seed was emitted last step: drop its column and count. The result
        # keeps the regular stride (tail_width); the trailing column is padding.
        output_ids = torch.cat((output_ids[:, 1:], output_ids[:, :1].mul(0)), dim=1)
        accept_lens = accept_lens - 1
        new_seq_lens = new_seq_lens - 1

        if self._commits_mamba_state:
            # Verify rows 0..k: the seed and the accepted proposals.
            self._commit_mamba_state(
                batch=batch,
                num_commit_rows=accept_lens.to(torch.int64),
                track_from=committed_seq_lens.to(torch.int64),
            )

        next_draft_input = UnoDraftInput(
            bonus_tokens=correction,
            new_seq_lens=new_seq_lens,
            forward_width=self.forward_width,
        )
        if on_publish is not None:
            on_publish(new_seq_lens)
        return GenerationBatchResult(
            logits_output=verify_result.logits_output,
            next_token_ids=output_ids.reshape(-1),
            accept_lens=accept_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.forward_width,
            speculative_output_stride=self.tail_width,
            # The clean token is now a verified proposal; only the bonus is not.
            num_non_draft_tokens_per_req=1,
            new_seq_lens=new_seq_lens,
            can_run_cuda_graph=verify_result.can_run_cuda_graph,
            routed_experts_output=verify_result.routed_experts_output,
            indexer_topk_output=verify_result.indexer_topk_output,
        )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
    ) -> GenerationBatchResult:
        del grammar_barrier
        self._validate_batch(batch)

        if batch.forward_mode == ForwardMode.EXTEND:
            return self._forward_prefill(batch, on_publish)

        if batch.forward_mode == ForwardMode.DECODE:
            return self._forward_decode(batch, on_publish)

        raise RuntimeError(
            f"UNO expected an EXTEND or DECODE batch, got {batch.forward_mode}."
        )

    @contextlib.contextmanager
    def _bind_uno_draft_runtime(self):
        target_attn_backend = self.model_runner.attn_backend
        target_graph_runner = self.model_runner.decode_cuda_graph_runner
        self.model_runner.attn_backend = self._uno_draft_attn_backend
        self.model_runner.decode_cuda_graph_runner = self._uno_draft_cuda_graph_runner
        try:
            yield
        finally:
            self.model_runner.attn_backend = target_attn_backend
            self.model_runner.decode_cuda_graph_runner = target_graph_runner

    def _draft_window_backend(self, backend):
        """The FlashAttention backend carrying the window, with the validated layer selection set."""

        full = full_attention_backend(backend)
        check_layers(
            self._uno_draft_window_layers,
            int(self.model_runner.model_config.num_hidden_layers),
        )
        full.uno_draft_window_layers = self._uno_draft_window_layers
        return full

    @contextlib.contextmanager
    def _linear_draft_window_context(self):
        """Linear UNO: read only the recent keys during the draft pass, never during the verify pass."""

        if self._uno_draft_window <= 0 or self._private_draft:
            yield
            return
        full = self._draft_window_backend(self.model_runner.attn_backend)
        full.uno_draft_window = self._uno_draft_window
        try:
            yield
        finally:
            full.uno_draft_window = -1

    def _run_draft_block(
        self,
        forward_batch: ForwardBatch,
        *,
        need_top1: bool = True,
    ):
        batch_size = forward_batch.batch_size
        self.lora_manager.reset_lora_batch()
        backend_context = (
            self._bind_uno_draft_runtime()
            if self._private_draft
            else contextlib.nullcontext()
        )
        attn_context = (
            forward_context(ForwardContext(attn_backend=self._uno_draft_attn_backend))
            if self._private_draft
            else contextlib.nullcontext()
        )
        # The eager runner plans through model_runner.attn_backend, while
        # attention layers execute through ForwardContext. Tree UNO binds both
        # to the same private F/1 backend for this draft pass.
        with backend_context, attn_context, self._linear_draft_window_context():
            if self.num_speculative_proposals == 0:
                return self._run_target_block(
                    forward_batch,
                    need_top1=need_top1,
                )

            graph_runner = getattr(
                self.model_runner,
                "decode_cuda_graph_runner",
                None,
            )
            # If cuda-graph is on, reuse its captured LoRA routing
            # and replay it in _run_target_block.
            # Else, prepare routing for eager.
            if not (
                forward_batch.forward_mode.is_cuda_graph()
                and graph_runner is not None
                and graph_runner.can_run_graph(forward_batch)
            ):
                self.lora_manager.prepare_lora_token_segments(
                    lora_ids=[self._uno_seed_lora_id, self.uno_lora_id] * batch_size,
                    segment_lens=[1, self.draft_width - 1] * batch_size,
                )
            result = self._run_target_block(
                forward_batch,
                need_top1=need_top1,
            )
            # Clear LoRA routing before verification
            self.lora_manager.reset_lora_batch()
            return result
