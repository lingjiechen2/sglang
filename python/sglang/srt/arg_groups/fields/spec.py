"""Config fields of the ``spec`` namespace."""

from __future__ import annotations

import argparse
from typing import (
    Literal,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
)
from sglang.srt.arg_groups.choices import (
    LOAD_FORMAT_CHOICES,
    MOE_RUNNER_BACKEND_CHOICES,
    QUANTIZATION_CHOICES,
)


class Spec(msgspec.Struct):
    """Namespace ``spec``."""

    _NS_PATH = "spec"
    # -------------------------------------------------------------------------
    # Speculative decoding
    # -------------------------------------------------------------------------
    speculative_algorithm: A[
        Optional[str],
        "Speculative algorithm. Builtins: EAGLE, EAGLE3, NEXTN, STANDALONE, NGRAM, DFLASH, DSPARK, UNO. Or any name registered via `SpeculativeAlgorithm.register`.",
    ] = None
    uno_lora_path: A[Optional[str], "Path to the UNO draft LoRA checkpoint."] = None
    uno_enable_rectifier: A[
        bool,
        "Load the vanilla draft rectifier (rectifier_config.json and "
        "rectifier_model.safetensors) shipped next to the UNO LoRA and bias UNO "
        "drafts (linear chains and tree children) on the previous draft token. "
        "Startup fails if the files are "
        "missing. Verification stays lossless either way.",
    ] = False
    uno_enable_recycle: A[
        bool,
        "UNO draft recycling (linear mode only, block size >= 3): proposals that "
        "follow the correction token and were never verified fill the first noise "
        "slots of the request's next draft forward. Only the draft input changes; "
        "the draft distribution is still the one sampled from, so verification "
        "stays lossless. Meant for adapters trained with recycled hints.",
    ] = False
    uno_fused_lora: A[
        bool,
        "Fold UNO's draft LoRA-A into each base GEMM and apply LoRA-B with one "
        "fused kernel per layer, instead of separate LoRA GEMMs. Changes only "
        "how draft forwards execute; base-only forwards are unchanged.",
    ] = False
    uno_draft_weight_quant: A[
        Literal["none", "bf16", "int4"],
        "Linear UNO with --uno-fused-lora: draft forwards read a weight-only "
        "INT4 copy (group-128 scales, Humming GEMM) of each folded [W; A] "
        "weight. The seed row and the clean token then move into the bf16 verify "
        "(both passes run --speculative-num-draft-tokens + 1 rows; the last draft "
        "row is unused), so committed tokens still follow the target model. "
        "'bf16' runs that verify layout with unquantized drafts. Default 'none' "
        "keeps the regular UNO layout.",
    ] = "none"
    uno_draft_quant_skipped: A[
        Literal["auto", "on", "off"],
        "With --uno-fused-lora and --uno-draft-weight-quant int4: fold the "
        "decoder layers the draft adapter carries no weights for (LoRA layer skip, "
        "e.g. the skip75 adapter leaves 48 of 64 layers without LoRA) with rank 0 "
        "instead of sending them down the plain base path, so their draft GEMMs "
        "read the quantized copy too. Verify forwards still run the bf16 base "
        "GEMMs, so committed tokens are unchanged; only the draft proposals, hence "
        "the acceptance length, can move. Measured on skip75 B8 int4 (H200, 5 datasets, "
        "geomean): +10.6% throughput at c=8 for -1.2 to -2.0% acceptance, and +21.2% at "
        "c=1 with no consistent acceptance change -- the gain is larger the more "
        "bandwidth-bound the regime, since this only removes weight bytes. 'auto' applies "
        "it whenever the adapter actually skips layers and the draft is quantized, and is a "
        "no-op for an adapter that covers every layer; 'on' is the same thing spelled as a "
        "demand. Default since 2026-11-26 is 'auto': with 'off' the quantized draft reaches "
        "only the layers the adapter covers (a quarter of the model on skip75), which is "
        "almost never what someone turning on --uno-draft-weight-quant wants. 'off' keeps "
        "the plain base path, so the draft proposals -- and the acceptance length -- stay "
        "exactly as they were before this flag existed. Ignored with --uno-mova-lora.",
    ] = "auto"
    uno_draft_gptq_dir: A[
        Optional[str],
        "Directory holding the GPTQ artefacts for --uno-draft-weight-quant int4: "
        "'int4_cache/' with the quantized codes and scales, and, when a code file "
        "is missing, the per-module Hessians used to build it. Without this the "
        "INT4 copy is plain round-to-nearest. The directory must have been produced "
        "for the adapter in --uno-lora-path: nothing in a cache file name records "
        "which adapter it came from, so a directory built for a different adapter "
        "with the same folded shapes is loaded without complaint and the draft then "
        "runs on another adapter's weights. When the directory carries an "
        "'adapter.json' naming its adapter, a mismatch fails startup; one written "
        "before that file existed only warns. Supersedes UNO_DRAFT_GPTQ_DIR, which "
        "still works and warns.",
    ] = None
    uno_mova_lora: A[
        bool,
        "Apply the MoVA LoRA parts shipped next to the UNO LoRA "
        "(mova/lora.safetensors: q/k/v, dense and shared-expert MLP, and the "
        "value-expert LoRA shared by all routed value experts) on UNO draft rows. "
        "The regular LoRA manager cannot run these on K2 Horizon MoVA. Startup "
        "fails if the file is missing or the model has no MoVA attention. "
        "Base-only forwards are unchanged.",
    ] = False
    uno_seed_row_lora: A[
        bool,
        "Linear UNO with --uno-draft-weight-quant bf16: the seed row of the draft "
        "pass carries the draft adapter too (an adapter trained with an adapted "
        "root row). The verify pass recomputes the seed row without the adapter, "
        "so committed tokens still follow the target model. Default off keeps the "
        "seed row base-only.",
    ] = False
    uno_loop_draft_passes: A[
        int,
        "Looped (recurrent-depth) target models such as Ouro: UNO draft forwards "
        "run only this many passes of the shared layer stack and read the KV cache "
        "of the last passes instead of writing their own. "
        "Needs linear UNO with --uno-draft-weight-quant bf16 so the verify pass "
        "rewrites every pass's KV. Default 0 drafts with the full depth. Values above "
        "1 need --uno-loop-draft-kv-loops.",
    ] = 0
    uno_loop_draft_kv_loops: A[
        Optional[str],
        "With --uno-loop-draft-passes d: the target pass whose KV cache each draft pass "
        "reads (and writes its draft rows into), as d comma-separated 1-based pass numbers, "
        "e.g. 4,4 for a recurrent drafter whose passes all read the last pass (Chunsan's "
        "LoopingDrafter, draft_kv_loops = [4, 4, 4, 4]). A later draft pass overwrites the "
        "draft rows' K/V of an earlier pass in the same cache; the verify pass rewrites "
        "every pass's KV afterwards. Default None keeps the one-pass layout of "
        "--uno-loop-draft-passes 1 (the last pass's cache).",
    ] = None
    uno_draft_kv_window: A[
        int,
        "Draft KV window (context trimming) for UNO, in tokens; 0 (default) is off. "
        "Every row of the draft pass, the seed row included, reads only its own key and the W "
        "keys before it (FlashAttention window_size=(W, 0), W + 1 keys; a drafter trained to see "
        "N keys including its own needs W = N - 1) and the seed row carries the draft adapter, "
        "so the draft pass never reads the KV cache "
        "outside the window. The verify pass then starts at the seed row and recomputes it "
        "with the full context, so committed tokens still follow the target model (tree UNO: "
        "the seed is the verify tree's root, Q >= F + 1; --uno-seed-row-lora / "
        "--uno-loop-draft-passes: their seed-in-verify layout already does). Needs a "
        "pure-attention model with the FlashAttention backend, no recycle, no draft weight "
        "quantization other than the bf16 seed-in-verify layout, and an adapter trained with "
        "a windowed seed row.",
    ] = 0
    uno_draft_kv_window_layers: A[
        Optional[str],
        "With --uno-draft-kv-window: apply the window only to these decoder layers "
        '(0-based ids and ranges, e.g. "0,2,4-34"). Unset (default) is every layer.',
    ] = None
    speculative_draft_model_path: A[
        Optional[str],
        Arg(
            help="The path of the draft model weights. This can be a local folder or a Hugging Face repo ID.",
            aliases=["--speculative-draft-model"],
        ),
    ] = None
    speculative_boundary_reduction: A[
        Literal["ar", "rs", "rsv", "rs+rsv"],
        Arg(no_cli=True, resolvable=True),
    ] = "rs+rsv"
    speculative_draft_model_revision: A[
        Optional[str],
        "The specific draft model version to use. It can be a branch name, a tag name, or a commit id. If unspecified, will use the default version.",
    ] = None
    speculative_draft_load_format: A[
        Optional[str],
        Arg(
            help="The format of the draft model weights to load. If not specified, will use the same format as --load-format. Use 'dummy' to initialize draft model weights with random values for profiling.",
            choices=LOAD_FORMAT_CHOICES,
        ),
    ] = None
    speculative_num_steps: A[
        Optional[int],
        "The number of steps sampled from draft model in Speculative Decoding.",
    ] = None
    speculative_eagle_topk: A[
        Optional[int],
        "The number of tokens sampled from the draft model in eagle2 each step.",
    ] = None
    speculative_num_draft_tokens: A[
        Optional[int],
        "The number of tokens sampled from the draft model in Speculative Decoding.",
    ] = None
    speculative_dflash_block_size: A[
        Optional[int],
        "DFLASH only. Block size (verify window length). Alias of --speculative-num-draft-tokens for DFLASH.",
    ] = None
    speculative_domino_candidate_pool_size: A[
        int,
        "Domino only. Size of the approximate block-shared base-logit candidate pool. Set to 0 to score the full vocabulary.",
    ] = 2048
    speculative_dspark_block_size: A[
        Optional[int],
        "DSPARK only. Draft block size gamma (number of proposed draft tokens). The verify window is gamma + 1, so this sets --speculative-num-draft-tokens = gamma + 1. Omit to auto-infer gamma from the draft checkpoint block_size.",
    ] = None
    speculative_dspark_sps_table_path: A[
        Optional[str],
        "DSPARK only. Path to a pre-profiled SPS cost table (JSON) built offline with "
        "sglang.benchmark.dspark_sps_profiler, consumed by the ragged-verify "
        "scheduler (cap-accept / compact). Omit for an uninitialized flat "
        "constant-SPS table: the budget degenerates to verify-all (zero throughput "
        "gain by itself).",
    ] = None
    speculative_dspark_confidence_sts_path: A[
        Optional[str],
        "DSPARK only. Optional path to a per-position STS (sequential temperature "
        "scaling) calibration JSON, fit offline with sglang.benchmark.dspark_sts_fit. "
        "Calibrates the confidence-head survival probabilities the ragged-verify "
        "scheduler consumes. Omit to use identity (no calibration); losslessness is "
        "unaffected either way.",
    ] = None
    speculative_dspark_align_verify_tokens_to_graph_tier: A[
        bool,
        "DSPARK compact ragged-verify only. Fill the per-request verify lengths so "
        "the total verify-token count reaches the cuda-graph tier the forward is "
        "already padded to: round the dp-max scheduled total up to the captured "
        "token bucket and let the top-k allocator admit that many real draft tokens "
        "(confidence-ordered). This recovers the padding the forward pays for anyway "
        "-- both the cuda-graph bucket round-up and the dp cross-rank max -- turning "
        "it into extra real verification at the same step time. Off by default; when "
        "off the schedule is byte-for-byte unchanged.",
    ] = False
    speculative_accept_threshold_single: A[
        float,
        "Accept a draft token if its probability in the target model is greater than this threshold.",
    ] = 1.0
    speculative_accept_threshold_acc: A[
        float,
        "The accept probability of a draft token is raised from its target probability p to min(1, p / threshold_acc).",
    ] = 1.0
    speculative_use_rejection_sampling: A[
        bool, "Use rejection sampling for speculative decoding (requires topk=1)."
    ] = False
    speculative_use_block_verification: A[
        bool,
        "Use block verification for EAGLE/EAGLE3/NEXTN (requires topk=1) or for "
        "sampled DFLASH/DSPARK drafts, on CUDA or ROCm.",
    ] = False
    speculative_token_map: A[
        Optional[str],
        "The path of the draft model's small vocab table.",
    ] = None
    speculative_attention_mode: A[
        str,
        Arg(
            help="Attention backend for speculative decoding operations (both target verify and draft extend). Can be one of 'prefill' (default) or 'decode'.",
            choices=["prefill", "decode"],
            resolvable=True,
        ),
    ] = "prefill"
    speculative_draft_attention_backend: A[
        Optional[str],
        Arg(
            help="Attention backend for speculative decoding drafting.",
            resolvable=True,
        ),
    ] = None
    speculative_dsa_topk_backend: A[
        str,
        Arg(
            help="DSA indexer top-k backend for speculative draft workers. Options: 'sgl-kernel', 'torch', 'flashinfer'. The 'torch' backend currently requires SGLANG_DSA_FUSE_TOPK=false.",
            choices=["sgl-kernel", "torch", "flashinfer"],
        ),
    ] = "sgl-kernel"
    speculative_draft_kv_cache_dtype: A[
        Optional[str],
        Arg(
            help="KV cache dtype for the speculative draft model only. The draft pool is "
            "allocated with one slot per target token (draft and target share a slot index "
            "space), so for a small draft it can still rival the target pool: a 5-layer "
            "DFLASH draft costs 10240 bytes/token in bf16. Setting fp8_e4m3 halves the draft "
            "pool; the saving shows up as free device memory, so raise "
            "--mem-fraction-static to convert it into KV capacity. Default follows "
            "--kv-cache-dtype.",
            choices=["auto", "fp8_e5m2", "fp8_e4m3", "bf16", "bfloat16"],
        ),
    ] = None
    speculative_draft_window_size: A[
        Optional[int],
        "Sliding window size for the draft model. Honored by Llama EAGLE-3 (`LlamaForCausalLMEagle3`), DFLASH, and the built-in EAGLE/MTP draft-decode path on the Triton and FlashInfer draft backends; other EAGLE-3 backends (e.g. MLA-based drafters) silently ignore it. For Llama EAGLE-3, the drafter only attends to the most recent N keys (verifier hidden states + its own outputs); the verifier is unaffected. For DFLASH, the draft worker keeps a recent target-token window in its local KV cache (paged backends may retain up to one extra page on the left for alignment). For the built-in EAGLE/MTP draft, each draft-decode step attends to a --speculative-draft-sink-size sink plus the most recent N tokens, leaving the target verify pass unchanged; it is ignored (with a warning) if the draft model has a native sliding window of its own. Default is full attention/context.",
    ] = None
    speculative_draft_sink_size: A[
        Optional[int],
        "Number of leading 'attention sink' tokens the draft always attends to, in addition to the --speculative-draft-window-size recent window (StreamingLLM-style). Honored only by the built-in EAGLE/MTP draft-decode path on the Triton and FlashInfer draft backends; the Llama EAGLE-3 and DFLASH windows ignore it. 0/unset => pure recent window. Requires --speculative-draft-window-size.",
    ] = None
    speculative_moe_runner_backend: A[
        Optional[str],
        Arg(
            help="Choose the runner backend for MoE in speculative decoding. Defaults to --moe-runner-backend, except flashinfer_megamoe defaults the draft to flashinfer_trtllm (draft layers are typically unquantized, which flashinfer_megamoe's global-expert-id dispatch doesn't support).",
            choices=MOE_RUNNER_BACKEND_CHOICES,
            resolvable=True,
        ),
    ] = None
    speculative_moe_a2a_backend: A[
        Optional[str],
        Arg(
            help="Choose the backend for MoE A2A in speculative decoding. Defaults to --moe-a2a-backend, except flashinfer_megamoe defaults the draft to none (draft layers are typically unquantized, which flashinfer_megamoe's global-expert-id dispatch doesn't support).",
            choices=[
                "none",
                "deepep",
                "mooncake",
                "nixl",
                "mori",
                "ascend_fuseep",
                "flashinfer",
                "megamoe",
                "deepep_v2",
                "pplx",
                "ascend_tp",
            ],
            resolvable=True,
        ),
    ] = None
    speculative_enable_w4a4_mxfp4_megamoe: A[
        Optional[bool],
        Arg(
            help="Whether the draft model's MXFP4 MegaMoE layers use the W4A4 "
            "mxf4xmxf4 MMA type (see --enable-w4a4-mxfp4-megamoe). Pass "
            "--no-speculative-enable-w4a4-mxfp4-megamoe to keep the draft on "
            "fp8xfp4 (W4A8) while the target runs W4A4. Same as "
            "--enable-w4a4-mxfp4-megamoe if unset. A draft that runs MXFP4 "
            "MegaMoE with a different MMA type from the target may allocate an "
            "additional MegaMoE symmetric buffer after the KV pool is sized; "
            "lower --mem-fraction-static if CUDA-graph capture runs out of "
            "memory.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = None
    speculative_draft_model_quantization: A[
        Optional[str],
        Arg(
            help="The quantization method for speculative model.",
            choices=QUANTIZATION_CHOICES,
        ),
    ] = None
    # Internal provenance used after the public draft quantization inherits the
    # target value. It is a dataclass field so ServerArgs round-trips preserve
    # whether the user explicitly set the draft option; it has no CLI surface.
    _speculative_draft_quantization_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    speculative_skip_dp_mlp_sync: A[
        bool,
        "Skip the extra MLP sync that the scheduler performs before merging a new batch when speculative decoding + DP attention are both enabled.",
    ] = False
    enable_multi_layer_eagle: A[
        bool,
        Arg(
            help="Enable multi-layer Eagle speculative decoding.",
            resolvable=True,
        ),
    ] = False
    speculative_adaptive: A[
        bool,
        "Enable adaptive speculative decoding that dynamically adjusts num_steps based on acceptance rate.",
    ] = False
    speculative_adaptive_config: A[
        Optional[str],
        "Path to a JSON config file for adaptive speculative decoding tuning knobs.",
    ] = None
    spec_trace_dir: A[
        Optional[str], "Directory to write decoupled speculative decoding trace files."
    ] = None

    # -------------------------------------------------------------------------
    # Speculative decoding (ngram)
    # -------------------------------------------------------------------------
    speculative_ngram_min_bfs_breadth: A[
        int,
        "The minimum breadth for BFS (Breadth-First Search) in ngram speculative decoding.",
    ] = 1
    speculative_ngram_max_bfs_breadth: A[
        int,
        "The maximum breadth for BFS (Breadth-First Search) in ngram speculative decoding.",
    ] = 10
    speculative_ngram_match_type: A[
        Literal["BFS", "PROB"],
        "The match type for cache tree.",
    ] = "BFS"
    speculative_ngram_max_trie_depth: A[
        int,
        "The max trie depth for ngram speculative decoding.",
    ] = 18
    speculative_ngram_capacity: A[
        int,
        "The cache capacity for ngram speculative decoding.",
    ] = 10 * 1000 * 1000
    speculative_ngram_external_corpus_path: A[
        Optional[str],
        "Path to an external JSONL corpus to pre-load into SAM at startup. Additional corpora can be added at runtime via POST /add_external_corpus.",
    ] = None
    speculative_ngram_external_sam_budget: A[
        int,
        "Number of draft nodes reserved for the external SAM subtree in ngram speculative decoding.",
    ] = 0
    speculative_ngram_external_corpus_max_tokens: A[
        int,
        "Fail startup if the tokenized external ngram corpus exceeds this many tokens. Tune this based on your CPU memory budget.",
    ] = 10000000
