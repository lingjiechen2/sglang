"""Ouro (ByteDance Ouro-1.4B / 2.6B): one stack of decoder layers applied ``total_ut_steps`` times.

Each pass of the stack keeps its own KV cache: the layer ``i`` of pass ``p`` is attention layer
``p * num_hidden_layers + i`` (one RadixAttention per pass, as Nanbeige does). Every layer is a
sandwich-norm block (``input_layernorm`` / ``input_layernorm_2`` around attention,
``post_attention_layernorm`` / ``post_attention_layernorm_2`` around the MLP) and the final norm
closes every pass, the last one included, before the next pass or the LM head. The checkpoint's
early-exit gate is not loaded: serving always runs the full depth.

With ``--uno-loop-draft-passes 1`` an UNO draft forward runs one pass of the stack (the draft
adapter is applied by the LoRA manager) whose attention reads and writes the last pass's KV cache.
The seed-in-verify layout the flag requires lets the verify pass rewrite every pass's KV at the
draft rows, so the draft rows never leave KV behind.
"""

import logging
import os
from typing import Iterable, Optional, Tuple

import torch
from torch import nn

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils import add_prefix, make_layers
from sglang.srt.utils.hf_transformers_utils import get_rope_config

logger = logging.getLogger(__name__)


class OuroMLP(nn.Module):
    # --uno-fused-lora may set uno_fused_gate_up: draft rows then fuse the gate_up LoRA expand with SiLU*mul.
    supports_uno_fused_gate_up = True

    def __init__(self, config, quant_config: Optional[QuantizationConfig], prefix: str):
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Ouro supports only silu, got {config.hidden_act}.")
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()
        self.uno_fused_gate_up = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.uno_fused_gate_up is not None and self.gate_up_proj.lora_active:
            x = self.gate_up_proj.lora_backend.run_uno_fused_lora_silu_mul(self.uno_fused_gate_up, x)
            x, _ = self.down_proj(x)
            return x
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(gate_up))
        return x


class OuroAttention(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        tp_size = get_parallel().tp_size
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        assert self.total_num_kv_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = getattr(config, "head_dim", None) or (
            self.hidden_size // self.total_num_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        rope_theta, rope_scaling = get_rope_config(config)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        # One KV cache per pass of the shared stack.
        num_layers = config.num_hidden_layers
        self.attn = nn.ModuleList(
            RadixAttention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                layer_id=layer_id + loop * num_layers,
                quant_config=quant_config,
                prefix=add_prefix("attn", prefix),
            )
            for loop in range(int(config.total_ut_steps))
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        loop: int,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        output, _ = self.o_proj(self.attn[loop](q, k, v, forward_batch))
        return output


# SGLANG_OURO_RMSNORM: "hf" (default) or "fused". "hf" matches HF OuroRMSNorm, which rounds the normalized
# activation to the model dtype before the weight multiply (its own unfused kernel). "fused" uses SGLang's
# standard RMSNorm (fused residual add, weight multiply in fp32, one rounding), as every other model does.
_OURO_RMSNORM = os.environ.get("SGLANG_OURO_RMSNORM", "hf")
if _OURO_RMSNORM not in ("hf", "fused"):
    raise ValueError(f"SGLANG_OURO_RMSNORM must be 'hf' or 'fused', got {_OURO_RMSNORM!r}.")


def _norm(config) -> RMSNorm:
    return RMSNorm(
        config.hidden_size,
        eps=config.rms_norm_eps,
        cast_x_before_out_mul=_OURO_RMSNORM == "hf",
    )


class OuroDecoderLayer(nn.Module):
    """h = h + n2(attn(n1(h))); h = h + n4(mlp(n3(h))). The residual add is fused into the next norm."""

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.self_attn = OuroAttention(
            config, layer_id, quant_config, add_prefix("self_attn", prefix)
        )
        self.mlp = OuroMLP(config, quant_config, add_prefix("mlp", prefix))
        self.input_layernorm = _norm(config)
        self.input_layernorm_2 = _norm(config)
        self.post_attention_layernorm = _norm(config)
        self.post_attention_layernorm_2 = _norm(config)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        loop: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch, loop)
        hidden_states = self.input_layernorm_2(hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_attention_layernorm_2(hidden_states)
        return hidden_states, residual


class OuroModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        if get_parallel().pp_group.world_size != 1:
            raise ValueError("Ouro supports only PP=1.")
        if is_dp_attention_enabled():
            raise ValueError("Ouro does not support DP attention.")
        if any(kind != "full_attention" for kind in getattr(config, "layer_types", None) or ()):
            raise ValueError("Ouro serving supports full attention at every layer only.")
        self.config = config
        self.num_loops = int(config.total_ut_steps)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: OuroDecoderLayer(config, idx, quant_config, prefix),
            prefix=add_prefix("layers", prefix),
        )
        self.start_layer, self.end_layer = 0, config.num_hidden_layers
        self.norm = _norm(config)

    def get_input_embedding(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        kv_loops: Optional[Tuple[int, ...]] = None,
    ) -> torch.Tensor:
        """``kv_loops``: the KV cache each pass uses, one entry per pass (default: pass p uses cache p)."""
        hidden_states = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        for loop in kv_loops if kv_loops is not None else range(self.num_loops):
            residual = None
            for layer in self.layers:
                hidden_states, residual = layer(
                    positions, hidden_states, forward_batch, residual, loop
                )
            # The final norm closes every pass and feeds the next one.
            hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class OuroForCausalLM(nn.Module):
    # The UNO worker checks this before accepting --uno-loop-draft-passes.
    supports_uno_loop_draft = True

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = OuroModel(config, quant_config, add_prefix("model", prefix))
        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
            )
        self.logits_processor = LogitsProcessor(config)
        # --uno-loop-draft-passes (0 = off): UNO drafts run this many passes on the last passes' caches.
        draft_passes = int(getattr(get_spec(), "uno_loop_draft_passes", 0) or 0)
        num_loops = self.model.num_loops
        if not 0 <= draft_passes <= num_loops:
            raise ValueError(
                f"--uno-loop-draft-passes must be in [0, {num_loops}] for Ouro, got {draft_passes}."
            )
        kv_loops = getattr(get_spec(), "uno_loop_draft_kv_loops", None)
        if kv_loops:
            # --uno-loop-draft-kv-loops: draft pass i reads (and writes its rows into) target pass kv_loops[i].
            loops = tuple(int(x) - 1 for x in str(kv_loops).split(","))
            if len(loops) != draft_passes or any(not 0 <= x < num_loops for x in loops):
                raise ValueError(
                    f"--uno-loop-draft-kv-loops must list {draft_passes} pass numbers in [1, {num_loops}], "
                    f"got {kv_loops}."
                )
            self._draft_kv_loops = loops
        else:
            self._draft_kv_loops = (
                tuple(range(num_loops - draft_passes, num_loops)) if draft_passes else None
            )

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def get_input_embedding(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embedding(input_ids)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def _kv_loops(self, forward_batch: ForwardBatch) -> Optional[Tuple[int, ...]]:
        if self._draft_kv_loops is None:
            return None
        from sglang.srt.speculative.spec_info import SpecInputType

        spec_info = forward_batch.spec_info
        if getattr(spec_info, "spec_input_type", None) == SpecInputType.UNO_DRAFT:
            return self._draft_kv_loops
        return None

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ):
        assert not get_embedding, "Ouro serves generation only."
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            kv_loops=self._kv_loops(forward_batch),
        )
        return self.logits_processor(input_ids, hidden_states, self.lm_head, forward_batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name or name.startswith("model.early_exit_gate."):
                continue
            if self.config.tie_word_embeddings and name.startswith("lm_head."):
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, shard_id)
                break
            else:
                param = params_dict[name]
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded.add(name)
        missing = set(params_dict) - loaded
        if missing:
            raise ValueError(f"Ouro checkpoint is missing {sorted(missing)[:8]}")
        return loaded


EntryClass = [OuroForCausalLM]
