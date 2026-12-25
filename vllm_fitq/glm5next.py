"""GLM-5.3-Flash.

- Names and shapes match vLLM's. `kv_b_proj` is unpacked to bf16: vLLM splits it into two matrices of its own.
- Three layers of four use linear attention, which runs on an A100 as it is. The fourth is sparse: an indexer scores groups of four
  tokens, and the attention reads the best 512 groups. vLLM scores with DeepGEMM and attends with FlashMLA or FlashAttention 3, none of
  which has A100 kernels. On an A100:
    - the attention is sparse_mla.py
    - keys and queries become FP8 in software (kernels/fp8_index.cu), with vLLM's arithmetic and cache layout
    - scoring and selecting are the same as for Mistral 5
- vLLM's kernels need prompts cut at group borders and handle writing separately. Ours reads the members of a group that came with an
  earlier step from the request's ring of recent keys, so any cut gives the same keys.
- Splitting over cards by layers: vLLM switches it off for this model, because its layers finish a layer's update of the four residual
  streams in the next layer. The last layer on a card has no next one: here it finishes them itself, and only the streams travel.
"""
import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import is_ampere
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer_metadata import AmpereIndexerMetadataBuilder
from vllm.models.glm5next.common import attention as stock
from vllm.models.glm5next.common import model as glm
from vllm.models.glm5next.common.sparse_indexer import _fill_causal_indices
from vllm.models.glm5next.nvidia.ops.kpool_compress import expand_pools_and_append_tail
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.indexer import Glm5NextIndexerBackend

from .mistral5 import logits_budget, prompt_topk, writing_topk
from .quant import FitqConfig, ops
from .sparse_mla import install, no_dense_workspace

FLOOR = 1e-4  # smallest peak of a vector, as in vLLM's kernels


class FitqGlm5NextConfig(FitqConfig):
    """FitqConfig.maybe_update_config() turns itself into this class for GLM-5.3-Flash."""

    def may_unpack(self, name):
        return name.endswith(".self_attn.kv_b_proj.weight") or super().may_unpack(name)

    def get_quant_method(self, layer, prefix):
        if prefix.endswith(".self_attn.kv_b_proj"):
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)

    def _install_table(self):
        if is_ampere():
            install()
            stock.Glm5NextIndexerCache.get_attn_backend = lambda self: AmpereKpoolBackend
            stock.SparseAttnIndexerKpool = AmpereKpoolIndexer
            stock.fwht128_quant_fp8 = lambda q: ops().fp8_rotated(q.contiguous(), FLOOR)


class AmpereKpoolBuilder(AmpereIndexerMetadataBuilder):
    """vLLM's A100 metadata (no DeepGEMM schedule), for FP8 keys."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.indexer_uses_fp4 = False


class AmpereKpoolBackend(Glm5NextIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return AmpereKpoolBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return Glm5NextIndexerBackend.get_supported_kernel_block_sizes(kv_cache_spec)[-1:]  # pages of 64 keys


class AmpereKpoolIndexer(torch.nn.Module):
    """Stands in for vLLM's SparseAttnIndexerKpool."""

    def __init__(self, k_cache, quant_block_size, scale_fmt, topk_tokens, head_dim, max_pool_len, max_total_seq_len, topk_indices_buffer,
                 skip_k_cache_insert=False, use_fp4_cache=False, tail_cache=None):
        super().__init__()
        config = get_current_vllm_config()
        if config.parallel_config.decode_context_parallel_size > 1 or config.parallel_config.prefill_context_parallel_size > 1:
            raise NotImplementedError("GLM-5.3-Flash on an A100: no context parallelism")
        if skip_k_cache_insert or use_fp4_cache or tail_cache is None or head_dim != 128:
            raise NotImplementedError("GLM-5.3-Flash on an A100: FP8 keys of 128 values, written by every indexer")
        self.k_cache, self.tail_cache, self.topk_tokens, self.max_pool_len = k_cache, tail_cache, topk_tokens, max_pool_len
        self.topk_indices_buffer = topk_indices_buffer

    def forward(self, hidden_states, q_quant, k, weights, *, gate_score=None, compress_ape=None, index_kpool=1, positions=None):
        return kpool_index(q_quant, k, weights, gate_score, compress_ape, positions, self.k_cache, self.tail_cache, self.topk_indices_buffer,
                           self.topk_tokens // index_kpool, self.max_pool_len)


@eager_break_during_capture
def kpool_index(q, k, weights, gate, bias, positions, k_cache, ring_cache, topk, groups, max_groups):
    """Store the keys of the groups completed in this step, then list for every token the positions its attention will read."""
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):  # vLLM measures memory with dummy steps: claim what a real one needs
        steps = 1
        if (config := get_current_vllm_config_or_none()) is not None:
            steps = config.scheduler_config.max_num_seqs * (1 + config.num_speculative_tokens)
        torch.empty(max(logits_budget() + max_groups * 128 * 5, steps * max_groups * 5), dtype=torch.uint8, device=q.device)
        return topk
    m, pool = metadata[k_cache.prefix], bias.shape[0]
    n = m.slot_mapping.shape[0]
    ops().fp8_pooled_keys(k, gate, bias, m.slot_mapping, metadata[ring_cache.prefix].slot_mapping, k_cache.kv_cache, ring_cache.kv_cache, FLOOR)
    topk[: q.shape[0]] = -1
    writing = m.num_decode_tokens
    if m.num_decodes > 0:
        select(topk[:writing], positions[:writing], pool, groups, m.max_seq_len,
               lambda out: writing_topk(m.decode, k_cache.kv_cache, q[:writing], weights[:writing], out, max_groups))
    if m.num_prefills > 0:
        # The chunks count tokens from the first of the step.
        def prompt(out):
            whole = out.new_full((n, groups), -1)
            prompt_topk(m.prefill.chunks, k_cache.kv_cache, q, weights, whole, q.shape[1])
            out.copy_(whole[writing:])

        select(topk[writing:n], positions[writing:n], pool, groups, m.prefill.max_prefill_seq_len, prompt)
    return topk


def select(out, positions, pool, groups, longest, score):
    if longest <= groups * pool:  # everything fits
        _fill_causal_indices(out, positions)
        return
    best = out.new_full((out.shape[0], groups), -1)
    score(best)
    # The groups' members, and after them the tokens that do not fill a group yet.
    expand_pools_and_append_tail(best, positions, pool, seq_offset=1, out=out)


def forward(self, input_ids, positions, intermediate_tensors, inputs_embeds=None, **kwargs):
    """Glm5NextModel.forward for one of several cards."""
    pp = get_pp_group()
    if pp.world_size == 1:
        return self._fitq_forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
    if pp.is_first_rank:
        hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
    else:
        hidden = intermediate_tensors["hidden_states"]  # the four streams; the first layer here takes them as they are
    residual = post = comb = None
    states = []
    for i, layer in enumerate(self._active_layers, start=self.start_layer):
        if i in self.aux_hidden_state_layers and (i > self.start_layer or pp.is_first_rank):  # else the card before has sent it
            states.append(self._aux_hidden_state(hidden, residual, post, comb))
        hidden, residual, post, comb = layer(positions, hidden, residual, post, comb)
    if not pp.is_last_rank:
        streams = self._aux_post_op(hidden, residual, post, comb)
        if self.end_layer in self.aux_hidden_state_layers:
            states.append(glm.hc_contract(streams, self.config.hc_mult))
        return IntermediateTensors({"hidden_states": streams, **self.pack_local_aux_hidden_states(states)})
    if self.end_layer in self.aux_hidden_state_layers:
        states.append(self._aux_hidden_state(hidden, residual, post, comb))
    hidden = self.norm(hidden)
    return (hidden, states) if states else hidden


if not hasattr(glm.Glm5NextModel, "_fitq_forward"):
    glm.Glm5NextModel._fitq_forward, glm.Glm5NextModel.forward = glm.Glm5NextModel.forward, forward
    glm.Glm5NextModel.supports_aux_hidden_states_over_pp = True


def empty_streams(self, batch_size, dtype, device):
    text = self.config.get_text_config()
    return IntermediateTensors({"hidden_states": torch.zeros((batch_size, text.hc_mult, text.hidden_size), dtype=dtype, device=device)})


def check(vllm_config):
    parallel, text = vllm_config.parallel_config, vllm_config.model_config.hf_text_config
    if parallel.pipeline_parallel_size > 1 and (parallel.use_sequence_parallel_moe or not text.mhc):
        raise NotImplementedError("GLM-5.3-Flash split by layers: only with its residual streams, and without sequence parallelism")


class FitqGlm5NextForCausalLM(glm.Glm5NextForCausalLM):
    supports_pp = True
    make_empty_intermediate_tensors = empty_streams

    def __init__(self, *, vllm_config, prefix=""):
        check(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if is_ampere():
            no_dense_workspace(self)


class FitqGlm5NextForConditionalGeneration(glm.Glm5NextForConditionalGeneration):
    supports_pp = True
    make_empty_intermediate_tensors = empty_streams
