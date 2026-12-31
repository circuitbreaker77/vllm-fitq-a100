"""Hy4 Flash.

- Names and shapes match vLLM's. `kv_b_proj` is unpacked to bf16: vLLM splits it into two matrices of its own. So are the small matrices
  around the n-gram tables, which vLLM stacks into one.
- Attention: 12 of 42 layers are sparse, an indexer picks 511 groups of four tokens. The others see the last 512 tokens. Both read a list of
  cached rows per token and have a learnable sink per head: one more term in the softmax whose value is zero. vLLM uses FlashMLA for both and
  DeepGEMM for the indexer, neither of which has A100 kernels. On an A100:
    - SinkAttention stands in for FlashMLA, with bf16 products and fp32 sums as in sparse_mla.py, and rotary dimensions next to the latent ones
    - AmpereIndexPool stands in for the indexer. Cache pages, rings and vLLM's own integer kernels stay as they are. Its keys and queries become
      FP8 in software (kernels/fp8_index.cu); scoring is the same as for Mistral 5 and GLM-5.3-Flash
- vLLM's fused kernel for the four residual streams has no A100 version either: its Triton kernels are used.
- The four n-gram tables (29.5 GiB each, bf16) lie on the cards, each with the layer that reads it (1, 11, 21, 31): four cards, split by layers.
  vLLM would copy a table while loading and need the space twice. Here the loaded tensor becomes the table.
  Stored in 8 bits (`exact` F8_E4M3, a bf16 scale per row in `weight_scale_inv`) they take half: three cards are enough.
- The DFly drafter in the file: hy4dfly.py.
"""
import re
from contextlib import contextmanager

import torch
from torch import nn
from vllm import _custom_ops as vllm_ops
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import is_ampere
from vllm.models.hy_v4_flash.common import engram, indexpool_cache
from vllm.models.hy_v4_flash.common.vl_model import HYV4FlashVLForConditionalGeneration
from vllm.models.hy_v4_flash.nvidia import attention, compressed_indexer
from vllm.models.hy_v4_flash.nvidia.indexpool_ops import select_expand_groups
from vllm.models.hy_v4_flash.nvidia.indexpool_prepare import prepare_groups, write_tails
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.mla.flashattn_mla_sparse import FlashAttnMLASparseImpl
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

from .mistral5 import e4m3_values, logits_budget, prompt_scores
from .quant import FitqConfig, ops
from .sparse_mla import AT_ONCE, AmpereMLASparseBackend, AmpereMLASparseImpl, attend_rows, no_dense_workspace, workspace

DIM, PAGE = 128, indexpool_cache.POOL_PAGE_SIZE
stock_lookup_norm = engram.lookup_norm
FLOOR = 1e-4  # smallest peak of a vector, as in vLLM's kernels
FEW = 16  # tokens of a request up to which its keys are read in place, row by row


class FitqHy4FlashConfig(FitqConfig):
    """FitqConfig.maybe_update_config() turns itself into this class for Hy4 Flash."""

    def may_unpack(self, name):
        return ".engram_layer." in name or name.endswith(".self_attn.kv_b_proj.weight") or super().may_unpack(name)

    def get_quant_method(self, layer, prefix):
        if prefix.endswith(".self_attn.kv_b_proj"):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)

    def _install_table(self):
        install()


# ---------------------------------------------------------------- attention


def attend(q, rows, index, scale, sinks, values):
    """q [tokens, heads, dim] and rows [n, dim] in bf16. Token t reads rows[index[t]] as keys, -1 is unused; the first `values` numbers of a row are its
    value. sinks [heads]: the logit of one more key, whose value is zero."""
    return attend_rows(q, rows, index, scale, sinks=sinks.float(), values=values)


class SinkAttentionBackend(AmpereMLASparseBackend):
    @staticmethod
    def get_name():
        return "FITQ_MLA_SPARSE_SINK_A100"

    @staticmethod
    def get_impl_cls():
        return SinkAttention

    @classmethod
    def supports_sink(cls):
        return True

    @classmethod
    def supports_sliding_window(cls):
        return True

    @classmethod
    def supports_pcp(cls):
        return False

    @classmethod
    def supports_dcp(cls):
        return False


class SinkAttention(AmpereMLASparseImpl):
    def __init__(self, *args, sliding_window=None, sinks=None, **kwargs):
        # The window is in the index list; vLLM only frees the pages behind it. AmpereMLASparseImpl itself refuses rotary dimensions.
        FlashAttnMLASparseImpl.__init__(self, *args, sliding_window=None, **kwargs)
        if sinks is None or sinks.dtype != torch.float32 or sinks.shape != (self.num_heads,):
            raise ValueError("Hy4 Flash on an A100: one fp32 sink per head expected")
        self.sinks, self.windowed = sinks, sliding_window is not None

    def reserve_workspace(self):
        FlashAttnMLASparseImpl.reserve_workspace(self)
        width, dim = self.topk_indices_buffer.shape[1], self.kv_lora_rank + self.qk_rope_head_dim
        torch.empty(workspace(AT_ONCE, width, self.num_heads, dim, self.kv_lora_rank), dtype=torch.uint8, device=self.topk_indices_buffer.device)

    def _forward_mqa_kernel(self, q, kv_cache, topk_indices, valid_counts, *, layer, block_size, is_decode):
        q = torch.cat(q, -1) if isinstance(q, tuple) else q
        rows, _ = flat_kv_row_view(kv_cache, block_size)
        if not self.windowed:  # used entries come first here; in a window they come last
            topk_indices = topk_indices[:, : self.longest]
        return attend(q, rows, topk_indices, self.scale, self.sinks, self.kv_lora_rank), None


# ---------------------------------------------------------------- indexer


def frequencies(positions, rope):
    """[tokens, 32] angles. positions [tokens], or [3, tokens] with the channels shared out between the three axes."""
    if rope.get("rope_type", "default") != "default":
        raise NotImplementedError("Hy4 Flash indexer: default rotary positions only")
    j = torch.arange(32, device=positions.device)
    inverse = float(rope.get("rope_theta", 10000.0)) ** (-2 * j.float() / 64)
    if positions.ndim == 1:
        return positions.float()[:, None] * inverse
    first, second, third = rope["mrope_section"]
    if rope.get("mrope_interleaved", True):
        axis = torch.where((j % 3 == 1) & (j < 3 * second), 1, torch.where((j % 3 == 2) & (j < 3 * third), 2, 0))
    else:
        axis = (j >= first).int() + (j >= first + second).int()
    return positions.float()[axis.long()].T * inverse


def rotary(x, angle):
    """x [rows, 128] bf16: rotates the pairs (64, 65), (66, 67), ... Result, bf16: values 0-63, then the pairs' first and their second numbers."""
    cos, sin = angle.cos(), angle.sin()
    even, odd = x[:, 64::2].float(), x[:, 65::2].float()
    return torch.cat((x[:, :64], (even * cos - odd * sin).to(x.dtype), (odd * cos + even * sin).to(x.dtype)), 1)


def pooled(projection, bias, gain, eps):
    """One key per group of tokens. projection [groups, tokens, 256] fp32: values, then gates."""
    value, gate = projection.split(DIM, -1)
    key = (value * torch.softmax(gate + bias, 1)).sum(1)
    return (key * torch.rsqrt(key.square().mean(-1, keepdim=True) + eps) * gain).bfloat16()


def store_keys(cache, code, scale, page, row, live):
    """cache [pages, 64, 132] uint8: a page holds 64 keys of 128 bytes, then their fp32 scales.

    The number of places is fixed by the number of tokens, so some may be unused (live False). They must not change anything, also not page 0:
    vLLM never gives it to a request here, but its memory can belong to the cache of other layers. They write back what is there."""
    flat = cache.as_strided((cache.shape[0], PAGE * (DIM + 4)), (cache.stride(0), 1))
    at = torch.arange(DIM, device=cache.device)
    live = live & (page != 0)
    page, row = torch.where(live, page, 0)[:, None], torch.where(live, row, 0)[:, None]
    for column, new in ((row * DIM + at, code), (PAGE * DIM + row * 4 + at[:4], scale.contiguous().view(torch.uint8).view(-1, 4))):
        flat[page, column] = torch.where(live[:, None], new, flat[page, column])


def read_keys(cache, pages, count):
    """The first `count` keys of a request, from its list of pages: codes and scales."""
    flat = cache.as_strided((cache.shape[0], PAGE * (DIM + 4)), (cache.stride(0), 1)).index_select(0, pages)
    return flat[:, : PAGE * DIM].reshape(-1, DIM)[:count], flat[:, PAGE * DIM :].contiguous().view(torch.float32).view(-1)[:count]


class PickGroups:
    """Stands in for vLLM's top-k stage: the best `count` of each row's first `upper` scores, -1 where there are fewer."""

    def forward(self, scores, upper, _, out, count, width):
        beyond = torch.arange(width, device=scores.device)[None] >= upper[:, None]
        value, index = torch.topk(scores.masked_fill(beyond, float("-inf")), count, dim=-1, sorted=False)
        out.copy_(torch.where(value == float("-inf"), -1, index))


class PickGroupsWriting(PickGroups):
    """The same with vLLM's A100 kernel for small batches. It takes multiples of four: one group too many, so the worst goes."""

    def forward(self, scores, upper, _, out, count, width):
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import decode_topk

        wanted = -(-count // 4) * 4
        best = out.new_full((out.shape[0], wanted), -1)
        decode_topk(scores, upper, best)
        if wanted > count:
            value = scores.gather(1, best.clamp(min=0).long()).masked_fill(best < 0, float("-inf"))
            best = best.gather(1, torch.topk(value, count, dim=-1, sorted=False).indices)
        out.copy_(best)


class AmpereIndexPool(compressed_indexer.FlashCompressedIndexer):
    def __init__(self, *args, **kwargs):
        stock, compressed_indexer.has_deep_gemm = compressed_indexer.has_deep_gemm, lambda: True  # not used here
        try:
            super().__init__(*args, **kwargs)
        finally:
            compressed_indexer.has_deep_gemm = stock
        if self.num_heads != 16:
            raise NotImplementedError("Hy4 Flash on an A100: 16 scoring heads expected")
        self.picks = PickGroups(), PickGroupsWriting()

    def forward(self, hidden_states, q_c, positions, rope=None):
        out = self.topk_indices_buffer[: hidden_states.shape[0]]
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):  # vLLM measures memory with dummy steps: claim what a real one needs
            torch.empty(logits_budget() * 3 // 2, dtype=torch.uint8, device=out.device)
            return out.fill_(-1)
        km, tm = metadata[self.k_cache.prefix], metadata[self.tail_cache.prefix]
        tokens = km.num_actual_tokens
        if tokens == 0 or km.seq_lens.numel() == 0:
            return out.fill_(-1)
        if tokens < out.shape[0]:
            out[tokens:].fill_(-1)
        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        keys = self.token_key_norm(self.token_key_projection(hidden_states)[0]).bfloat16()
        raw, group_positions, owner, group, live, _, logical, upper, lengths, tables, alive = prepare_groups(
            keys, positions, tail, tm.block_table, km.block_table, km.query_start_loc, km.seq_lens, tokens, self.ratio)
        if raw.shape[0]:
            key = pooled(self.key_projection(raw), self.intra_group_ape, self.key_norm.weight, self.eps)
            code, scale = ops().fp8_rotated(rotary(key, frequencies(group_positions, self.rope_parameters)).contiguous(), FLOOR)
            column = (group // PAGE).clamp(0, km.block_table.shape[1] - 1)
            page = km.block_table[owner.long(), column].long()
            store_keys(cache, code, scale, page, group % PAGE, live)
        write_tails(keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens)

        query = self.query_projection(q_c)[0][:tokens].reshape(-1, DIM)
        angle = frequencies(positions[..., :tokens], self.rope_parameters).repeat_interleave(self.num_heads, 0)
        code, scale = ops().fp8_rotated(rotary(query, angle).contiguous(), FLOOR)
        code = code.view(tokens, self.num_heads, DIM)
        weight = self.head_weight_projection(hidden_states)[0][:tokens].float() * (self.num_heads**-0.5 * DIM**-0.5) * scale.view(tokens, -1)

        recorded = get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        longest = self.max_model_len if recorded else km.max_seq_len
        for first, last, request in runs(None if recorded else getattr(km, "starts_cpu", None), tokens):
            span = slice(first, last)
            if request is None:
                self._in_place(cache, code[span], weight[span], lengths[span], tables[span], upper[span], logical[span], alive[span], longest, out[span])
            else:
                count = int(km.lens_cpu[request]) // self.ratio
                self._gathered(cache, km.block_table[request], count, code[span], weight[span], upper[span], logical[span], alive[span], out[span])
        return out

    def _in_place(self, cache, code, weight, lengths, tables, upper, logical, alive, longest, out):
        """Few tokens: every row reads its own keys from the cache. Launch sizes follow from shapes alone, so CUDA graphs can record it."""
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mqa_logits import candidate_mqa_logits

        pages = max(1, -(-longest // (self.ratio * PAGE)))
        every = torch.arange(pages, dtype=torch.int32, device=out.device).expand(code.shape[0], -1).contiguous()  # column c is key c
        step = max(1, logits_budget() // (4 * pages * PAGE))
        for at in range(0, code.shape[0], step):
            s = slice(at, at + step)
            scores, _ = candidate_mqa_logits(code[s], None, cache, weight[s].contiguous(), lengths[s], tables[s], 1, every[s], PAGE)
            select_expand_groups(scores, upper[s], self.group_budget, logical[s], alive[s], self.ratio, out[s], self.picks[1])

    def _gathered(self, cache, table, count, code, weight, upper, logical, alive, out):
        """A piece of a prompt: its request's keys are read once, then multiplied with all queries."""
        if count == 0:
            scores = weight.new_full((code.shape[0], 1), float("-inf"))
            return select_expand_groups(scores, upper, self.group_budget, logical, alive, self.ratio, out, self.picks[0])
        table_of = e4m3_values(cache.device)
        k, k_scale = read_keys(cache, table[: -(-count // PAGE)].long(), count)
        k = table_of[k.int()]
        step = max(1, logits_budget() // 2 // (4 * count + 1280 * self.num_heads))  # as in prompt_topk
        for at in range(0, code.shape[0], step):
            s = slice(at, at + step)
            scores = prompt_scores(table_of[code[s].int()], weight[s], k, k_scale)
            select_expand_groups(scores, upper[s], self.group_budget, logical[s], alive[s], self.ratio, out[s], self.picks[0])


def runs(starts, tokens):
    """Cuts a step into (first token, last token + 1, request): long pieces one by one, neighbouring short ones together with request None."""
    if starts is None:
        return [(0, tokens, None)]
    found, at = [], 0
    for request in range(len(starts) - 1):
        first, last = int(starts[request]), int(starts[request + 1])
        if last - first > FEW:
            if at < first:
                found.append((at, first, None))
            found.append((first, last, request))
            at = last
    if at < tokens:
        found.append((at, tokens, None))
    return found


# ---------------------------------------------------------------- n-gram tables in 8 bits


def lookup_norm(table, scales, hashes, vocab_start, vocab_end, gamma, dtype, out=None):
    """vLLM's kernel for a table in FP8 (E4M3), which Triton cannot read on an A100. Bf16 tables keep that kernel."""
    if table.dtype != torch.float8_e4m3fn or hashes.numel() == 0:
        return stock_lookup_norm(table, scales, hashes, vocab_start, vocab_end, gamma, dtype, out)
    tokens, heads = hashes.shape
    bucket = hashes.reshape(-1).long()
    found = (bucket >= vocab_start) & (bucket < vocab_end)
    row = torch.where(found, bucket - vocab_start, 0)
    x = table.view(torch.uint8).index_select(0, row).view(torch.float8_e4m3fn).float()
    x = x * (scales.index_select(0, row).float() * found)[:, None]
    x = (x * (x.square().mean(1, keepdim=True) + torch.finfo(torch.float32).eps).rsqrt()).view(tokens, heads, -1) * gamma.float()
    x = x.view(tokens, -1).to(dtype)
    return x if out is None else out.copy_(x)


# ---------------------------------------------------------------- what vLLM's classes get instead


class NewerCard:
    """vLLM's attention refuses anything older than Hopper. All parts of it that need one are replaced here."""

    def __init__(self, platform):
        self.platform = platform

    def __getattr__(self, name):
        return getattr(self.platform, name)

    def get_device_capability(self, *args, **kwargs):
        return DeviceCapability(9, 0)


def install():
    if getattr(engram.FlashEmbedding, "_fitq", False):
        return
    stock_load = engram.FlashEmbedding._load_shard

    def adopt(self, parameter, value):
        whole = parameter is self.embedding.weight and self.tp_size == 1 and not self.cpu_offload
        fp8 = value.dtype == torch.float8_e4m3fn  # its row scales come as a tensor of their own; vLLM's code takes those
        if not (whole and (fp8 or value.dtype == torch.bfloat16) and value.is_cuda and tuple(value.shape) == (self.num_embeddings, self.dim)):
            return stock_load(self, parameter, value)
        parameter.data, self.fp8, self._uva_weight, self._uva_scale = value, fp8, None, None
        if fp8 and self.embedding.weight_scale_inv is None:
            self.embedding.weight_scale_inv = nn.Parameter(value.new_empty(0, dtype=torch.bfloat16), requires_grad=False)
            set_weight_attrs(self.embedding.weight_scale_inv, {"weight_loader": self._load_shard})

    engram.FlashEmbedding._load_shard, engram.FlashEmbedding._fitq = adopt, True
    stock_session = HYV4FlashForCausalLM.weight_loading_session

    @contextmanager
    def session(self):
        """vLLM checks at the end that every parameter came from the checkpoint. The FITQ matrices are in place before it starts."""
        with stock_session(self):
            yield
            self._loaded_weights.update(n for n, _ in self.named_parameters() if re.search(r"\.fitq[._]", n))

    HYV4FlashForCausalLM.weight_loading_session = session
    if not is_ampere():
        return
    engram.lookup_norm = lookup_norm
    vllm_ops.ihc_boundary_supported = lambda *_: False  # built without an A100 version; vLLM's Triton kernels do the same in more steps
    attention.current_platform = NewerCard(attention.current_platform)
    attention.FlashSparseBackend = attention.FlashSWABackend = SinkAttentionBackend
    attention.FlashCompressedIndexer = AmpereIndexPool
    build = indexpool_cache.IndexPoolMetadataBuilder.build

    def with_lengths(self, common_prefix_len, common_attn_metadata, fast_build=False):
        """Adds the requests' places in the step, on the CPU. Metadata for recording CUDA graphs is made with replace(), which drops them again."""
        metadata, m = build(self, common_prefix_len, common_attn_metadata, fast_build), common_attn_metadata
        metadata.starts_cpu, metadata.lens_cpu = m.query_start_loc_cpu[: m.num_reqs + 1], m.seq_lens_cpu_upper_bound
        if metadata.lens_cpu is None:
            metadata.starts_cpu = None
        return metadata

    indexpool_cache.IndexPoolMetadataBuilder.build = with_lengths


def check(vllm_config):
    spec = vllm_config.speculative_config
    if spec is not None and spec.method != "dfly":
        raise NotImplementedError("Hy4 Flash on an A100: only its own drafter, --speculative-config '{\"method\": \"dfly\", \"num_speculative_tokens\": 4}'")
    engram_config = vllm_config.engram_config
    if engram_config is None or engram_config.cpu_offload:
        raise ValueError("Hy4 Flash: keep the n-gram tables on the cards, --engram-config '{\"cpu_offload\": false}'")


def prepare(vllm_config):
    check(vllm_config)
    config = vllm_config.model_config.hf_config
    for part in (config, config.get_text_config()):
        part.head_dtype = "model"  # "float32" is only allowed for an unquantized output head. Ours sums in fp32 and stores bf16.


class FitqHYV4FlashForCausalLM(HYV4FlashForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        prepare(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if is_ampere():
            no_dense_workspace(self)


class FitqHYV4FlashVLForConditionalGeneration(HYV4FlashVLForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix=""):
        prepare(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
