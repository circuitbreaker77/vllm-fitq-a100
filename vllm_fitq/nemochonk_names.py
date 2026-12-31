"""NemoChonk (Mistral 5) files with the names of the Hugging Face version of the model. Everything else in the plugin, and vLLM's own mapping, expects
the names of Mistral's original checkpoint, so the records are renamed when the file is opened."""
import re

RULES = [(re.compile(old), new) for old, new in (
    # what both the decoder layers and the drafter's layer consist of
    (r"\.ffn\.experts\.(\d+)\.w1(\.weight)?$", r".experts.\1.gate_up"),  # no gate: only the first matrix
    (r"\.ffn\.experts\.(\d+)\.w2(\.weight)?$", r".experts.\1.down"),
    (r"\.ffn\.shared_(w[12])\.", r".shared_experts.\1."),
    (r"\.ffn\.(w[12])\.", r".ffn.ffn.\1."),
    (r"\.ffn\.(gate\.|router_biases|routed_expert_|shortcut_moe_)", r".\1"),
    (r"\.writer\.retention_logit$", ".writer.discount.retention_logit"),
    (r"\.mixer\.(A_log|dt_bias)$", r".attention.decay.\1"),
    (r"\.mixer\.(beta|decay)_proj\.", r".attention.w_\1."),
    (r"\.mixer\.indexer_", ".attention.indexer."),
    (r"\.mixer\.([qkvo])_proj\.", r".attention.w\1."),
    (r"\.mixer\.o_gate_proj\.", ".attention.wo_gate."),
    (r"\.mixer\.", ".attention."),
    (r"^model\.language_model\.embed_tokens\.", "tok_embeddings."),
    (r"^lm_head\.", "output."),
    (r"^model\.language_model\.", ""),
    (r"^mtp\.fc\.", "mtp_linear."),
    (r"^mtp\.pre_fc_norm_embedding\.", "mtp_norm_e."),
    (r"^mtp\.pre_fc_norm_hidden\.", "mtp_norm_h."),
    (r"^mtp\.(norm|layers)\.", r"mtp_\1."),
    # images
    (r"^model\.vision_tower\.layers\.(\d+)\.attention\.([qkvo])_proj\.", r"vision_encoder.transformer.layers.\1.attention.w\2."),
    (r"^model\.vision_tower\.layers\.", "vision_encoder.transformer.layers."),
    (r"^model\.vision_tower\.", "vision_encoder."),
    (r"^model\.multi_modal_projector\.patch_merger\.", "patch_merger.merging_layer."),
    (r"^model\.multi_modal_projector\.pre_mm_projector_norm\.", "pre_mm_projector_norm."),
    (r"^model\.multi_modal_projector\.", "vision_language_adapter."),
)]


def original(name: str, matrix: bool) -> str:
    """`matrix`: a FITQ matrix, stored without the ending `.weight`."""
    if matrix and not name.endswith(".weight"):
        name += ".weight"
    for old, new in RULES:
        name = old.sub(new, name)
    return name


def to_original(tensors: dict, names: dict) -> dict:
    found = {}
    for name, rec in tensors.items():
        if rec["kind"] == "signs":
            found[name] = rec
            continue
        new = original(name, rec["kind"] in ("packed", "plain8"))
        if rec.get("role") == "projector":
            rec["role"] = "vision"
        if name.endswith(".mixer.conv1d.weight"):  # one tensor for queries, keys and values, one after the other
            (rows, _, width), (at, size) = rec["shape"], rec["parts"]["data"]
            for part in "qkv":
                n = tensors[name.replace("conv1d.weight", f"{part}_proj")]["shape"][0]
                bytes_ = size // rows * n
                found[new.replace("conv1d", f"{part}_conv1d")] = {**rec, "shape": [n, width], "parts": {"data": (at, bytes_)}}
                at += bytes_
            if at != sum(rec["parts"]["data"]):
                raise ValueError(f"{name}: {rows} rows do not belong to its queries, keys and values")
            continue
        if new in found:
            raise ValueError(f"two records for {new}")
        found[new] = rec
    names.update(layers="layers.", experts="experts", embedding="tok_embeddings.weight", head="output.weight")
    return found
