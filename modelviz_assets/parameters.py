"""Build the homepage parameter card from the checkpoint's own config."""

from html import escape

from .kv_cache import cache_panel


CORE = (
    ("隐藏维度", "hidden_size d_model n_embd n_embed dim vt_hidden_size audio_embed_dim"),
    ("注意力头数", "num_attention_heads n_head n_heads num_heads vt_num_attention_heads"),
    ("KV 头数", "num_key_value_heads n_head_kv"),
    ("Query 低秩维度", "q_lora_rank"),
    ("KV 低秩维度", "kv_lora_rank"),
    ("每头 Value 维度", "v_head_dim"),
    ("旋转位置编码维度", "rotary_dim"),
    ("残差聚合分块层数", "attn_res_block_size"),
    ("FFN 中间维度", "intermediate_size d_ff ffn_dim hidden_dim n_inner vt_intermediate_size"),
    ("词表大小", "vocab_size"),
    ("位置数（配置）", "max_position_embeddings n_positions max_seq_len"),
    ("序列长度（配置）", "seq_length"),
    ("滑动窗口长度", "sliding_window"),
    ("注意力索引器 Top-k", "index_topk indexer_topk index_top_k indexer_top_k indexer_config.top_k indexer_config.topk"),
    ("索引器候选块 Top-k", "candidate_topk_blocks"),
    ("稀疏注意力 Top-k", "sparse_config.topk"),
    ("稀疏索引 Top-k（块）", "sparse_attention_config.sparse_topk_blocks"),
    ("稀疏索引块大小（token）", "sparse_attention_config.sparse_block_size"),
    ("编码器注意力头数", "encoder_attention_heads"),
    ("解码器注意力头数", "decoder_attention_heads"),
    ("编码器 FFN 维度", "encoder_ffn_dim"),
    ("解码器 FFN 维度", "decoder_ffn_dim"),
    ("路由专家数", "n_routed_experts num_experts num_local_experts moe_num_experts"),
    ("每 token 选用的路由专家", "num_experts_per_tok num_experts_per_token moe_top_k"),
    ("共享专家数", "n_shared_experts num_shared_experts"),
    ("路由专家输入维度", "routed_expert_hidden_size"),
    ("起始稠密 FFN 层数", "first_k_dense_replace"),
    ("专家 FFN 中间维度", "moe_intermediate_size"),
    ("图像尺寸（像素）", "image_size"),
    ("Patch 大小", "patch_size"),
    ("DeepStack 视觉特征层（从 0 开始）", "deepstack_visual_indexes"),
    ("投影维度", "projection_dim"),
    ("检测查询数", "num_queries"),
    ("各阶段层数", "depths"),
    ("Mel 频带数", "num_mel_bins"),
    ("采样率（Hz）", "sampling_rate"),
    ("码本大小", "codebook_size"),
    ("码本数", "num_codebooks"),
)


def config_value(config, path):
    value = config
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def rows(config, prefix=""):
    if any(config.get(k) is not None for k in ("encoder_layers", "decoder_layers", "num_decoder_layers")) or config.get("is_encoder_decoder"):
        layers = (("编码器层数", "encoder_layers num_layers"), ("解码器层数", "decoder_layers num_decoder_layers"))
    else:
        layers = (("层数", "num_hidden_layers n_layer n_layers num_layers depth vt_num_hidden_layers"),)
    items = []
    for label, aliases in (*layers, *CORE):
        for key in aliases.split():
            value = config_value(config, key)
            if type(value) is int and (value > 0 or (value == 0 and key in ("n_shared_experts", "num_shared_experts", "first_k_dense_replace"))):
                formatted = f"{value:,}"
            elif isinstance(value, list) and 0 < len(value) <= 16 and all(type(v) is int and v >= (0 if key == "deepstack_visual_indexes" else 1) for v in value):
                formatted = " / ".join(f"{v:,}" for v in value)
            else:
                continue
            items.append((label, formatted, prefix + key))
            break
    if config.get("model_type") == "step3p5" and config_value(config, "attention_other_setting.attention_type") == "sliding_attention":
        for label, key in (("滑窗注意力头数", "attention_other_setting.num_attention_heads"),
                           ("滑窗 KV 头数", "attention_other_setting.num_attention_groups")):
            value = config_value(config, key)
            if type(value) is int and value > 0:
                items.append((label, f"{value:,}", prefix + key))
    if config.get("model_type") in ("qwen4_exp", "qwen4_exp_text"):
        # QSA applies top-k to complete compressed blocks, with a token-denominated budget.
        budget, ratio = config.get("indexer_budget"), config.get("indexer_compress_ratio")
        if type(budget) is int and type(ratio) is int and budget > 0 and ratio > 0 and budget % ratio == 0:
            items.append(("索引器 Top-k（压缩块）", f"{budget // ratio:,}",
                          f"{prefix}indexer_budget / {prefix}indexer_compress_ratio"))
            items.append(("索引器预算（token）", f"{budget:,}", prefix + "indexer_budget"))
    return items


def grid(items):
    cells = "".join(
        f'<div title="{escape(path, quote=True)}"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'
        for label, value, path in items
    )
    return f'<dl class="param-grid">{cells}</dl>'


def parameter_panel(config):
    groups = []
    text_key = next((k for k in ("text_config", "language_config", "llm_config") if isinstance(config.get(k), dict)), None)
    if text_key:
        groups.append(("文本主干", rows(config[text_key], text_key + ".")))
        # Some composite configs repeat their text settings at the top level.
        # Keep genuinely distinct model-wide settings, e.g. a contrastive projection.
        root_items = [item for item in rows(config) if config_value(config[text_key], item[2]) is None]
        if root_items:
            groups.append(("整模", root_items))
    else:
        label = "文本主干" if "vision_config" in config and "vocab_size" in config else "模型"
        groups.append((label, rows(config)))
    for key, label in (("decoder", "解码器"), ("text_encoder", "文本编码器"), ("vision_config", "视觉编码器"),
                       ("backbone_config", "骨干网络"), ("audio_config", "音频编码器"), ("audio_encoder", "音频编码器")):
        if isinstance(config.get(key), dict):
            part = config[key]
            if key == "text_encoder":
                # Only the encoder half of an encoder-decoder config is instantiated here.
                items = [item for item in rows(part, key + ".") if not item[0].startswith("解码器")]
            else:
                items = rows(part, key + ".")
            groups.append((label, items))
    groups = [(label, items) for label, items in groups if items]
    if not groups:
        metadata = [("模型类型", config.get("model_type"), "model_type"),
                    ("配置精度", config.get("dtype") or config.get("torch_dtype"), "dtype" if config.get("dtype") else "torch_dtype")]
        groups = [("模型", [item for item in metadata if isinstance(item[1], str)])]
        note = '<p>配置中未找到可展示的结构维度。</p>'
    else:
        note = ""
    label, items = groups[0]
    subtitle = f"<span>{label}</span>" if label != "模型" else ""
    content = f'<header><h2>关键参数</h2>{subtitle}</header>{grid(items)}{note}'
    for label, items in groups[1:]:
        content += f'<details><summary>{label}</summary>{grid(items)}</details>'
    return f'<section id="modelParameters" class="parameter-card" aria-label="关键参数">{content}{cache_panel(config)}</section>'
