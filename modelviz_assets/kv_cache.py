"""Logical, unsharded decoder cache for one sequence with 16-bit KV and typed auxiliary states."""
from collections import Counter
from html import escape
from math import prod

STANDARD = set("llama mistral qwen2 qwen2_5_vl qwen3 qwen3_next qwen3_moe qwen3_vl_text qwen3_5_text qwen3_5_moe_text gpt2 opt gpt_neox bloom granite gemma2 gpt_oss phi3 minimax_m2 minimax_m3_vl smollm3 glm4_moe nemotron exaone glm_ocr_text hy_v3 musicgen_decoder blip_text_model".split())
ENCODERS = set("bert gte xlm-roberta esm distilbert roberta dinov2 depth_anything owlv2 siglip siglip2 vit modernbert grounding-dino wav2vec2 clap deberta-v2 table-transformer wavlm audio-spectrogram-transformer clip nomic_bert mpnet".split())
DELTA_NET = {"qwen3_next", "qwen3_5_text", "qwen3_5_moe_text", "qwen4_exp_text"}


def delta_layers(t):
    n = t["num_hidden_layers"]
    types = t.get("layer_types")
    if types is None:
        interval = t.get("full_attention_interval", 4)
        if type(interval) is not int or interval < 1:
            raise ValueError("无效的全注意力层间隔")
        types = ["full_attention" if (i+1) % interval == 0 else "linear_attention" for i in range(n)]
    if len(types) != n or set(types) - {"linear_attention", "full_attention", "indexed_attention"}:
        raise ValueError("未知的混合注意力层")
    return types


def nemotron_layers(t):
    layers = t.get("layers_block_type")
    if layers is None:
        mapping = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}
        layers = [mapping[c] for c in t["hybrid_override_pattern"]]
    aliases = {"linear_attention": "mamba", "full_attention": "attention"}
    layers = [aliases.get(v, v) for v in layers]
    if not layers or set(layers) - {"attention", "mamba", "moe", "mlp"}:
        raise ValueError("未知的 Nemotron 混合层")
    return layers


def cache_terms(config):
    """Return (caption, layers, elements per position, group size, window) rows."""
    family = config.get("model_type")
    t = config.get("text_config") or config.get("llm_config") or (config.get("decoder") if family=="musicgen" else None) or config
    kind = t.get("model_type")
    architectures = config.get("architectures") or []
    discriminative = any(a.endswith("ForSequenceClassification") or a in ("T5EncoderModel", "XLMRobertaModel") for a in architectures)
    image_backbone = not family and "pretrained_cfg" in config and "architecture" in config and "num_classes" in config
    if discriminative or image_backbone or (family in ENCODERS and not t.get("is_decoder")):
        return [], "此编码或判别模型的常规前向无需逐 token 自回归 KV cache。"
    if set(architectures).intersection({"DFlash2DraftModel", "Qwen3DSparkModel"}):
        return [], "此推测解码草稿模型的缓存取决于目标模型及草稿解码方式，尚未核实其独立占用。"
    n = t.get("num_hidden_layers") or t.get("n_layer") or t.get("num_layers")
    terms = []

    def add(label, layers, width, ratio=1, window=0):
        if any(type(i) is not int for i in (layers,width,ratio,window)) or layers<0 or min(width,ratio)<1 or window<0:
            raise ValueError("无效的缓存维度")
        if layers:
            terms.append((label, layers, width, ratio, window))

    note = ""
    if family=="moondream1" and "HfMoondream" in config.get("architectures",[]):
        text=config["config"].get("text",{})
        width=text.get("dim",2048)//text.get("n_heads",32)
        add("文本 K + V",text.get("n_layers",24),2*text.get("n_kv_heads",32)*width)
        note="缺省字段采用 moondream2 的 TextConfig（5d6c926）。S 包括已缓存的视觉前缀。"
    elif family in ("unlimited_ocr","deepseek_vl_v2") and t.get("use_mla") is False:
        width=t["hidden_size"]//t["num_attention_heads"]
        add("文本 MHA · K + V",n,2*t["num_key_value_heads"]*width)
        note="S 表示实际保留的 KV 位置数，包括视觉前缀。输入位置被丢弃时，请使用保留长度。"
    elif family=="gpt_neo":
        add("全长 K + V",n,2*t["hidden_size"])
        note="按保留完整历史的动态缓存计算；局部注意力掩码限制读取范围。"
    elif family=="minicpm_sala":
        mixers=t["mixer_types"]
        if len(mixers)!=n or set(mixers)-{"minicpm4","lightning-attn"}:
            raise ValueError()
        add("稀疏层主 K + V（仅主缓存）",mixers.count("minicpm4"),2*t["num_key_value_heads"]*t["head_dim"])
        note="CUDA 稀疏后端另外保留压缩索引键和分组余量，其大小取决于实际后端与输入。"
    elif kind=="qwen4_exp_text":
        indexed=sum(v in ("indexed_attention","full_attention") for v in delta_layers(t))
        add("QSA 主 K + V",indexed,2*t["num_key_value_heads"]*t["head_dim"])
        add("QSA 原始索引键",indexed,t["indexer_kv_heads"]*t["indexer_head_dim"])
        note="索引器保存原始键，各层共用一份三轴位置编号。"
    elif family in ("deepseek_v4", "deepseek_v41"):
        ratios = t["compress_ratios"][:n]
        if len(ratios) != n:
            raise ValueError()
        add("各层滑窗共享 KV 向量", n, t["head_dim"], window=t["sliding_window"])
        owners = t["kv_source_layer_ids"] if family == "deepseek_v41" else [i for i,r in enumerate(ratios) if r]
        keys = set(t["index_source_layer_ids"]).intersection(owners) if family == "deepseek_v41" else [i for i in owners if ratios[i] == 4]
        for label, ids, width in (("压缩 KV", owners, t["head_dim"]), ("索引键", keys, t["index_head_dim"])):
            for r,count in sorted(Counter(ratios[i] for i in ids).items()):
                add(label,count,width,r)
        note = "按官方推理实现统计滑窗、完整压缩组、独立索引键和压缩器跨步保留的状态。跨层复用只计一次。"
    elif family in ("glm5_next","glm_moe_dsa","deepseek_v32","deepseek_v3","glm4_moe_lite","kimi_linear","kimi_k3","kimi_k2"):
        ids = list(range(n))
        if family in ("kimi_k3","kimi_linear"):
            ids = [i-1 for i in t["linear_attn_config"]["full_attn_layers"]]
        elif family == "glm5_next":
            ids = [i for i in ids if t["layer_types"][i]=="deepseek_sparse_attention"]
        if family == "kimi_k3":
            width = t["qk_nope_head_dim"] + t["qk_rope_head_dim"] + t["v_head_dim"]
            add(f"展开的 K + V（{t['num_attention_heads']} 头 × {width} 维）",len(ids),t["num_attention_heads"]*width)
            note = "按模型仓库 modeling_kimi_linear.py 写入展开 K/V 的路径估算。采用潜向量缓存的推理引擎占用会不同。"
        else:
            rank, rope = t["kv_lora_rank"], t["qk_rope_head_dim"]
            add(f"MLA 潜向量 + 位置分量（{rank} + {rope}）",len(ids),rank+rope)
            note = "按 MLA 压缩缓存布局估算。"
        if family in ("glm5_next","glm_moe_dsa","deepseek_v32"):
            if family == "deepseek_v32":
                num = n
            else:
                modes = t.get("indexer_types")
                if modes is None and family == "glm_moe_dsa":
                    from transformers import AutoConfig
                    modes = AutoConfig.for_model(family, **{k:v for k,v in t.items() if k!="model_type"}).indexer_types
                if len(modes) != n or set(modes) - {"full", "shared", "none"}:
                    raise ValueError("未知的索引器层类型")
                num = sum(modes[i]=="full" for i in ids)
            dim = t["index_head_dim"]
            if family=="glm5_next":
                add(f"索引键 + 池化门 + 有效位（{dim} + {dim} + 1）",num,2*dim+1)
            else:
                add("独立索引键",num,dim)
    elif kind in ("gemma4_text","gemma4_unified_text") or (kind is None and family in ("gemma4","gemma4_unified")):
        from transformers import AutoConfig
        kind = kind or family+"_text"
        cfg=AutoConfig.for_model(kind,**{k:v for k,v in t.items() if k!="model_type"})
        layouts=Counter()
        for i,mode in enumerate(cfg.kv_sharing_modes):
            if mode=="reuse":
                continue
            layer=cfg.per_layer_config[i]
            window=cfg.sliding_window-1 if cfg.layer_types[i]=="sliding_attention" else 0
            layouts[(layer.num_key_value_heads,layer.head_dim,window)]+=1
        for (heads,dim,window),count in layouts.items():
            add(f"K + V（2 × {heads} 个 KV 头 × {dim} 维）",count,2*heads*dim,window=window)
        note="按 Transformers 的动态滑窗缓存统计，解码后最多保留窗口长度减一的位置，复用其他层的 KV 只计一次。"
    elif family=="nemotron_h":
        layers=nemotron_layers(t)
        add("自注意力 K + V",layers.count("attention"),2*t["num_key_value_heads"]*t["head_dim"])
    elif kind in STANDARD or family in ("minimax_m3_vl","minimax_m2"):
        heads = t.get("num_attention_heads") or t.get("n_head")
        kv = t.get("num_key_value_heads",heads)
        dim = t.get("head_dim") or ((t.get("hidden_size") or t.get("n_embd") or t.get("n_embed"))//heads)
        types = t.get("layer_types")
        window = t.get("sliding_window")
        if types is None:
            if kind in DELTA_NET:
                types=delta_layers(t)
            elif kind in ("gemma2","gpt_oss"):
                types=["sliding_attention" if i%2==0 else "full_attention" for i in range(n)]
            elif kind in ("qwen2","qwen2_5_vl","qwen3","qwen3_moe") and t.get("use_sliding_window"):
                types=["sliding_attention" if i>=t["max_window_layers"] else "full_attention" for i in range(n)]
            else:
                sliding = window and kind in ("mistral","phi3")
                types=["sliding_attention" if sliding else "full_attention"]*n
        if len(types)!=n or set(types)-{"linear_attention","full_attention","sliding_attention","minimax_m3_sparse"}:
            raise ValueError()
        if "linear_attention" in types and kind not in DELTA_NET:
            raise ValueError("尚未核实此线性注意力的跨步状态")
        for name,count in Counter(types).items():
            if name!="linear_attention":
                add(f"{'滑窗' if name=='sliding_attention' else '自注意力'} K + V（2 × {kv} 个 KV 头 × {dim} 维）",
                    count,2*kv*dim,window=window-1 if name=="sliding_attention" else 0)
        if "sliding_attention" in types:
            note="按 Transformers 动态滑窗缓存统计，解码后最多保留窗口长度减一的位置。"
        if family=="minimax_m3_vl":
            sparse=t["sparse_attention_config"]
            add("块稀疏注意力的索引键",sum(sparse["sparse_attention_freq"]),sparse["sparse_index_dim"])
    elif family in ("bart","whisper","t5","florence2"):
        heads=t.get("decoder_attention_heads") or t["num_heads"]
        dim=t.get("d_kv") or t["d_model"]//heads
        add("解码器自注意力 K + V",t.get("decoder_layers") or t.get("num_decoder_layers") or n,2*heads*dim)
    else:
        raise ValueError()
    return terms,note


def kda_states(config):
    """Persistent tensors of a single sequence in the ordinary Transformers decode cache."""
    text = config.get("text_config", config)
    linear = text.get("linear_attn_config", {})
    n = text["num_hidden_layers"]
    if config["model_type"] in ("kimi_linear", "kimi_k3"):
        kda, full = linear["kda_layers"], linear["full_attn_layers"]
        if sorted(kda + full) != list(range(1, n + 1)):
            raise ValueError("Kimi 的注意力层编号不完整")
        layers = len(kda)
    else:
        schedule = text["layer_types"]
        if len(schedule) != n or set(schedule) - {"linear_attention", "deepseek_sparse_attention"}:
            raise ValueError("未知的解码层类型")
        layers = schedule.count("linear_attention")
    if not layers:
        return []
    heads = linear.get("num_heads", text.get("linear_num_heads", 64))
    dim = linear.get("head_dim", text.get("linear_head_dim", 128))
    kernel = linear.get("short_conv_kernel_size", text.get("linear_conv_kernel_dim", 4))
    if any(type(v) is not int or v < 1 for v in (heads, dim, kernel)):
        raise ValueError("无效的 KDA 状态维度")
    return [
        (f"KDA 循环状态（FP32）· {layers} 层 × {heads} 头 × {dim} × {dim} × 4 字节",
         layers * heads * dim * dim * 4),
        (f"KDA 短卷积历史（BF16 / FP16）· {layers} 层 × 3 路 Q/K/V × {heads} 头 × {dim} 维 × {kernel} 位置 × 2 字节",
         layers * 3 * heads * dim * kernel * 2),
    ]


def glm_kda_states(config):
    return kda_states(config) if config.get("model_type") == "glm5_next" else []


def fixed_states(config):
    """Resident per-sequence tensors after prefill, in the reference decode path."""
    family = config.get("model_type")
    t = config.get("text_config") or config
    kind = t.get("model_type")
    architectures = config.get("architectures") or []
    if any(a.endswith("ForSequenceClassification") or a in ("DFlash2DraftModel", "Qwen3DSparkModel") for a in architectures):
        return []
    if family in ("glm5_next", "kimi_k3", "kimi_linear"):
        return kda_states(config)
    rows = []

    def add(label, layers, dims, dtype):
        if not layers:
            return
        if any(type(v) is not int or v < 1 for v in (layers, *dims)):
            raise ValueError("无效的解码状态形状")
        width = {"FP32": 4, "BF16 / FP16": 2, "INT64": 8}[dtype]
        shape = " × ".join(map(str, dims))
        rows.append((f"{label}（{dtype}）· {layers} 层 × {shape} × {width} 字节", layers * prod(dims) * width))

    if kind in DELTA_NET:
        layers = delta_layers(t).count("linear_attention")
        hk, dk = t["linear_num_key_heads"], t["linear_key_head_dim"]
        hv, dv = t["linear_num_value_heads"], t["linear_value_head_dim"]
        add("Gated DeltaNet 循环矩阵（值头 × 键维 × 值维）", layers, (hv, dk, dv), "FP32")
        add("Q/K/V 短卷积历史（通道 × 核宽）", layers, (2*hk*dk + hv*dv, t["linear_conv_kernel_dim"]), "BF16 / FP16")
        if kind == "qwen4_exp_text" and t.get("ple_layer_ids"):
            count, gram = len(t["ple_layer_ids"]), t["ngram_size"]
            add("PLE 历史 token ID", count, (gram-1,), "INT64")
            add("PLE 膨胀卷积历史", count, (t["hc_count"]*t["hidden_size"], (t["ple_conv_kernel_size"]-1)*gram), "BF16 / FP16")
    elif family == "nemotron_h":
        layers = nemotron_layers(t).count("mamba")
        heads, dim, state = t["mamba_num_heads"], t["mamba_head_dim"], t["ssm_state_size"]
        add("Mamba SSM 状态（头 × 头维 × 状态维）", layers, (heads, dim, state), "FP32")
        add("Mamba 短卷积历史", layers, (heads*dim + 2*t["n_groups"]*state, t["conv_kernel"]), "BF16 / FP16")
    elif family == "minicpm_sala":
        dim = t["head_dim"]
        add("Lightning Attention 循环矩阵", t["mixer_types"].count("lightning-attn"), (t["num_attention_heads"], dim, dim), "FP32")
    elif family in ("deepseek_v4", "deepseek_v41"):
        ratios = t["compress_ratios"][:t["num_hidden_layers"]]
        owners = t["kv_source_layer_ids"] if family == "deepseek_v41" else range(len(ratios))
        for ratio, count in sorted(Counter(ratios[i] for i in owners if ratios[i] > 1).items()):
            overlap = 2 if family == "deepseek_v4" and ratio == 4 else 1
            # Both the latent and its pooling score persist through the next decode call.
            add(f"{ratio}:1 KV 压缩器 · 值与池化分数", count, (2, overlap*ratio, overlap*t["head_dim"]), "FP32")
            if overlap == 2:
                add("4:1 独立索引压缩器 · 值与池化分数", count, (2, overlap*ratio, overlap*t["index_head_dim"]), "FP32")
    return rows


def glm_backend_comparison(t):
    """Source-level comparison. Page padding and allocated block counts come from the running engine."""
    vllm = "https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be"
    ascend = "https://github.com/vllm-project/vllm-ascend/blob/f87fcb1c0071ce9ebba0651693a9a700439a0fa2"
    parts = [
        '<details><summary>与 vLLM、vLLM-Ascend 的实现对照</summary>',
        '<p>上方计算器使用 Transformers 缓存布局。下列示例分项计算后端张量的有效数据量。</p>',
    ]
    linear = t.get("linear_attn_config") or {}
    heads, dim, kernel = (linear.get(k) for k in ("num_heads", "head_dim", "short_conv_kernel_size"))
    layers = t.get("layer_types", []).count("linear_attention")
    if layers and all(type(v) is int and v > 0 for v in (heads, dim, kernel)) and heads % 8 == 0:
        local = heads // 8
        size = layers * (local*dim*dim*4 + 3*local*dim*(kernel-1)*2)
        parts.append(f'<p><b>vLLM KDA</b>　示例取 TP=8、PP=1、无推测解码，每层一个状态槽。'
                     f'每个 rank 有 {local} 个头，{layers} 层合计 {size:,} 字节。'
                     f'每层循环矩阵为 {local} × {dim} × {dim} × 4 字节，'
                     f'Q/K/V 卷积历史为 3 × {local} × {dim} × {kernel-1} × 2 字节。'
                     '开启推测解码时，卷积历史宽度为核宽 − 1 + 草稿 token 数。</p>')
    pool, width = t.get("index_kpool"), t.get("index_head_dim")
    if all(type(v) is int and v > 0 for v in (pool, width)):
        parts.append(f'<p><b>Ascend KeyPool</b>　BF16 路径每 {pool} 个 token 生成一个 {width} 维索引键。'
                     f'每层每个完整池 {width*2} 字节，池满时才增加。未满池的 K 和 gate 另存于 FP32 环形缓冲。'
                     'FP8、INT8 路径还需计入缩放系数。</p>')
    parts.append('<p><b>Ascend 缓存池</b>　MLA 主缓存与压缩索引共享调度块编号。'
                 '分配器分别对齐 MLA/KDA 大页和索引/尾部小页。'
                 '每块字节数 = 大页槽数 × 大页字节数 + 小页槽数 × 小页字节数 + 草稿层开销。'
                 '引擎缓存池还取决于各 rank 实际分配的块数。</p>'
                 f'<p><a href="{vllm}/vllm/model_executor/layers/mamba/mamba_utils.py">vLLM 状态形状</a> · '
                 f'<a href="{ascend}/vllm_ascend/models/glm5next/attention.py">Ascend 索引与尾部缓存</a> · '
                 f'<a href="{ascend}/vllm_ascend/models/glm5next/cache_config.py">Ascend 分页布局</a></p></details>')
    return "".join(parts)


def cache_panel(config):
    title='<h3>每 token 的 KV cache</h3>'
    try:
        terms,note=cache_terms(config)
        states=fixed_states(config)
    except (KeyError,TypeError,ValueError,IndexError,ZeroDivisionError,AttributeError):
        return '<div class="kv-cache">'+title+'<p>当前配置尚不能确定缓存布局。计算方法为逐层累加持久缓存张量的元素数 × 每元素字节数，再除以序列长度。</p></div>'
    if not terms and not states:
        return '<div class="kv-cache">'+title+'<p>'+escape(note)+'</p></div>'
    t=config.get("text_config") or config
    decoder=config.get("decoder") or config.get("llm_config") or t
    limit=decoder.get("max_target_positions") or decoder.get("max_position_embeddings") or decoder.get("n_positions")
    if config.get("model_type")=="moondream1":
        limit=config["config"].get("text",{}).get("max_context",2048)
    length=min(4096,limit) if type(limit) is int and limit>0 else 4096
    total=0
    growth=0
    lines=[]
    encoder_input=""
    if config.get("model_type")=="deepseek_v41" and t.get("engram_layer_ids"):
        total+=length*8
        growth+=8
        lines.append('<li data-factor="8" data-ratio="1" data-window="0">Engram 各层共用的历史 token ID（INT64）· S × 8 字节</li>')
    if t.get("model_type")=="qwen4_exp_text" and terms:
        total+=length*24
        growth+=24
        lines.append('<li data-factor="24" data-ratio="1" data-window="0">QSA 共用三轴位置编号（INT64）· 3 × S × 8 字节</li>')
    if config.get("model_type") in ("bart", "whisper", "t5", "florence2", "musicgen", "blip"):
        # Each of these decoders projects encoder positions with the same KV width as self-attention.
        _, layers, width, _, _ = terms[0]
        factor = layers*width*2
        lines.append(f'<li data-encoder="{factor}">交叉注意力 K + V · {layers} 层 × {width:,} 元素 × E × 2 字节</li>')
        encoder_input='<label>编码端位置数 E（0 表示仅看解码器自注意力） <input type="number" min="0" max="2147483647" step="1" value="0" aria-label="编码端位置数"></label>'
    for label,layers,width,ratio,window in terms:
        count=min(length,window) if window else length//ratio
        total+=layers*width*count*2
        following=min(length+1,window) if window else (length+1)//ratio
        growth+=layers*width*(following-count)*2
        pos=f"min(S, {window})" if window else f"⌊S/{ratio}⌋" if ratio!=1 else "S"
        lines.append(f'<li data-factor="{layers*width*2}" data-ratio="{ratio}" data-window="{window}">{escape(label)} · {layers} 层 × {width:,} 元素 × {pos} × 2 字节</li>')
    unit=lambda size:f"{size:,.2f} 字节/token（{size/1024:,.2f} KiB/token）"
    scope="主 K/V 与 Lightning 状态，CUDA 稀疏索引另计" if config.get("model_type")=="minicpm_sala" else "逻辑缓存有效载荷"
    comparison=""
    if config.get("model_type")=="glm5_next":
        scope="Transformers 参考实现 · 未分片张量有效载荷"
        comparison=glm_backend_comparison(t)
    precision="BF16 / FP16"
    summary=""
    counted="仅计算 KV 与列出的索引缓存。"
    if states:
        fixed=sum(size for _,size in states)
        total+=fixed
        precision+="（固定状态精度见公式）"
        name="KDA 固定状态" if config.get("model_type") in ("glm5_next","kimi_linear","kimi_k3") else "跨步固定状态"
        summary=f'<p>{name} <strong>{fixed/2**20:,.3f} MiB/序列</strong>，每 token 分摊 {fixed:,} ÷ S 字节。</p>'
        counted="固定状态每条序列计一次。"
        for label,size in states:
            # One resident copy at every supported S >= 1, with zero incremental growth.
            lines.append(f'<li data-factor="{size}" data-ratio="1" data-window="1">{label} = {size:,} 字节/序列</li>')
    return ('<div class="kv-cache">'+title+f'<p>单序列 · 全部文本主干层 · {precision} · {scope}</p>'+summary
            +f'<label>上下文 S（token） <input type="number" min="1" max="{limit if type(limit) is int and limit>0 else 2147483647}" step="1" value="{length}" aria-label="KV cache 上下文长度"></label>'
            +encoder_input+f'<p><strong>平均 <output>{unit(total/length)}</output></strong></p>'
            +f'<p>序列从 S 到 S+1 的逻辑增量 <output>{growth:,} 字节</output></p>'
            +'<details><summary>计算方式</summary><p>平均占用 = 以下各项字节数之和 ÷ S。滑窗达到上限后循环使用，压缩项按完整组数计。</p><ul>'
            +''.join(lines)+'</ul><p>'+escape(note)+' '+counted+'分配器预留、页对齐和临时张量另计。</p></details>'+comparison
            +"""<script>(()=>{const card=document.currentScript.parentElement,[input,encoder]=card.querySelectorAll('input'),[out,delta]=card.querySelectorAll('output');
card.oninput=()=>{const s=input.valueAsNumber;if(!input.validity.valid||!Number.isSafeInteger(s)||s<1||
(encoder&&(!encoder.validity.valid||!Number.isSafeInteger(encoder.valueAsNumber)))){out.textContent='请输入范围内的整数';delta.textContent='—';return}
let bytes=0,growth=0;for(const row of card.querySelectorAll('li')){if(row.dataset.encoder){bytes+=Number(row.dataset.encoder)*encoder.valueAsNumber;continue}const {factor,window,ratio}=row.dataset;
const positions=n=>Number(window)?Math.min(n,Number(window)):Math.floor(n/Number(ratio));
bytes+=Number(factor)*positions(s);growth+=Number(factor)*(positions(s+1)-positions(s))}
const avg=bytes/s,fmt=n=>n.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
out.textContent=fmt(avg)+' 字节/token（'+fmt(avg/1024)+' KiB/token）';delta.textContent=growth.toLocaleString('en-US')+' 字节'}})()</script></div>""")
