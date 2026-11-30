"""Logical, unsharded text-decoder cache payloads. One sequence, two bytes per element."""
from collections import Counter
from html import escape

STANDARD = set("llama mistral qwen2 qwen2_5_vl qwen3 qwen3_next qwen3_moe qwen3_vl_text qwen3_5_text qwen3_5_moe_text gpt2 opt gpt_neox bloom granite gemma2 gpt_oss phi3 minimax_m2 minimax_m3_vl smollm3 glm4_moe nemotron exaone glm_ocr_text hy_v3 musicgen_decoder blip_text_model".split())
ENCODERS = set("bert gte xlm-roberta esm distilbert roberta dinov2 depth_anything owlv2 siglip siglip2 vit modernbert grounding-dino wav2vec2 clap deberta-v2 table-transformer wavlm audio-spectrogram-transformer clip nomic_bert mpnet".split())


def cache_terms(config):
    """Return (caption, layers, elements per position, group size, window) rows."""
    family = config.get("model_type")
    t = config.get("text_config") or config.get("llm_config") or (config.get("decoder") if family=="musicgen" else None) or config
    kind = t.get("model_type")
    if family in ENCODERS and not t.get("is_decoder"):
        return [], "此编码或判别模型的常规前向无需逐 token 自回归 KV cache。"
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
        note="仅统计主 K/V。额外的压缩索引键、分组余量与 Lightning Attention 状态占用另计。"
    elif kind=="qwen4_exp_text":
        indexed=sum(v in ("indexed_attention","full_attention") for v in t["layer_types"])
        add("QSA 主 K + V",indexed,2*t["num_key_value_heads"]*t["head_dim"])
        add("QSA 原始索引键",indexed,t["indexer_kv_heads"]*t["indexer_head_dim"])
        note="索引器先保存原始键，再按块选择。位置编号与线性注意力的固定状态另计。"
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
        note = "按官方推理实现的窗口、完整压缩组和独立索引键缓存计算。跨层复用只计一次。压缩器工作状态另计。"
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
            num = n if family=="deepseek_v32" else sum(t["indexer_types"][i]=="full" for i in ids)
            dim = t["index_head_dim"]
            if family=="glm5_next":
                add(f"索引键 + 池化门 + 有效位（{dim} + {dim} + 1）",num,2*dim+1)
            else:
                add("独立索引键",num,dim)
        if len(ids)<n and family!="glm5_next":
            note += f" {n-len(ids)} 层 KDA 的循环和卷积状态为每条序列的固定开销，单独于逐 token KV。"
    elif kind in ("gemma4_text","gemma4_unified_text"):
        from transformers import AutoConfig
        cfg=AutoConfig.for_model(kind,**{k:v for k,v in t.items() if k!="model_type"})
        layouts=Counter()
        for i,mode in enumerate(cfg.kv_sharing_modes):
            if mode=="reuse":
                continue
            layer=cfg.per_layer_config[i]
            window=cfg.sliding_window if cfg.layer_types[i]=="sliding_attention" and mode!="store" else 0
            layouts[(layer.num_key_value_heads,layer.head_dim,window)]+=1
        for (heads,dim,window),count in layouts.items():
            add(f"K + V（2 × {heads} 个 KV 头 × {dim} 维）",count,2*heads*dim,window=window)
        note="使用本地 Transformers 解析的逐层 KV 头数、头维度及共享策略。"
    elif family=="nemotron_h":
        layers=t["layers_block_type"]
        if len(layers)!=n or set(layers)-{"attention","mamba","moe","mlp"}:
            raise ValueError()
        add("自注意力 K + V",layers.count("attention"),2*t["num_key_value_heads"]*t["head_dim"])
        note="Mamba 的固定状态单独于 KV 缓存。"
    elif kind in STANDARD or family in ("minimax_m3_vl","minimax_m2"):
        heads = t.get("num_attention_heads") or t.get("n_head")
        kv = t.get("num_key_value_heads",heads)
        dim = t.get("head_dim") or ((t.get("hidden_size") or t.get("n_embd") or t.get("n_embed"))//heads)
        types = t.get("layer_types")
        window = t.get("sliding_window")
        if types is None:
            if kind=="qwen3_next":
                interval=t.get("full_attention_interval",4)
                types=["linear_attention" if (i+1)%interval else "full_attention" for i in range(n)]
            elif kind=="gemma2":
                types=["sliding_attention" if i%2==0 else "full_attention" for i in range(n)]
            elif kind in ("qwen2","qwen2_5_vl","qwen3","qwen3_moe") and t.get("use_sliding_window"):
                types=["sliding_attention" if i>=t["max_window_layers"] else "full_attention" for i in range(n)]
            else:
                sliding = window and kind in ("mistral","phi3")
                types=["sliding_attention" if sliding else "full_attention"]*n
        if len(types)!=n or set(types)-{"linear_attention","full_attention","sliding_attention","minimax_m3_sparse"}:
            raise ValueError()
        for name,count in Counter(types).items():
            if name=="linear_attention":
                note += f"{count} 层线性注意力的固定递归和卷积状态另计。"
            else:
                add(f"{'滑窗' if name=='sliding_attention' else '自注意力'} K + V（2 × {kv} 个 KV 头 × {dim} 维）",
                    count,2*kv*dim,window=window if name=="sliding_attention" else 0)
        if family=="minimax_m3_vl":
            sparse=t["sparse_attention_config"]
            add("块稀疏注意力的索引键",sum(sparse["sparse_attention_freq"]),sparse["sparse_index_dim"])
    elif family in ("bart","whisper","t5","florence2"):
        heads=t.get("decoder_attention_heads") or t["num_heads"]
        dim=t.get("d_kv") or t["d_model"]//heads
        add("解码器自注意力 K + V",t.get("decoder_layers") or t.get("num_decoder_layers") or n,2*heads*dim)
        note="交叉注意力缓存取决于编码输入长度，单独于每个解码 token。"
    else:
        raise ValueError()
    return terms,note


def glm_kda_states(config):
    """Persistent tensors of a single sequence in the ordinary Transformers decode cache."""
    if config.get("model_type") != "glm5_next":
        return []
    text = config.get("text_config", config)
    schedule = text["layer_types"]
    if len(schedule) != text["num_hidden_layers"] or set(schedule) - {"linear_attention", "deepseek_sparse_attention"}:
        raise ValueError("未知的解码层类型")
    layers = schedule.count("linear_attention")
    if not layers:
        return []
    linear = text.get("linear_attn_config", {})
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


def cache_panel(config):
    title='<h3>每 token 的 KV cache</h3>'
    try:
        terms,note=cache_terms(config)
        states=glm_kda_states(config)
    except (KeyError,TypeError,ValueError,IndexError,ZeroDivisionError,AttributeError):
        return '<div class="kv-cache">'+title+'<p>当前配置尚不能确定缓存布局。计算方法为逐层累加持久缓存张量的元素数 × 每元素字节数，再除以序列长度。</p></div>'
    if not terms and not states:
        return '<div class="kv-cache">'+title+'<p>'+escape(note)+'</p></div>'
    t=config.get("text_config") or config
    limit=t.get("max_position_embeddings") or t.get("n_positions")
    if config.get("model_type")=="moondream1":
        limit=config["config"].get("text",{}).get("max_context",2048)
    length=min(4096,limit) if type(limit) is int and limit>0 else 4096
    total=0
    growth=0
    lines=[]
    for label,layers,width,ratio,window in terms:
        count=min(length,window) if window else length//ratio
        total+=layers*width*count*2
        following=min(length+1,window) if window else (length+1)//ratio
        growth+=layers*width*(following-count)*2
        pos=f"min(S, {window})" if window else f"⌊S/{ratio}⌋" if ratio!=1 else "S"
        lines.append(f'<li data-factor="{layers*width*2}" data-ratio="{ratio}" data-window="{window}">{escape(label)} · {layers} 层 × {width:,} 元素 × {pos} × 2 字节</li>')
    unit=lambda size:f"{size:,.2f} 字节/token（{size/1024:,.2f} KiB/token）"
    scope="仅主 K/V，不含额外索引键" if config.get("model_type")=="minicpm_sala" else "逻辑缓存有效载荷"
    precision="BF16 / FP16"
    summary=""
    counted="仅计算 KV 与列出的索引缓存。"
    if states:
        fixed=sum(size for _,size in states)
        total+=fixed
        precision+=" · KDA 循环状态 FP32"
        summary=f'<p>KDA 固定状态 <strong>{fixed/2**20:,.3f} MiB/序列</strong>，每 token 分摊 {fixed:,} ÷ S 字节。</p>'
        counted="含上述两项 KDA 状态，按常规逐 token 解码估算。"
        for label,size in states:
            # One resident copy at every supported S >= 1, with zero incremental growth.
            lines.append(f'<li data-factor="{size}" data-ratio="1" data-window="1">{label} = {size:,} 字节/序列</li>')
    return ('<div class="kv-cache">'+title+f'<p>单序列 · 全部文本主干层 · {precision} · {scope}</p>'+summary
            +f'<label>上下文 S（token） <input type="number" min="1" max="{limit if type(limit) is int and limit>0 else 2147483647}" step="1" value="{length}" aria-label="KV cache 上下文长度"></label>'
            +f'<p><strong>平均 <output>{unit(total/length)}</output></strong></p>'
            +f'<p>序列从 S 到 S+1 的逻辑增量 <output>{growth:,} 字节</output></p>'
            +'<details><summary>计算方式</summary><p>平均占用 = 以下各项字节数之和 ÷ S。滑窗达到上限后循环使用，压缩项按完整组数计。</p><ul>'
            +''.join(lines)+'</ul><p>'+escape(note)+' '+counted+'分配器预留、页对齐和临时张量另计。</p></details>'
            +"""<script>(()=>{const card=document.currentScript.parentElement,input=card.querySelector('input'),[out,delta]=card.querySelectorAll('output');
input.oninput=()=>{const s=input.valueAsNumber;if(!input.validity.valid||!Number.isSafeInteger(s)||s<1){out.textContent='请输入范围内的正整数';delta.textContent='—';return}
let bytes=0,growth=0;for(const row of card.querySelectorAll('li')){const {factor,window,ratio}=row.dataset;
const positions=n=>Number(window)?Math.min(n,Number(window)):Math.floor(n/Number(ratio));
bytes+=Number(factor)*positions(s);growth+=Number(factor)*(positions(s+1)-positions(s))}
const avg=bytes/s,fmt=n=>n.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
out.textContent=fmt(avg)+' 字节/token（'+fmt(avg/1024)+' KiB/token）';delta.textContent=growth.toLocaleString('en-US')+' 字节'}})()</script></div>""")
