"""Uncached GLM-5.3 Flash inference, based on transformers 5.24.1 modeling_glm5_next."""
import ast
from importlib.metadata import distribution
from pathlib import Path
from .kda import kda_graphs


def implementation():
    return Path(distribution("transformers").locate_file(
        "transformers/models/glm5_next/modeling_glm5_next.py"))


def validate_decoder(graphs):
    """Compare the displayed decoder calls and their dependencies to local forward."""
    source = ast.parse(implementation().read_text("utf8"))
    decoder = next(cls for cls in source.body if isinstance(cls, ast.ClassDef)
                   and cls.name == "Glm5NextTextDecoderLayer")
    forward = next(f for f in decoder.body if isinstance(f, ast.FunctionDef) and f.name == "forward")
    calls = sorted((n for n in ast.walk(forward) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                    and n.func.value.id == "self"), key=lambda n: (n.lineno, n.col_offset))
    # Both attention branches call the same module.
    expected = list(dict.fromkeys(n.func.attr for n in calls))
    for g in graphs:
        if not g["path"].removeprefix("layers.").isdigit():
            continue
        named = [(label.partition(" · ")[0], i) for i, (label, _) in enumerate(g["nodes"])
                 if label.isascii() or " · " in label]
        ids = dict(named)
        if len(named) != len(expected) or set(ids) != set(expected):
            raise ValueError(f"{g['path']} 的模块名称与 DecoderLayer.forward 不一致")
        successors = [[] for _ in g["nodes"]]
        for a, b, _ in g["edges"]:
            successors[a].append(b)
        for first, second in zip(expected, expected[1:]):
            pending, visited = [ids[first]], set()
            while pending:
                node = pending.pop()
                if node not in visited:
                    visited.add(node)
                    pending.extend(successors[node])
            if ids[second] not in visited:
                raise ValueError(f"{g['path']} 缺少从 {first} 到 {second} 的数据流")


def supports(c):
    t = c.get("text_config", {})
    layers = t.get("layer_types", [])
    return (c.get("architectures") == ["Glm5NextForConditionalGeneration"]
            and t.get("mhc") and t.get("qk_rope_head_dim") == 0
            and len(layers) == len(t.get("mlp_layer_types", [])) == t.get("num_hidden_layers")
            and set(layers) <= {"linear_attention", "deepseek_sparse_attention"}
            and set(t["mlp_layer_types"]) <= {"dense", "sparse"}
            and all(mode == "full" for mode in t.get("indexer_types", [])))


def build(c):
    t,v=c["text_config"],c["vision_config"]
    h,hc=t["hidden_size"],t["hc_mult"]
    def dims(*xs):
        return "["+", ".join(map(str,xs))+"]"
    def bs(*xs):
        return dims("B","S",*xs)
    H,R=bs(h),bs(hc,h)
    layers=t["layer_types"]
    graphs={}
    def add(path,title,nodes,edges):
        graphs[path]=dict(path=path,title=title,nodes=nodes,edges=edges)
    add("","整模",["Token IDs",("Embedding","embedding"),("视觉编码","vision"),"替换图像占位位置并扩展 HC",("语言主干","layers"),("HC head → RMSNorm → LM head","output"),"Logits"],
        [(0,1,bs()),(1,3,H),(2,3,dims("M",h)),(3,4,R),(4,5,R),(5,6,bs(t["vocab_size"]))])
    add("embedding","Token embedding",["Token IDs","查词表","隐藏状态"],[(0,1,bs()),(1,2,H)])
    add("output","输出头",["多路隐藏状态","hc_head · 四路等权均值","RMSNorm","语言输出投影","整段 logits"],[(0,1,R),(1,2,H),(2,3,H),(3,4,bs(t["vocab_size"]))])
    add("layers","语言主干",[(f"层 {i}",f"layers.{i}") for i in range(len(layers))],[(i,i+1,R) for i in range(len(layers)-1)])
    linear_cfg=t["linear_attn_config"]
    bound=linear_cfg.get("gate_lower_bound",t.get("linear_lower_bound",-5.0))
    if bound is None and linear_cfg.get("safe_gate",True):
        bound=-5.0
    details=kda_graphs(h,linear_cfg["num_heads"],linear_cfg["head_dim"],
                       linear_cfg.get("short_conv_kernel_size"),bound,t.get("hidden_act","silu"))
    attention=details.pop("attention")
    for i,kind in enumerate(layers):
        path=f"layers.{i}"
        attn=path+".attention"
        dense=t["mlp_layer_types"][i]=="dense"
        linear=kind=="linear_attention"
        title="KDA 线性注意力" if linear else "DSA 稀疏注意力"
        add(path,f"解码层 {i}",["输入",("attn_hc","hc.attention"),("self_attn · "+title,attn),"注意力输出与残差混合",("ffn_hc","hc.ffn"),("mlp · 稠密 FFN","dense") if dense else ("mlp · 混合专家","moe"),"前馈输出与残差混合","输出","input_layernorm","post_attention_layernorm"],
            [(0,1,R),(1,8,H),(8,2,H),(2,3,H),(0,3,R),(1,3,"post "+bs(hc)),(1,3,"comb "+bs(hc,hc)),
             (3,4,R),(4,9,H),(9,5,H),(5,6,H),(3,6,R),(4,6,"post "+bs(hc)),(4,6,"comb "+bs(hc,hc)),(6,7,R)])
        if linear:
            graphs[attn]=dict(attention,path=attn,title=title)
        else:
            n=t["num_attention_heads"];d=t["qk_head_dim"]
            add(attn,title,["隐藏状态","Query 降维 + RMSNorm","展开 Query","KV 压缩","RMSNorm + 展开 K/V","稀疏位置索引器","按索引构造注意力掩码","注意力","合并头 → 输出投影","输出"],
                [(0,1,H),(1,2,bs(t["q_lora_rank"])),(0,3,H),(3,4,bs(t["kv_lora_rank"])),(0,5,H),(1,5,bs(t["q_lora_rank"])),(5,6,bs("K")),(6,7,"causal / top-k mask"),(2,7,dims("B",n,"S",d)),(4,7,"K "+dims("B",n,"S",d)+" / V "+dims("B",n,"S",t["v_head_dim"])),(7,8,bs(n,t["v_head_dim"])),(8,9,H)])
    for path,title in [("hc.attention","attn_hc"),("hc.ffn","ffn_hc")]:
        add(path,title,["四路输入","展平 → RMSNorm → 线性投影","pre 系数 · sigmoid + ε","加权求和（流维度）",
                        "collapsed → 外部 layernorm","post 系数 · 2 × sigmoid","comb 系数 · Sinkhorn","返回给残差混合"],
            [(0,1,R),(1,2,bs(hc)),(0,3,R),(2,3,bs(hc)),(3,4,H),(1,5,bs(hc)),(1,6,bs(hc,hc)),
             (5,7,bs(hc)),(6,7,bs(hc,hc))])
    graphs.update(details)
    top=t["num_experts_per_tok"];ne=t["n_routed_experts"];E=dims("N",h);W=dims("B×S",top)
    add("moe","MoE",["输入",("Router","router"),"分发 token",(f"路由专家 × {ne}","expert"),"乘权重 → 按 token 汇总",("共享专家","shared"),"两路相加"],
        [(0,1,H),(0,2,H),(1,2,W+" indices"),(2,3,E),(3,4,E),(1,4,W+" weights"),(4,6,H),(0,5,H),(5,6,H)])
    add("router","专家路由",["输入","展平 → FP32 线性层","Sigmoid","校正偏置与分组选择",f"Top {top}","取原分数、归一化并缩放","输出权重和索引"],
        [(0,1,H),(1,2,dims("B×S",ne)),(2,3,dims("B×S",ne)),(3,4,dims("B×S",ne)),(4,5,W),(2,5,dims("B×S",ne)),(5,6,W),(4,6,W)])
    for key,name,width in [("expert","路由专家",t["moe_intermediate_size"]),("dense","稠密 FFN",t["intermediate_size"]),("shared","共享专家",t["moe_intermediate_size"]*t["n_shared_experts"])]:
        inp=E if key=="expert" else H
        mid=dims("N",width) if key=="expert" else bs(width)
        add(key,name,["输入","Gate 投影 → clamp → SiLU","Up 投影 → clamp","逐元素乘积","Down 投影","输出"],[(0,1,inp),(0,2,inp),(1,3,mid),(2,3,mid),(3,4,mid),(4,5,inp)])
    d=v["hidden_size"];r=v["spatial_merge_size"]
    add("vision","视觉编码器",["展平时空 patches","Patch embedding","image_grid_thw","视觉位置与变长注意力边界",(f"视觉编码层 × {v['depth']}","vit"),"归一化并按空间分组","下采样卷积","门控投影","图像 token"],
        [(0,1,dims("P",v["in_channels"]*v["temporal_patch_size"]*v["patch_size"]**2)),(1,4,dims("P",d)),(2,3,dims("I",3)),(3,4,"2D RoPE / cu_seqlens"),(4,5,dims("P",d)),(5,6,dims("M",d,r,r)),(6,7,dims("M",v["out_hidden_size"])),(7,8,dims("M",h))])
    add("vit","视觉编码层",["视觉 token","Norm → Q/K/V","视觉自注意力 → 输出投影","残差相加","Norm → 门控 MLP","残差相加","输出"],
        [(0,1,dims("P",d)),(1,2,"3 × "+dims("P",v["num_heads"],d//v["num_heads"])),(0,3,dims("P",d)),(2,3,dims("P",d)),(3,4,dims("P",d)),(3,5,dims("P",d)),(4,5,dims("P",d)),(5,6,dims("P",d))])
    ids={k:i for i,k in enumerate(graphs)}
    for g in graphs.values():
        g["nodes"]=[[n[0],ids[n[1]]] if isinstance(n,tuple) else [n,None] for n in g["nodes"]]
    return {k:g["title"] for k,g in graphs.items()},list(graphs.values())
