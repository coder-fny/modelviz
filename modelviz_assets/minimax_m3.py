"""MiniMax-M3 source-derived overview, with links into the original forward trace."""
import hashlib
import json
from importlib.metadata import distribution, PackageNotFoundError
from pathlib import Path

from .deepseek_overview import overview


def matches(config):
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != "f66870058ca47477f2c93539efde002bfc7fada1bded87e834befcdd0513e21b":
        return False
    try:
        path = distribution("transformers").locate_file("transformers/models/minimax_m3_vl/modeling_minimax_m3_vl.py")
        digest = hashlib.sha256(Path(path).read_text("utf8").encode()).hexdigest()
    except (OSError, PackageNotFoundError):
        return False
    return digest == "d1b35c10d296f9fd3f5e7aa6f30e8cd1208dda8cb806e2916e052b4a2a9bfcd2"


def build(config, existing):
    t,v = config["text_config"],config["vision_config"]
    sparse = t["sparse_attention_config"]
    def bs(*dims):
        return "[" + ", ".join(map(str, ("B", "S", *dims))) + "]"
    h, heads, kv, d = (t[k] for k in ("hidden_size","num_attention_heads","num_key_value_heads","head_dim"))
    hidden, token = bs(h), f"[B×S, {h}]"
    count, top = t["num_local_experts"], t["num_experts_per_tok"]
    choices = f"[B×S, {top}]"
    depth = t["num_hidden_layers"]
    graphs = []
    def add(path,title,nodes,edges,note=""):
        graphs.append(dict(path=path,title=title,nodes=nodes,edges=edges,note=note,source_derived=True))
    lang = "model.language_model"
    add("m3.overview","MiniMax-M3 架构总览",["Token IDs",("Embedding",lang+".embed_tokens"),("视觉编码与投影","vision"),
        "填入视觉占位位置（有图像时）",(f"解码层 × {depth}","layers"),("输出头","output"),"Logits"],
        [(0,1,bs()),(1,3,hidden),(2,3,f"[M, {h}]"),(3,4,hidden),(4,5,hidden),(5,6,bs(t["vocab_size"]))])
    add("output","语言输出头",["隐藏状态",("最终 RMSNorm",lang+".norm"),("词表投影","lm_head"),"Logits"],
        [(0,1,hidden),(1,2,hidden),(2,3,bs(t["vocab_size"]))])
    add("layers","文本解码器",[(f"层 {i}",f"layers.{i}") for i in range(depth)],[(i,i+1,hidden) for i in range(depth-1)])
    for i in range(depth):
        path=f"layers.{i}"
        trace=f"{lang}.{path}"
        msa=sparse["sparse_attention_freq"][i]
        ff="moe" if t["moe_layer_freq"][i] else "dense"
        att="MSA 块稀疏注意力" if msa else "全注意力"
        add(path,f"解码层 {i}",["输入",("RMSNorm",trace+".input_layernorm"),(att,path+".attention"),"注意力残差相加",
            ("RMSNorm",trace+".post_attention_layernorm"),("混合专家" if ff=="moe" else "稠密 FFN",ff),"前馈残差相加","输出"],
            [(a,b,hidden) for a,b in [(0,1),(1,2),(2,3),(0,3),(3,4),(4,5),(5,6),(3,6),(6,7)]])
        attn=trace+".self_attn"
        nodes=["隐藏状态",("Q 投影",attn+".q_proj"),"分头 → Q RMSNorm → 部分 RoPE",("K 投影",attn+".k_proj"),
               "分头 → K RMSNorm → 部分 RoPE",("V 投影",attn+".v_proj"),att,"合并注意力头",("输出投影",attn+".o_proj"),"输出"]
        edges=[(0,1,hidden),(1,2,bs(heads*d)),(2,6,f"[B, {heads}, S, {d}]"),(0,3,hidden),(3,4,bs(kv*d)),
               (4,6,f"[B, {kv}, S, {d}]"),(0,5,hidden),(5,6,bs(kv*d)+" → "+f"[B, {kv}, S, {d}]"),
               (6,7,bs(heads,d)),(7,8,bs(heads*d)),(8,9,hidden)]
        if msa:
            nodes.extend([("Indexer · 选择 KV 块","indexer"),"构建块级因果掩码"])
            edges.extend([(0,10,hidden),(10,11,f"[B, {sparse['sparse_num_index_heads']}, S, K]"),(11,6,f"mask [B, {heads}, S, S]")])
        add(path+".attention",f"层 {i} · {att}",nodes,edges,
            f"无缓存前向。每块 {sparse['sparse_block_size']} 个位置，每个索引头最多选 {sparse['sparse_topk_blocks']} 块；K 取块数与此上限的较小值。" if msa else "")
    ih, dim = sparse["sparse_num_index_heads"], sparse["sparse_index_dim"]
    block_scores = f"[B, {ih}, S, C]"
    add("indexer","MSA 稀疏索引器",["隐藏状态","索引 Q 投影、归一化与 RoPE","索引 K 投影、归一化与 RoPE",
        "QK 点积 · 屏蔽未来位置","块内取最高分","优先保留当前块","逐索引头选 Top-k","KV 块编号"],
        [(0,1,hidden),(0,2,hidden),(1,3,f"[B, {ih}, S, {dim}]"),(2,3,f"[B, 1, S, {dim}]"),
         (3,4,f"[B, {ih}, S, S]"),(4,5,block_scores),(5,6,block_scores),(6,7,f"[B, {ih}, S, K]")],
        f"C 为 KV 块数，每块 {sparse['sparse_block_size']} 个位置。K = min(C, {sparse['sparse_topk_blocks']})。")
    for path,title,n,m in [("dense","稠密 FFN","B, S",t["dense_intermediate_size"]),
                           ("expert","单个路由专家","N",t["intermediate_size"]),
                           ("shared","共享专家 FFN","B×S",t["shared_intermediate_size"])]:
        x,mid=f"[{n}, {h}]",f"[{n}, {m}]"
        add(path,title,["输入","gate_up_proj → 拆分","gate 限幅并乘 sigmoid(α·gate)","up 限幅并加 1",
            "逐元素相乘","down_proj","输出"],[(0,1,x),(1,2,mid),(1,3,mid),(2,4,mid),(3,4,mid),(4,5,mid),(5,6,x)])
    add("moe","路由与共享专家",["输入","展平",("Router","router"),"按索引分发",("路由专家","expert"),
        "按权重汇总并缩放",("共享专家","shared"),"相加并恢复序列维"],
        [(0,1,hidden),(1,2,token),(2,3,choices+" ids"),(1,3,token),(3,4,f"[N, {h}]"),
         (4,5,f"[N, {h}]"),(2,5,choices+" weights"),(1,6,token),(5,7,token),(6,7,token)])
    scores=f"[B×S, {count}]"
    add("router","路由器",["隐藏状态","线性打分 → sigmoid","加选择偏置",f"选 Top {top}","从原分数读取权重","归一化","分发"],
        [(0,1,token),(1,2,scores),(2,3,scores),(1,4,scores),(3,4,choices),(4,5,choices),(3,6,choices+" ids"),(5,6,choices+" weights")])
    merge=v["img_token_compression_config"]; group=merge["spatial_merge_size"]**2
    width=v["hidden_size"]; pixels=v["num_channels"]*merge["temporal_patch_size"]*v["patch_size"]**2
    add("vision","视觉分支",["图像或视频 patches","3D 卷积 patch embedding",f"归一化与 {v['num_hidden_layers']} 层视觉编码",
        "逐 patch 投影",f"{group} 个空间邻接 patch 合并","投影到文本隐藏维度","视觉 token"],
        [(0,1,f"[P, {pixels}]"),(1,2,f"[P, {width}]"),(2,3,f"[P, {width}]"),(3,4,f"[P, {h}]"),(4,5,f"[M, {group*h}]"),(5,6,f"[M, {h}]")],
        f"P 为 patch 数，M = P / {group}。此分支由视觉编码器源码推导。")
    combined=existing+graphs
    ids={g["path"]:i for i,g in enumerate(combined)}
    for g in graphs:
        g["nodes"]=[[n[0],ids[n[1]]] if isinstance(n,tuple) else [n,None] for n in g["nodes"]]
    return graphs,overview(config,combined,root_path="m3.overview")
