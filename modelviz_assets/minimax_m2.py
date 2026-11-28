"""Logical flows from MiniMaxAI/MiniMax-M2.5 modeling_minimax_m2.py, revision 36f171c."""
from .semantics import gated_mlp_note


def supports(c):
    return (c.get("model_type") == "minimax_m2"
            and "MiniMaxM2ForCausalLM" in (c.get("architectures") or [])
            and c.get("auto_map", {}).get("AutoModelForCausalLM") == "modeling_minimax_m2.MiniMaxM2ForCausalLM"
            and c.get("hidden_act") == "silu" and c.get("shared_intermediate_size") == 0
            and c.get("qk_norm_type") == "per_layer" and c.get("use_qk_norm")
            and c.get("scoring_func") == "sigmoid" and c.get("use_routing_bias")
            and c.get("attn_type_list") == [1] * c.get("num_hidden_layers",0))


def build(c):
    h, m, heads, kv, d = (c[k] for k in ("hidden_size","intermediate_size","num_attention_heads","num_key_value_heads","head_dim"))
    count, k, depth = (c[key] for key in ("num_local_experts","num_experts_per_tok","num_hidden_layers"))
    hidden=f"[B, S, {h}]"
    token=f"[B×S, {h}]"
    scores=f"[B×S, {count}]"
    choice=f"[B×S, {k}]"
    x, mid=f"[N, {h}]",f"[N, {m}]"
    logits=f"[B, S, {c['vocab_size']}]"
    registry={}
    def graph(path,title,nodes,edges):
        registry[path]=dict(path=path,title=title,nodes=nodes,edges=edges)

    graph("","整模",["Token IDs",("Token embedding","embedding"),(f"解码层 × {depth}","layers"),("RMSNorm + LM head","output"),"Logits"],
          [(0,1,"[B, S]"),(1,2,hidden),(2,3,hidden),(3,4,logits)])
    graph("embedding","Token embedding",["Token IDs","查词表","隐藏状态"],[(0,1,"[B, S]"),(1,2,hidden)])
    graph("layers","解码器",[(f"层 {i}",f"layers.{i}") for i in range(depth)],[(i,i+1,hidden) for i in range(depth-1)])
    for i in range(depth):
        path=f"layers.{i}"
        graph(path,f"解码层 {i}",["输入","RMSNorm",("分组查询注意力",path+".attention"),"残差相加","RMSNorm",("MoE","moe"),"残差相加","输出"],
              [(a,b,hidden) for a,b in [(0,1),(1,2),(2,3),(0,3),(3,4),(4,5),(5,6),(3,6),(6,7)]])
        rotary=f"部分 RoPE（{c['rotary_dim']}/{d} 维）"
        graph(path+".attention",f"层 {i} · 全注意力（GQA）",["输入","Q 投影","Q RMSNorm → 分头 → "+rotary,"K 投影","K RMSNorm → 分头 → "+rotary,"V 投影与分头",("因果分组查询注意力","gqa"),"合并 heads → o_proj","输出"],
              [(0,1,hidden),(1,2,f"[B, S, {heads*d}]"),(2,6,f"[B, {heads}, S, {d}]"),
               (0,3,hidden),(3,4,f"[B, S, {kv*d}]"),(4,6,f"[B, {kv}, S, {d}]"),
               (0,5,hidden),(5,6,f"[B, {kv}, S, {d}]"),(6,7,f"[B, S, {heads}, {d}]"),(7,8,hidden)])
    qshape=f"[B, {heads}, S, {d}]"
    kvshape=f"[B, {kv}, S, {d}]"
    att_scores=f"[B, {heads}, S, S]"
    graph("gqa","全注意力 · GQA（无缓存 eager 前向）",["Query","Key","Value","按组扩展 K","按组扩展 V",
          "QK 转置点积并缩放","加因果掩码 → softmax","加权汇总 V","转置回序列优先","输出"],
          [(0,5,qshape),(1,3,kvshape),(2,4,kvshape),(3,5,qshape),(5,6,att_scores),
           (6,7,att_scores),(4,7,qshape),(7,8,qshape),(8,9,f"[B, S, {heads}, {d}]")])
    graph("router","Router",["展平输入","gate 线性层","Sigmoid（FP32）","加专家选择偏置",f"Top {k}","从原始分数 gather","归一化","索引与权重"],
          [(0,1,token),(1,2,scores),(2,3,scores),(3,4,scores),(4,5,choice),(2,5,scores),(5,6,choice),(4,7,choice),(6,7,choice)])
    graph("moe","混合专家",["隐藏状态","展平",("Router","router"),"按索引分发",(f"单个专家 × {count}","expert"),"乘路由权重","index_add 汇总","恢复批次与序列"],
          [(0,1,hidden),(1,2,token),(1,3,token),(2,3,choice+" ids"),(3,4,x),(4,5,x),(2,5,"[N, 1] after gather"),(5,6,x),(6,7,token)])
    graph("expert","SwiGLU 路由专家",["输入","w1","SiLU","w3","逐元素相乘","w2","输出"],
          [(0,1,x),(1,2,mid),(0,3,x),(2,4,mid),(3,4,mid),(4,5,mid),(5,6,x)])
    graph("output","语言输出头",["最后一层输出","Final RMSNorm","lm_head","整段 logits"],[(0,1,hidden),(1,2,hidden),(2,3,logits)])
    registry["expert"]["note"] = gated_mlp_note("w1", "w3", "w2") + "路由权重乘在 w2 的输出上。"
    indices={path:i for i,path in enumerate(registry)}
    for g in registry.values():
        g["nodes"]=[[v[0],indices[v[1]]] if isinstance(v,tuple) else [v,None] for v in g["nodes"]]
    return {p:g["title"] for p,g in registry.items()},list(registry.values())
