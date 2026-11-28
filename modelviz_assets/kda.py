"""Source-reviewed tensor flows shared by fused-QKV-layout Kimi Delta Attention implementations."""


def kda_note(heads, dim):
    return (
        f"分头后的四个轴依次是批大小 B、序列长度 S、{heads} 个头、每头 {dim} 个特征。"
        "g 控制旧状态保留多少，β 控制新信息写入多少，z 调节读出后的输出。")


def kda_graphs(hidden, heads, dim, kernel, bound, activation):
    def dims(*axes):
        return "["+", ".join(map(str,axes))+"]"

    def bs(*axes):
        return dims("B","S",*axes)

    graphs={}
    def add(path,title,nodes,edges):
        graphs[path]=dict(path=path,title=title,nodes=nodes,edges=edges)

    H=bs(hidden)
    per_head=bs(heads,dim)
    merged=bs(heads*dim)
    conv_input=dims("B",3*heads*dim,"S")
    add("attention","KDA 线性注意力",[
        "输入隐藏状态 x", ("投影 Q、K、V，拼接后转置","kda.qkv"),
        ("逐通道因果卷积，再拆分 Q、K、V","kda.conv"),
        ("旧状态衰减 g","kda.forget"), "写入强度 β = sigmoid(b_proj(x))",
        ("更新状态并用 Q 读取","kda.state"), ("计算输出门信号 z","kda.output_gate"),
        "逐头 RMSNorm，再乘 sigmoid(z)", "合并各头的输出", "输出投影 o_proj", "输出隐藏状态"],
        [(0,1,H),(1,2,conv_input),(2,5,"Q、K、V 各 "+per_head),
         (0,3,H),(3,5,"g "+per_head),(0,4,H),(4,5,"β "+bs(heads)),
         (5,7,"读出值 "+per_head),(0,6,H),(6,7,"z "+per_head),
         (7,8,per_head),(8,9,merged),(9,10,H)])
    graphs["attention"]["note"]=kda_note(heads,dim)
    add("kda.qkv","投影 Q、K、V，拼接后转置",
        ["输入 x","查询投影 q_proj","键投影 k_proj","值投影 v_proj","沿特征轴拼接","转成卷积布局 [B, 通道, S]","卷积输入"],
        [(0,1,H),(0,2,H),(0,3,H),(1,4,"Q "+merged),(2,4,"K "+merged),(3,4,"V "+merged),
         (4,5,bs(3*heads*dim)),(5,6,conv_input)])
    add("kda.conv","逐通道因果卷积",
        ["拼接后的 QKV",f"沿序列逐通道卷积，再做 {activation}","转回 [B, S, 通道]","拆出 Q、K、V","将每路拆成多个头","送入 KDA"],
        [(0,1,conv_input),(1,2,conv_input),(2,3,bs(3*heads*dim)),(3,4,"Q、K、V 各 "+merged),(4,5,"Q、K、V 各 "+per_head)])
    if kernel:
        graphs["kda.conv"]["note"]=f"卷积核宽 {kernel}。每个通道独立沿序列计算，每个位置最多看当前和前 {kernel-1} 个位置。"
    gate_formula=f"g = {bound:g} × sigmoid(u)" if bound is not None else "g = −exp(A_log) × softplus(u)"
    scale="u = exp(A_log) × 加偏置后的投影" if bound is not None else "u = 加偏置后的投影"
    add("kda.forget","旧状态衰减 g",
        ["输入 x","f_a_proj 降维","f_b_proj 展开","加 dt_bias 并分头",scale,gate_formula,"送入状态更新"],
        [(0,1,H),(1,2,bs(dim)),(2,3,merged),(3,4,per_head),(4,5,per_head),(5,6,"g "+per_head)])
    graphs["kda.forget"]["note"]="g 是对数衰减量。更新状态时，旧状态沿键的特征维乘以 exp(g)。"
    add("kda.output_gate","计算输出门信号 z",
        ["输入 x","g_a_proj 降维","g_b_proj 展开","按头重排","送入门控 RMSNorm"],
        [(0,1,H),(1,2,bs(dim)),(2,3,merged),(3,4,"z "+per_head)])
    token=dims("B",heads,dim)
    memory=dims("B",heads,dim,dim)
    add("kda.state","KDA 的单步状态更新与读取",
        ["上一位置的状态","g","旧状态乘 exp(g)","K 经 L2 归一化","用 K 读取旧状态的预测值",
         "当前 V","β","修正量 Δ = β × (V − 预测值)","加上 K 与 Δ 的外积","Q 经 L2 归一化并缩放","用 Q 读取更新后的状态","当前位置的读出值"],
        [(0,2,memory),(1,2,token),(2,4,memory),(3,4,token),(4,7,token),(5,7,token),(6,7,dims("B",heads)),
         (2,8,memory),(3,8,token),(7,8,token),(8,10,memory),(9,10,token),(10,11,token)])
    graphs["kda.state"]["note"]=(
        "此图按一个序列位置解释 KDA 的等价递推，每个头维护一张键特征 × 值特征的状态矩阵。"
        "无缓存的整段前向使用 chunk_kimi_delta_attention 分块计算，读出值沿序列组成 "+per_head+"。")
    return graphs
