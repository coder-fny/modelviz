"""Bind the tower layout to the same graphs as drill-down. No model labels live here."""


def overview(config, graphs, root_path=""):
    paths = {g["path"]: i for i, g in enumerate(graphs)}
    if len(paths) != len(graphs):
        raise ValueError("专用图含重复模块路径")
    for g in graphs:
        nodes = g["nodes"]
        for label, child in nodes:
            if not label or (child is not None and not 0 <= child < len(graphs)):
                raise ValueError(f"{g['path']} 的子图引用无效")
        for a, b, shape in g["edges"]:
            if not (0 <= a < len(nodes) and 0 <= b < len(nodes) and shape.strip()):
                raise ValueError(f"{g['path']} 的连线或 shape 无效")

    def unique(values, description):
        if len(values) != 1:
            raise ValueError(f"专用图无法确定{description}")
        return values[0]

    root = graphs[paths[root_path]]
    stack = unique([i for i, (_, child) in enumerate(root["nodes"]) if child == paths["layers"]], "解码器入口")
    layer_list = graphs[paths["layers"]]["nodes"]
    count = config.get("text_config", config)["num_hidden_layers"]
    if len(layer_list) != count:
        raise ValueError("配置层数与解码器子图数量不一致")
    variants = []
    for i, (_, index) in enumerate(layer_list):
        layer = graphs[index]
        if layer["path"] != f"layers.{i}":
            raise ValueError(f"第 {i} 层子图引用错误")
        incoming = {b for _, b, _ in layer["edges"]}
        outgoing = {a for a, _, _ in layer["edges"]}
        entry = unique([n for n in range(len(layer["nodes"])) if n not in incoming], "层输入")
        exit_node = unique([n for n in range(len(layer["nodes"])) if n not in outgoing], "层输出")
        inside_in = {s for a, _, s in layer["edges"] if a == entry}
        inside_out = {s for _, b, s in layer["edges"] if b == exit_node}
        if any(s not in inside_in for _, b, s in root["edges"] if b == stack):
            raise ValueError(f"第 {i} 层入口 shape 与整模不一致")
        for a, b, s in root["edges"]:
            # Draft reads intermediate states from multiple layers.
            if a == stack and root["nodes"][b][1] != paths.get("draft", -1) and s not in inside_out:
                raise ValueError(f"第 {i} 层出口 shape 与整模不一致")
        ff = unique([c for _, c in layer["nodes"] if c is not None
                     and graphs[c]["path"] in {"moe", "dense", "hash_moe"}], "前馈子图")
        experts = [c for _, c in graphs[ff]["nodes"] if c is not None and graphs[c]["path"] == "expert"]
        variants.append(dict(graph=index, entry=entry, exit=exit_node, panels=experts + [ff]))
    return dict(root=paths[root_path], stack=stack, layers=variants)
