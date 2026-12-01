"""Bind the GLM DSA language tower to verified module calls from the sample trace."""


def from_trace(config, graphs, extra_count):
    ids = {g["path"]: i for i, g in enumerate(graphs)}
    count = config["num_hidden_layers"]
    kinds = config.get("indexer_types") or []
    if len(kinds) != count or not all(k in {"full", "shared"} for k in kinds):
        return None
    if not {"model.embed_tokens", "model.norm", "lm_head"}.issubset(ids):
        return None
    layers = []
    for i, kind in enumerate(kinds):
        path = f"model.layers.{i}"
        attn, mlp = path + ".self_attn", path + ".mlp"
        if not {path, attn, mlp}.issubset(ids) or (attn + ".indexer" in ids) != (kind == "full"):
            return None
        g = graphs[ids[path]]
        calls = [n for _, n in g["nodes"] if n is not None]
        if calls != [ids.get(path + ".input_layernorm"), ids[attn], ids.get(path + ".post_attention_layernorm"), ids[mlp]]:
            return None
        layers.append(dict(graph=ids[path], entry=0, exit=len(g["nodes"])-1, panels=[ids[mlp]]))
    hidden = f"[B, S, {config['hidden_size']}]"
    root = dict(path="glm.dsa.overview", title="语言主干", source_derived=True,
                nodes=[["Token IDs", None], ["Embedding", ids["model.embed_tokens"]], ["解码器", None],
                       ["最终 RMSNorm", ids["model.norm"]], ["词表投影", ids["lm_head"]], ["Logits", None]],
                edges=[[0, 1, "[B, S]"], [1, 2, hidden], [2, 3, hidden], [3, 4, hidden],
                       [4, 5, f"[B, S, {config['vocab_size']}]"]])
    return root, dict(root=len(graphs)+extra_count, stack=2, layers=layers, traceLayers=True)
