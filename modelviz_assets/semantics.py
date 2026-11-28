"""Attach reviewed module semantics without changing the recorded call graph."""
import ast
import inspect
import textwrap
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from .kda import kda_graphs, kda_note
from .references import GLM_SOURCE, source_digest


def _body_key(body):
    return tuple(ast.dump(stmt) for stmt in body)


# Match the operations of forward(), independently of model family and class name.
_MLP = _body_key(ast.parse("""
down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
return down_proj
""").body)
_RMS = _body_key(ast.parse("""
input_dtype = hidden_states.dtype
hidden_states = hidden_states.to(torch.float32)
variance = hidden_states.pow(2).mean(-1, keepdim=True)
hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
return self.weight * hidden_states.to(input_dtype)
""").body)
_KDA = {
    ("glm5_next", "Glm5NextTextLinearAttention"): GLM_SOURCE,
    ("kimi_linear", "KimiLinearDeltaAttention"): "294c4445e2f14b003d27289578bf4b000ebc6733c69559e031cc4e423c3a2ab3",
}
_MLP_ROLES = {"gate_proj": "门控投影", "up_proj": "特征投影", "act_fn": "门控激活", "down_proj": "输出投影"}


def gated_mlp_note(gate, up, down, before_output=""):
    return (f"同一输入分别送入 {gate} 和 {up}。门控分支经过激活，与特征分支逐元素相乘，"
            f"{before_output}再由 {down} 映射到输出维度。")


@lru_cache(maxsize=512)
def _implementation_kind(cls):
    parts = cls.__module__.split(".")
    if len(parts) != 4 or parts[:2] != ["transformers", "models"]:
        return None
    try:
        dist = metadata.distribution("transformers")
        expected = Path(dist.locate_file("/".join(parts) + ".py")).resolve()
        if Path(inspect.getfile(cls)).resolve() != expected:
            return None
        digest = _KDA.get((parts[2], cls.__name__))
        if digest:
            return "kda" if source_digest(expected) == digest else None
        body = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(cls.forward)))).body[0].body
        return {_MLP: "mlp", _RMS: "rms"}.get(_body_key(body))
    except (OSError, TypeError, ValueError, AttributeError, SyntaxError, metadata.PackageNotFoundError):
        return None


def module_semantics(model, graphs):
    """Return notes and optional parallel source diagrams for instantiated modules."""
    import torch.nn as nn
    notes, details, mlps = {}, [], set()
    for path, mod in model.named_modules():
        cls = type(mod)
        if "forward" in vars(mod):
            continue
        if cls is nn.Linear:
            notes[path] = {"note": f"沿最后一维做线性投影，{mod.in_features} 个输入特征映射为 {mod.out_features} 个输出特征。"}
            continue
        kind = _implementation_kind(cls)
        if kind == "mlp" and all(type(getattr(mod, k, None)) is nn.Linear for k in ("gate_proj", "up_proj", "down_proj")):
            notes[path] = {"note": gated_mlp_note("gate_proj", "up_proj", "down_proj")}
            mlps.add(path)
        elif kind == "rms":
            notes[path] = {"note": "在最后一维计算均方值，加 ε 后取平方根。输入除以这个值，再乘可学习的逐特征权重，输出 shape 与输入相同。"}
        elif kind == "kda":
            family = cls.__module__
            prefix = "Glm5NextText" if cls.__name__ == "Glm5NextTextLinearAttention" else "KimiLinear"
            if (type(mod.forget_gate).__module__ != family or type(mod.o_norm).__module__ != family
                    or type(mod.forget_gate).__name__ != prefix + "ForgetGate"
                    or type(mod.o_norm).__name__ != prefix + "RMSNormGated"
                    or getattr(mod.o_norm, "activation", None) != "sigmoid"
                    or type(mod.conv1d) is not nn.Conv1d or mod.conv1d.groups != 3 * mod.qkv_dim
                    or not all(type(getattr(mod, attr, None)) is nn.Linear for attr in
                               ("q_proj", "k_proj", "v_proj", "b_proj", "g_a_proj", "g_b_proj", "o_proj"))):
                continue
            heads, dim = mod.num_heads, mod.head_dim
            config = kda_graphs(mod.hidden_size, heads, dim, mod.conv_kernel_size,
                                getattr(mod.forget_gate, "safe_gate_lower_bound", None), mod.activation)
            offset = len(graphs) + len(details)
            indices = {key: i + offset for i, key in enumerate(config)}
            for key, graph in config.items():
                graph["path"] = path + "::" + key
                graph["source_derived"] = True
                graph["nodes"] = [[n[0], indices[n[1]]] if isinstance(n, tuple) else [n, None] for n in graph["nodes"]]
                details.append(graph)
            notes[path] = {"note": kda_note(heads, dim), "detail": path + "::attention"}
    for graph in graphs:
        if graph["path"] not in mlps:
            continue
        roles = {}
        for i, node in enumerate(graph["nodes"]):
            if node[1] is None:
                continue
            attr = graphs[node[1]]["path"].rsplit(".", 1)[-1]
            if attr in _MLP_ROLES:
                roles[i] = _MLP_ROLES[attr]
                node[0] = roles[i] + " · " + attr
        for edge in graph["edges"]:
            if edge[0] in roles:
                edge[2] = roles[edge[0]] + " " + edge[2]
    return {"notes": notes, "graphs": details}
