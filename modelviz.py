"""Generate an offline, navigable architecture diagram from a Hugging Face config."""

if __name__ == "__main__":
    from modelviz_assets.runtime import require_latest
    require_latest()

import argparse
import json
import re
import sys
import tempfile
import webbrowser
from collections.abc import Mapping
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path
from urllib.parse import unquote, urlsplit

from modelviz_assets.parameters import parameter_panel
from modelviz_assets.vllm_view import attach as attach_vllm

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "modelviz_assets"


def locate(source):
    from huggingface_hub import hf_hub_download
    source = source.strip()
    local = Path(source)
    if local.exists():
        config = local / "config.json" if local.is_dir() else local
        if config.name != "config.json":
            config = config.parent / "config.json"
        return config.parent.name, config, str(config.parent), {}
    revision, folder = "main", ""
    if "://" in source:
        u = urlsplit(source)
        parts = u.path.strip("/").split("/")
        if u.hostname not in {"huggingface.co", "hf.co"} or len(parts) < 2:
            raise ValueError("请输入 Hugging Face 模型仓库链接或本地 config.json。")
        source = "/".join(parts[:2])
        if len(parts) > 2:
            if len(parts) < 4 or parts[2] not in {"resolve", "blob", "tree"}:
                raise ValueError("无法识别这个仓库路径。")
            revision = unquote(parts[3])
            tail = parts[4:] if parts[2] == "tree" else parts[4:-1]
            folder = "/".join(map(unquote, tail))
    options = dict(revision=revision, subfolder=folder)
    path = Path(hf_hub_download(source, "config.json", **options))
    return source, path, source, options


def tensors(value):
    import torch
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)


class Frame:
    def __init__(self, title, path, arguments):
        self.graph = {"title": title, "path": path, "nodes": [], "edges": []}
        self.origins = {}
        self.input = self.node("输入")
        self.bind(arguments, self.input)

    def node(self, label, child=None):
        nodes = self.graph["nodes"]
        nodes.append([label, child])
        return len(nodes) - 1

    def bind(self, values, index):
        for t in tensors(values):
            self.origins[id(t)] = (t, index)

    def connect(self, values, target):
        seen = set()
        for t in tensors(values):
            entry = self.origins.get(id(t))
            if entry is None:
                label = "参数" if getattr(t, "_is_param", False) or t.requires_grad else "外部张量"
                origin = self.node(label)
                self.bind(t, origin)
            else:
                origin = entry[1]
            if id(t) not in seen:
                self.graph["edges"].append([origin, target, str(list(t.shape))])
                seen.add(id(t))


def inspect_model(model, batch, seq):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    names = {module: name for name, module in model.named_modules()}
    modules = {name: type(module).__name__ for module, name in names.items()}
    graphs, stack, handles = [], [], []
    event_count = 0

    class Operations(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal event_count
            result = func(*args, **(kwargs or {}))
            if stack:
                event_count += 1
                if event_count > 100000:
                    raise ValueError("追踪超过 100000 个算子")
                frame = stack[-1]
                index = frame.node(str(func))
                frame.connect((args, kwargs), index)
                frame.bind(result, index)
            return result

    def enter(module, args, kwargs):
        path = names[module]
        frame = Frame(modules[path], path, (args, kwargs))
        if stack:
            parent = stack[-1]
            frame.call = parent.node(path.split(".")[-1] + " · " + modules[path], len(graphs))
            parent.connect((args, kwargs), frame.call)
        graphs.append(frame.graph)
        stack.append(frame)

    def leave(module, args, kwargs, result):
        frame = stack.pop()
        frame.connect(result, frame.node("输出"))
        if stack:
            stack[-1].bind(result, frame.call)

    try:
        for module in names:
            handles.append(module.register_forward_pre_hook(enter, with_kwargs=True))
            handles.append(module.register_forward_hook(leave, with_kwargs=True))
        ids = torch.zeros(batch, seq, dtype=torch.long, device="meta")
        import inspect
        args = {"input_ids": ids}
        if "attention_mask" in inspect.signature(model.forward).parameters and model.config.model_type != "bert":
            args["attention_mask"] = torch.ones_like(ids)
        if "use_cache" in inspect.signature(model.forward).parameters:
            args["use_cache"] = False
        if model.config.is_encoder_decoder and "decoder_input_ids" in inspect.signature(model.forward).parameters:
            args["decoder_input_ids"] = ids
        signature = inspect.signature(model.forward).parameters
        image_cfg = getattr(model.config, "vision_config", model.config)
        if "pixel_values" in signature and not hasattr(image_cfg,"image_size"):
            image_cfg = getattr(model.config, "backbone_config", image_cfg)
        if "pixel_values" in signature and "image_grid_thw" not in signature and hasattr(image_cfg, "image_size"):
            size = image_cfg.image_size
            height, width = (size,size) if isinstance(size,int) else size
            args["pixel_values"] = torch.zeros(batch,getattr(image_cfg,"num_channels",3),height,width,device="meta")
            if "input_ids" not in signature:
                args.pop("input_ids",None)
                args.pop("attention_mask",None)
        if "input_features" in signature and model.config.model_type == "whisper":
            args = {"input_features":torch.zeros(batch,model.config.num_mel_bins,
                    2*model.config.max_source_positions,device="meta"),"decoder_input_ids":ids,"use_cache":False}
        if "input_values" in signature and model.config.model_type in {"wav2vec2","wavlm"}:
            args = {"input_values":torch.zeros(batch,16000,device="meta")}
        if model.config.model_type == "audio-spectrogram-transformer":
            args = {"input_values":torch.zeros(batch,model.config.max_length,model.config.num_mel_bins,device="meta")}
        if model.config.model_type == "musicgen" and "decoder_input_ids" in signature:
            args["decoder_input_ids"] = torch.zeros(batch*model.config.decoder.num_codebooks,seq,
                                                     dtype=torch.long,device="meta")
        # RoPE implementations disable autocast explicitly. PyTorch has no
        # autocast backend for meta, even when enabled=False.
        real_autocast = torch.autocast
        def meta_autocast(device_type, *values, **options):
            if device_type == "meta" and options.get("enabled") is False:
                return nullcontext()
            return real_autocast(device_type, *values, **options)

        with torch.no_grad(), torch.device("meta"), patch.object(torch, "autocast", meta_autocast), Operations():
            model(**args)
        return modules, graphs, ""
    except Exception as exc:
        return modules, [], f"样例前向未完成，显示已注册模块。{type(exc).__name__}: {exc}"
    finally:
        for handle in handles:
            handle.remove()


def symbolize_trace(model, graphs, batch, seq):
    """Compare matching edges across independent batch and sequence probes."""
    probes = ((batch + 1, seq), (batch, seq + 1))
    variants = [inspect_model(model, b, s)[1] for b, s in probes]
    if any(len(other) != len(graphs) for other in variants):
        return
    sizes = ((batch, seq), *probes)
    patterns = {tuple(b for b, s in sizes): "B",
                tuple(s for b, s in sizes): "S",
                tuple(b * s for b, s in sizes): "B×S"}
    for base, first, second in zip(graphs, *variants):
        if any(g["path"] != base["path"] or g["nodes"] != base["nodes"]
               or len(g["edges"]) != len(base["edges"]) for g in (first, second)):
            continue
        for edge, other1, other2 in zip(base["edges"], first["edges"], second["edges"]):
            if edge[:2] != other1[:2] or edge[:2] != other2[:2]:
                continue
            shapes = [json.loads(e[2]) for e in (edge, other1, other2)]
            if len({len(shape) for shape in shapes}) == 1:
                axes = [patterns.get(dims, str(dims[0])) for dims in zip(*shapes)]
                edge[2] = "[" + ", ".join(axes) + "]"


def tensor_header(source, options, config_path):
    """Request exactly the length prefix and header, never the tensor payload."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers, get_session
    from huggingface_hub import constants
    local = config_path.parent / "model.safetensors"
    if local.is_file():
        with local.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 2 <= size <= 100_000_000:
                return {}
            return json.loads(stream.read(size))
    if Path(source).is_dir() or constants.HF_HUB_OFFLINE:
        return {}
    url = hf_hub_url(source, "model.safetensors", **options)
    def get_range(start, end):
        headers = build_hf_headers()
        headers["Range"] = f"bytes={start}-{end}"
        with get_session().stream("GET", url, headers=headers, follow_redirects=True, timeout=15) as response:
            if response.status_code != 206 or not response.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
                return b""
            return response.read()
    size = int.from_bytes(get_range(0,7), "little")
    return json.loads(get_range(8,size+7)) if 2 <= size <= 100_000_000 else {}


def parameter_tree(weights):
    tree = {"": "checkpoint"}
    for key in weights:
        if key == "__metadata__":
            continue
        path = ""
        for part in key.split("."):
            part = "[*]" if part.isdigit() else part
            path = path + "." + part if path else part
            tree.setdefault(path, "参数路径")
    return tree if len(tree)>1 else {}


def checkpoint_paths(source, options, config_path):
    """Read a shard manifest only. Numeric path positions are grouped across layers/experts."""
    from huggingface_hub import hf_hub_download
    from httpx2 import HTTPError
    for filename in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        try:
            index = config_path.parent / filename
            if not index.is_file():
                if Path(source).is_dir():
                    continue
                index = Path(hf_hub_download(source, filename, **options))
            weights = json.loads(index.read_bytes()).get("weight_map", {})
            if not weights:
                continue
            return parameter_tree(weights)
        except (OSError, ValueError, HTTPError):
            continue
    try:
        return parameter_tree(tensor_header(source,options,config_path))
    except (OSError, ValueError, HTTPError):
        return {}


def report(args):
    name, path, source, options = locate(args.source)
    from modelviz_assets.references import reference_status
    config = json.loads(path.read_bytes())
    matched, reason = reference_status(config, path, source, options)
    if matched:
        family = config["model_type"]
        if family == "kimi_k3":
            html = (ROOT / "Kimi-K3-interactive.html").read_text("utf-8-sig")
            for tag, element_id, asset in (("style", "report-theme", "report.css"),
                                          ("style", "attention-style", "attention_map.css"),
                                          ("script", "attention-script", "attention_map.js")):
                content = (ASSETS / asset).read_text("utf8")
                html = re.sub(rf'(<{tag} id="{element_id}">).*?(</{tag}>)',
                              lambda m: m[1] + content + m[2], html, count=1, flags=re.S)
            html = re.sub(r"(<!-- MODEL_PARAMETERS -->).*?(<!-- END_MODEL_PARAMETERS -->)",
                          lambda m: m[1] + parameter_panel(config) + m[2], html, count=1, flags=re.S)
            from modelviz_assets.kda import kda_note
            linear = config.get("text_config",config)["linear_attn_config"]
            html = re.sub(r'(<span id="kda-note">).*?(</span>)',
                          lambda m: m[1]+kda_note(linear["num_heads"],linear["head_dim"])+m[2], html, count=1)
            for field, value in (("batch", args.batch), ("seq", args.seq)):
                html = re.sub(rf'(id="{field}"[^>]*?value=")\d+', lambda m: m[1] + str(value), html)
            return name, attach_vllm(html, config), "Kimi K3 源码适配图"
        from modelviz_assets import deepseek_v41, glm5_next, minimax_m2
        from modelviz_assets.deepseek_overview import overview
        adapter, reference = {
            "glm5_next": (glm5_next, "Transformers modeling_glm5_next.py（5.24.1）"),
            "minimax_m2": (minimax_m2, "MiniMax modeling_minimax_m2.py（36f171c）"),
            "deepseek_v4": (deepseek_v41, "DeepSeek inference/model.py（与 b5968e9 同源文件）"),
            "deepseek_v41": (deepseek_v41, "DeepSeek inference/model.py 和 vision.py（314113f）"),
        }[family]
        try:
            modules, graphs = adapter.build(config)
            tower = overview(config, graphs)
            if family == "glm5_next":
                glm5_next.validate_decoder(graphs)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            reason = f"专用图一致性检查失败（{exc}）。"
        else:
            return render_report(args, name, config, modules, graphs, "源码推导图",
                f"配置及参考实现已匹配。依据 {reference} 推导推理数据流。"
                "B 为批大小，S 为序列长度，N 为单个专家收到的 token 数。"
                "层号从 0 开始，shape 为未分片的逻辑维度。", overview=tower)
    import torch
    import transformers as tf
    modules, graphs, message = {}, [], ""
    semantic_data = None
    try:
        cfg = tf.AutoConfig.from_pretrained(source if args.trust_remote_code else path.parent,
                    trust_remote_code=args.trust_remote_code, **(options if args.trust_remote_code else {}))
        architectures = cfg.architectures or []
        cls = next((getattr(tf, n) for n in architectures if isinstance(n,str) and n.isidentifier()
                    and isinstance(getattr(tf,n,None),type) and issubclass(getattr(tf,n),tf.PreTrainedModel)), None)
        cfg._attn_implementation = "eager"
        with torch.device("meta"):
            if cls:
                model = cls(cfg)
            else:
                factory = tf.AutoModel
                if args.trust_remote_code and "AutoModelForCausalLM" in getattr(cfg,"auto_map",{}):
                    factory = tf.AutoModelForCausalLM
                model = factory.from_config(cfg, trust_remote_code=args.trust_remote_code)
        modules, graphs, message = inspect_model(model.eval(), args.batch, args.seq)
        if graphs:
            symbolize_trace(model, graphs, args.batch, args.seq)
    except Exception as exc:
        if config.get("auto_map") and not args.trust_remote_code and "custom code" in str(exc):
            message = "该配置引用仓库自定义模型代码，当前采用静态解析。"
        else:
            message = f"当前环境无法构建该架构，仅展示配置。{type(exc).__name__}: {exc}"
    if modules:
        from modelviz_assets.semantics import module_semantics
        semantic_data = module_semantics(model, graphs)
    mode = "示例数据流" if graphs else "模块结构" if modules else "配置"
    if not modules:
        modules = checkpoint_paths(source, options, path)
        if modules:
            mode = "权重索引结构"
            message = "从检查点元数据提取参数路径；[*] 汇总数字位置。激活 shape 与执行顺序未知。" + message.replace("仅展示配置","无法执行前向")
    return render_report(args, name, config, modules, graphs, mode, reason + message, semantic_data=semantic_data)


def render_report(args, name, config, modules, graphs, mode, message, description=None, overview=None, semantic_data=None):
    if config.get("model_type")=="glm_moe_dsa" and graphs and overview is None:
        from modelviz_assets.glm_dsa_overview import from_trace
        details=(semantic_data or {}).get("graphs",[])
        result=from_trace(config,graphs,len(details))
        if result:
            root,overview=result
            semantic_data={**(semantic_data or {}),"graphs":[*details,root]}
            description="逐层 DSA 与索引复用 · 主干按实际前向子模块绘制，算子详情来自样例追踪。"
    if config.get("model_type") == "minimax_m3_vl" and graphs and overview is None:
        from modelviz_assets import minimax_m3
        if minimax_m3.matches(config):
            details = (semantic_data or {}).get("graphs", [])
            try:
                extra, overview = minimax_m3.build(config, list(graphs) + details)
            except (KeyError, ValueError, IndexError) as exc:
                message += f" 当前追踪与 MiniMax-M3 总览不匹配（{exc}）。"
            else:
                semantic_data = {**(semantic_data or {}), "graphs": details + extra}
                modules = {**modules, **{g["path"]: g["title"] for g in extra}}
                description = "源码架构总览 · 点击层号切换注意力和前馈结构，可从「整模数据流」查看样例前向。"
    payload = dict(name=name, config=config, modules=modules, graphs=graphs, mode=mode,
                   message=message,batch=args.batch,seq=args.seq,description=description,overview=overview)
    if semantic_data:
        payload["semantics"] = semantic_data
    encoded = json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    template = (ASSETS / "viewer.html").read_text("utf-8-sig")
    template = template.replace("/* REPORT_THEME */", (ASSETS / "report.css").read_text("utf8"))
    template = template.replace("/* FLOW_LAYOUT */", (ASSETS / "flow.js").read_text("utf8"))
    template = template.replace("/* ATTENTION_MAP */", (ASSETS / "attention_map.js").read_text("utf8"))
    template = template.replace("/* ATTENTION_CSS */", (ASSETS / "attention_map.css").read_text("utf8"))
    viz = (ASSETS / "viz-global.js").read_text("utf-8")
    template = template.replace("/* TOWER_RENDERER */", (ASSETS / "tower.js").read_text("utf8") if overview else "")
    html = template.replace("<!-- MODEL_PARAMETERS -->", parameter_panel(config)).replace("/* VIZ_RUNTIME */",viz).replace("/* MODEL_DATA */",encoded)
    return name, attach_vllm(html, config), mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="模型 ID、仓库/权重链接或本地配置路径")
    parser.add_argument("-o","--output", type=Path)
    parser.add_argument("--batch",type=int,default=1)
    parser.add_argument("--seq",type=int,default=8)
    parser.add_argument("--open",action="store_true")
    parser.add_argument("--trust-remote-code",action="store_true",help="允许执行模型仓库的自定义 Python 代码")
    args = parser.parse_args()
    if not args.source:
        args.source = input("Hugging Face 模型链接或本地路径 > ").strip().strip('"')
        args.open = True
    if min(args.batch,args.seq)<1 or not args.source:
        parser.error("模型来源、正整数 batch 和 seq 为必填项")
    name, html, mode = report(args)
    target = args.output or ROOT / "reports" / (re.sub(r"[^\w.-]+","_",name)+".html")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=target.parent,delete=False) as f:
        f.write(html)
    Path(f.name).replace(target)
    print(f"{mode} · {target.resolve()}")
    if args.open:
        webbrowser.open(target.resolve().as_uri())


if __name__ == "__main__":
    try:
        main()
    except (OSError,ValueError,ImportError) as exc:
        sys.exit(str(exc))


