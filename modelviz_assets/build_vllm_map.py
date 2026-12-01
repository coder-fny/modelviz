"""Rebuild the static call maps from the pinned checkout: python -m modelviz_assets.build_vllm_map <vllm repo>."""
import argparse
import ast
import json
import subprocess
from functools import lru_cache
from pathlib import Path

PIN = "08c86d27333cce0d8ac73c587e562394bf1ae0be"
HERE = Path(__file__).parent
K = "models/kimi_k3/nvidia/"
G = "models/glm5next/"
D = "models/deepseek_v32/"
V = "models/deepseek_v4/"
F = "models/deepseek_v41/"
M = "models/minimax_m3/"
M2 = "model_executor/models/minimax_m2.py"
D2 = "model_executor/models/deepseek_v2.py"


def module(file, cls, *methods):
    return (file, cls, methods or ("forward",))


def deepseek(version):
    folder = V if version == 4 else F
    model = folder + "nvidia/model.py"
    attn = folder + "attention.py"
    arch = "DeepseekV4ForCausalLM" if version == 4 else "DeepseekV41LLMForCausalLM"
    roles = {
        "model": module(model, "DeepseekV4Model"),
        "input": module(model, "DeepseekV4Model", "embed_input_ids"),
        "head": module(model, arch, "compute_logits"),
        "layer": module(model, "DeepseekV4DecoderLayer"),
        "attn": module(attn, "DeepseekV4Attention", "forward", "_prepare_and_attn", "_sparse_indexer_and_attn"),
        "kernel": module(folder+"nvidia/flashmla.py", "DeepseekV4FlashMLAAttention", "forward_mqa"),
        "index": module(attn, "DeepseekV4Indexer"),
        "cache": module(attn, "DeepseekV4Attention", "get_kv_cache_config"),
        "compress": module(folder+"compressor.py", "DeepseekCompressor"),
        "moe": module(V+"nvidia/model.py", "DeepseekV4MoE", "forward", "_forward_fused_moe"),
        "expert": module(V+"nvidia/model.py", "DeepseekV4MLP"),
    }
    if version == 41:
        roles.update(engram=module(F+"common/engram.py","Engram"),
                     share=module(attn,"DeepseekV4Attention","forward_kv"),
                     vision=module(F+"nvidia/vl_model.py","DeepseekV41ForCausalLM","embed_multimodal","embed_input_ids"))
        roles["moe41"] = module(model,"DeepseekV4MoE","forward_unfinalized")
    return roles


SPECS = {
    "KimiK3ForConditionalGeneration": {
        "model":module(K+"model.py","KimiLinearModel"), "input":module(K+"model.py","KimiLinearModel","embed_input_ids"),
        "head":module(K+"model.py","KimiLinearForCausalLM","compute_logits"),
        "layer":module(K+"model.py","KimiDecoderLayer","forward","_pre_attn_norm","_post_attn_norm"),
        "kda":module(K+"kda.py","KimiK3DeltaAttention","forward","_forward"),
        "attn":module(K+"mla.py","MultiHeadLatentAttention","forward","_attention"),
        "cache":module(K+"mla.py","MultiHeadLatentAttention","get_kv_cache_config"),
        "moe":module(K+"model.py","KimiMoE"), "dense":module(K+"model.py","KimiMLP"),
        "latent":module(K+"latent_moe_runner.py","LatentMoERunner"),
        "vision":module(K+"model.py","KimiK3ForConditionalGeneration","embed_multimodal","_project_encoder_features"),
    },
    "GlmMoeDsaForCausalLM": {
        "input":module(D+"nvidia/model.py","DeepseekV32Model","embed_input_ids"),
        "model":module(D+"nvidia/model.py","DeepseekV32Model"), "layer":module(D+"nvidia/model.py","DeepseekV32DecoderLayer"),
        "attn":module(D+"attention.py","DeepseekV32Attention"), "head":module(D2,"DeepseekV2ForCausalLM","compute_logits"),
        "moe":module(D2,"DeepseekV2MoE"), "dense":module(D2,"DeepseekV2MLP"),
    },
    "Glm5NextForConditionalGeneration": {
        "model":module(G+"common/model.py","Glm5NextModel"), "input":module(G+"common/model.py","Glm5NextModel","embed_input_ids"),
        "head":module(G+"common/model.py","Glm5NextForCausalLM","compute_logits"),
        "layer":module(G+"common/model.py","Glm5NextDecoderLayer","forward","hc_pre","hc_post","hc_fused_post_pre"),
        "attn":module("model_executor/layers/mla.py","MultiHeadLatentAttentionWrapper"),
        "dispatch":module(G+"common/attention.py","Glm5NextMLAAttention"), "kda":module(G+"common/kda.py","Glm5NextLinearAttention","forward","_forward"),
        "index":module(G+"common/attention.py","Indexer"), "pool":module(G+"nvidia/sparse_indexer.py","SparseAttnIndexerKpool","forward_cuda"),
        "cache":module(G+"common/attention.py","Glm5NextIndexerCache","get_kv_cache_config"),
        "tail":module(G+"common/attention.py","Glm5NextTailCache","get_kv_cache_config"),
        "moe":module(G+"common/model.py","Glm5NextMoE"), "dense":module(G+"common/model.py","Glm5NextMLP"),
        "vision":module(G+"common/multimodal.py","Glm5NextVisionTransformer"),
    },
    "DeepseekV4ForCausalLM":deepseek(4),
    "DeepseekV41ForCausalLM":deepseek(41),
    "MiniMaxM3SparseForConditionalGeneration":{
        "model":module(M+"nvidia/model.py","MiniMaxM3Model"), "input":module(M+"nvidia/model.py","MiniMaxM3Model","embed_input_ids"),
        "head":module(M+"nvidia/model.py","MiniMaxM3SparseForCausalLM","compute_logits"),
        "layer":module(M+"nvidia/model.py","MiniMaxM3DecoderLayer","forward","forward_input_norm","forward_after_input_norm"),
        "attn":module(M+"nvidia/model.py","MiniMaxM3Attention"), "sparse":module(M+"nvidia/model.py","MiniMaxM3SparseAttention"),
        "index":module(M+"common/indexer.py","MiniMaxM3Indexer"), "moe":module(M+"nvidia/model.py","MiniMaxM3MoE"),
        "dense":module(M+"nvidia/model.py","MiniMaxM3MLP"), "cache":module(M+"nvidia/model.py","MiniMaxM3SparseAttention","get_kv_cache_config"),
        "vision":module(M+"common/vision_tower.py","MiniMaxVLVisionTransformer"),
    },
    "MiniMaxM2ForCausalLM":{
        "model":module(M2,"MiniMaxM2Model"), "input":module(M2,"MiniMaxM2Model","embed_input_ids"),
        "head":module(M2,"MiniMaxM2ForCausalLM","compute_logits"), "layer":module(M2,"MiniMaxM2DecoderLayer"),
        "attn":module(M2,"MiniMaxM2Attention"), "moe":module(M2,"MiniMaxM2MoE"),
        "cache":module("model_executor/layers/attention/attention.py","Attention","get_kv_cache_config"),
    }
}


def call_sites(method):
    """Collect actual invocations with lexical branch guards and assignment destinations."""
    rows = []
    def visit(node, guards=(), target=""):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        if isinstance(node, ast.If):
            cond = ast.unparse(node.test)
            for child in node.body:
                visit(child, (*guards, cond))
            for child in node.orelse:
                visit(child, (*guards, "else "+cond))
            return
        if isinstance(node, ast.IfExp):
            guard = ast.unparse(node.test)
            visit(node.body, (*guards, guard), target)
            visit(node.orelse, (*guards, "else "+guard), target)
            return
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            dest = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if node.value:
                visit(node.value, guards, ast.unparse(dest))
            return
        if isinstance(node, ast.Return):
            if node.value:
                visit(node.value, guards, "return")
            return
        if isinstance(node, ast.Call):
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                visit(arg, guards)
            fn = ast.unparse(node.func)
            if "(" not in fn and fn not in {"len","int","bool","isinstance","getattr","range","super","zip","enumerate","tuple","list","dict","str","ValueError","RuntimeError","NotImplementedError"}:
                args = [a.id for a in [*node.args, *(k.value for k in node.keywords)] if isinstance(a, ast.Name)]
                rows.append([node.lineno, fn, args, target, list(guards)])
            return
        for child in ast.iter_child_nodes(node):
            visit(child, guards, target)
    for stmt in method.body:
        visit(stmt)
    return rows


def build(repo):
    @lru_cache(None)
    def classes(file):
        return {c.name:c for c in ast.parse((repo/"vllm"/file).read_bytes()).body if isinstance(c, ast.ClassDef)}
    registry = (repo/"vllm/model_executor/models/registry.py").read_text("utf8").splitlines()
    result = {}
    for arch, spec in SPECS.items():
        roles = {}
        for key, (file, cls, roots) in spec.items():
            methods = {f.name:f for f in classes(file)[cls].body if isinstance(f,ast.FunctionDef)}
            pending, items = list(roots), {}
            while pending:
                name = pending.pop(0)
                if name in items:
                    continue
                fn = methods[name]
                sites = call_sites(fn)
                items[name] = {"lines":[fn.lineno,fn.end_lineno],"calls":sites}
                for _, callee, *_ in sites:
                    child = callee.removeprefix("self.")
                    if callee.startswith("self.") and child in methods and child not in items:
                        pending.append(child)
            roles[key] = {"file":"vllm/"+file,"cls":cls,"entry":roots[0],"methods":items}
        line = next(i for i,s in enumerate(registry,1) if '"'+arch+'":' in s)
        result[arch] = {"registry":line,"roles":roles}
    return {"revision":PIN,"models":result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout",type=Path)
    args = parser.parse_args()
    commit = subprocess.check_output(["git","-C",str(args.checkout),"rev-parse","HEAD"],text=True).strip()
    if commit != PIN:
        parser.error("Checkout must match "+PIN)
    (HERE/"vllm_map.json").write_text(json.dumps(build(args.checkout),ensure_ascii=False,separators=(",",":"))+"\n","utf8")

