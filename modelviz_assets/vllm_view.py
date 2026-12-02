"""Add the NVIDIA vLLM implementation view for exactly matching checkpoint configurations."""
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent
# Reviewed immutable checkpoint revisions and canonical configuration SHA-256.
CHECKPOINTS = {
    "KimiK3ForConditionalGeneration": ("moonshotai/Kimi-K3","c7945ea0e737dcaddd22c68ddb7639b1407c081c","2a5cb51c92f3b64e68f7670042e4d8cfff0acd4bcf1e3c5f7190d69609381de6"),
    "GlmMoeDsaForCausalLM": ("zai-org/GLM-5.3","ba32f8c19c8738e2c57c71798c601d477a7bf844","d497aba98135da3586209ba863e8e42eccf77a014811d0d3df812db9909c5d40"),
    "Glm5NextForConditionalGeneration": ("zai-org/GLM-5.3-Flash","46a050bec13002ad29ee795c16e61cf4fa3c4a9c","971457b1bd1079cdeecd67a27194357f87e598045282e4dffee5a981de95688f"),
    "DeepseekV4ForCausalLM": ("deepseek-ai/DeepSeek-V4-Pro","b5968e9190ef611bbf34a7229255be88a0e937c1","8b95ed969accf1a8645b40fdff0557984b81e96515ec2ec1f32239d31393faea"),
    "DeepseekV41ForCausalLM": ("deepseek-ai/DeepSeek-V4.1-Flash","314113f8a7dadb388215396ba5fbee2c610a04d6","d7637228d27528f6bd259781b5a27258068f50bf637c9c83aab784d81579669d"),
    "MiniMaxM3SparseForConditionalGeneration": ("MiniMaxAI/MiniMax-M3","8f11016727d9e05be3ca12d45ce8ad88ccb2bafe","f66870058ca47477f2c93539efde002bfc7fada1bded87e834befcdd0513e21b"),
    "MiniMaxM2ForCausalLM": ("MiniMaxAI/MiniMax-M2.5","36f171c15db66576b4b40a4011eb77fe9ac770c2","7a412463cc08102303e95aed5099cf1146e456bfebf7e67430f6dfa98a097e96"),
}


def schedule(c):
    n = c["num_hidden_layers"]
    dense = ["dense" if i < c.get("first_k_dense_replace",0) else "moe" for i in range(n)]
    if c.get("mlp_layer_types"):
        dense = ["dense" if x=="dense" else "moe" for x in c["mlp_layer_types"]]
    if "sparse_attention_config" in c:
        kinds = ["块稀疏" if x else "全注意力" for x in c["sparse_attention_config"]["sparse_attention_freq"]]
        dense = ["moe" if x else "dense" for x in c["moe_layer_freq"]]
    elif "layer_types" in c and "linear_attn_config" in c:
        kinds = ["KDA" if x=="linear_attention" else "DSA" for x in c["layer_types"]]
    elif "linear_attn_config" in c:
        kda = set(c["linear_attn_config"]["kda_layers"])
        kinds = ["KDA" if i+1 in kda else "MLA" for i in range(n)]
    elif "compress_ratios" in c:
        kinds = ["滑窗" if not r else "滑窗 + 压缩 KV ×"+str(r) for r in c["compress_ratios"][:n]]
    elif "indexer_types" in c:
        kinds = ["DSA · 新索引" if x=="full" else "DSA · 复用索引" for x in c["indexer_types"]]
    else:
        kinds = ["GQA"]*n
    assert len(kinds)==len(dense)==n
    return kinds, dense


def attach(html, config):
    arch = next((a for a in config.get("architectures",[]) if a in CHECKPOINTS),None)
    if not arch:
        return html
    name, rev, expected = CHECKPOINTS[arch]
    encoded = json.dumps(config,sort_keys=True,separators=(",",":"),ensure_ascii=False)
    if hashlib.sha256(encoded.encode()).hexdigest() != expected:
        return html
    maps = json.loads((ROOT/"vllm_map.json").read_bytes())
    c = config.get("text_config",config)
    kinds, ffn = schedule(c)
    data = dict(maps["models"][arch],pin=maps["revision"],arch=arch,name=name,revision=rev,
                kinds=kinds,ffn=ffn,config=c, images={})
    images = {"moe":"routed-experts","kda":"recurrent-state","engram":"ngram-lookup","pool":"keypool-selection","tail":"keypool-buffer"}
    for key,asset in images.items():
        if key in data["roles"]:
            data["images"][key] = "data:image/webp;base64,"+base64.b64encode((ROOT/"illustrations"/(asset+".webp")).read_bytes()).decode()
    script = (ROOT/"vllm_view.js").read_text("utf8")
    flow = (ROOT/"flow.js").read_text("utf8")
    operator = (ROOT/"vllm_operators.js").read_text("utf8")
    script = flow + "\n" + operator + "\n" + script
    if arch == "KimiK3ForConditionalGeneration":
        script = (ROOT/"viz-global.js").read_text("utf8") + "\n" + script
    widget = (ROOT/"vllm_view.html").read_text("utf8").replace("/* PAYLOAD */",json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")).replace("/* APPLICATION */",script)
    # Place after existing report scripts. Old reports may omit the closing body tag.
    at = html.lower().rfind("</body>")
    if at < 0:
        at = html.lower().rfind("</html>")
    return html[:at]+widget+html[at:] if at >= 0 else html+widget

