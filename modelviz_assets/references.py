"""Resolve a reviewed diagram against its config and reference implementation."""
import hashlib
import json
from importlib.metadata import PackageNotFoundError
from .glm5_next import implementation

# Canonical config digest -> official repo, immutable revision, source file digests.
V4 = {"inference/model.py": "ce962f1face79d4f633d36436576214057a7e11443c9789935e1deb5c6cd1d71"}
REFERENCES = {
    "8b95ed969accf1a8645b40fdff0557984b81e96515ec2ec1f32239d31393faea": (
        "deepseek-ai/DeepSeek-V4-Pro", "b5968e9190ef611bbf34a7229255be88a0e937c1", V4),
    "6f27f527422d9a044acdd01017fb82c2c801dce8f26c40958741522b5377dd6a": (
        "deepseek-ai/DeepSeek-V4-Flash", "60d8d70770c6776ff598c94bb586a859a38244f1", V4),
    "d7637228d27528f6bd259781b5a27258068f50bf637c9c83aab784d81579669d": (
        "deepseek-ai/DeepSeek-V4.1-Flash", "314113f8a7dadb388215396ba5fbee2c610a04d6",
        {"inference/model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
         "inference/vision.py": "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c"}),
    "7a412463cc08102303e95aed5099cf1146e456bfebf7e67430f6dfa98a097e96": (
        "MiniMaxAI/MiniMax-M2.5", "36f171c15db66576b4b40a4011eb77fe9ac770c2",
        {"modeling_minimax_m2.py": "99b170a2911b830a5b3f77262d5ea0d4a658d9ffb393cbe7c2b1bf87e2b0b818"}),
    "2a5cb51c92f3b64e68f7670042e4d8cfff0acd4bcf1e3c5f7190d69609381de6": (
        "moonshotai/Kimi-K3", "c7945ea0e737dcaddd22c68ddb7639b1407c081c",
        {"modeling_kimi_linear.py": "9e3564c70ac21854ce5a090cc946c5dc76b70d1050ef50840449181a20fff44a"}),
}
GLM_CONFIG = "971457b1bd1079cdeecd67a27194357f87e598045282e4dffee5a981de95688f"
GLM_SOURCE = "39b3b1125db9ab2f4cc284af77bbbfca334ed6ab9994c1cdb85a9156db87730d"
FAMILIES = {"deepseek_v4", "deepseek_v41", "minimax_m2", "glm5_next", "kimi_k3"}


def source_digest(path):
    return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()


def reference_status(config, path, source, options):
    """Return (can use adapter, reason to show when falling back)."""
    data = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(data.encode()).hexdigest()
    if digest == GLM_CONFIG:
        try:
            if source_digest(implementation()) == GLM_SOURCE:
                return True, ""
        except (PackageNotFoundError, OSError, UnicodeError):
            pass
        return False, "本地 Transformers 的 GLM 实现与适配依据不匹配。"
    if digest not in REFERENCES:
        reason = "此配置尚未与专用图的参考实现核对。" if config.get("model_type") in FAMILIES else ""
        return False, reason
    repo, commit, files = REFERENCES[digest]
    # locate() returns revision/subfolder only for Hub downloads.
    pinned = (bool(options) and not options.get("subfolder") and source == repo
              and path.parent.name == commit and path.parent.parent.name == "snapshots")
    for filename, expected in files.items():
        impl = path.parent / filename
        if pinned and not impl.exists():
            continue
        try:
            if source_digest(impl) == expected:
                continue
        except (OSError, UnicodeError):
            pass
        return False, f"无法确认 {filename} 与已适配源码一致。"
    return True, ""
