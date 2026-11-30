"""Offline regressions for reviewed adapters. Run with python -m unittest test_modelviz."""
import unittest
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from modelviz_assets import glm5_next
from modelviz_assets import deepseek_v41
from modelviz_assets.deepseek_overview import overview
from modelviz_assets.references import reference_status
from modelviz_assets.parameters import parameter_panel


class LayerMapTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to run the viewer's JavaScript")
    def test_layer_map_uses_decoder_schedule_and_instantiated_attention(self):
        source = (Path(__file__).parent / "modelviz_assets/attention_map.js").read_text("utf8")
        checks = """
const assert=require('node:assert/strict');
const step={model_type:'step3p5',num_hidden_layers:2,num_nextn_predict_layers:1,num_attention_heads:64,
    layer_types:['full_attention','sliding_attention','sliding_attention'],
    attention_other_setting:{attention_type:'sliding_attention',num_attention_heads:96}};
assert.deepEqual(reportAttention({config:step}), ['全注意力 · 64 头','滑窗注意力 · 96 头']);
const v4={model_type:'deepseek_v4',num_hidden_layers:2,compress_ratios:[128,4,0]};
assert.deepEqual(reportAttention({config:v4,overview:{}}), ['滑窗 + HCA（128:1）','滑窗 + CSA（4:1）']);
const config={model_type:'deepseek_v32',num_hidden_layers:1};
const modules={'model.layers.0':'DeepseekV32DecoderLayer','model.layers.0.self_attn':'DeepseekV32Attention'};
assert.deepEqual(reportAttention({config,modules}),[]);
modules['model.layers.0.self_attn.indexer']='DeepseekV32Indexer';
assert.deepEqual(reportAttention({config,modules}),['MLA + DSA 稀疏索引']);
"""
        subprocess.run([shutil.which("node"), "-"], input=(source + checks).encode("utf8"), check=True)


class KVCacheTests(unittest.TestCase):
    def test_glm_flash_fixed_states_are_amortized_once(self):
        from modelviz_assets.kv_cache import cache_panel, glm_kda_states
        text = dict(num_hidden_layers=45, layer_types=["linear_attention"]*34+["deepseek_sparse_attention"]*11,
                    indexer_types=["full"]*45, kv_lora_rank=512, qk_rope_head_dim=0, index_head_dim=128,
                    linear_attn_config=dict(num_heads=64, head_dim=128, short_conv_kernel_size=4))
        cfg = dict(model_type="glm5_next", text_config=text)
        self.assertEqual([size for _,size in glm_kda_states(cfg)], [142606336, 6684672])
        html = cache_panel(cfg)
        self.assertIn("53,366.00 字节/token", html)
        self.assertIn("16,918 字节</output>", html)
        text["linear_attn_config"] = dict(num_heads=2, head_dim=8, short_conv_kernel_size=3)
        self.assertEqual([size for _,size in glm_kda_states(cfg)], [34*512, 34*288])
        self.assertEqual(glm_kda_states(dict(model_type="glm_moe_dsa")), [])

    def test_gqa_counts_kv_heads(self):
        from modelviz_assets.kv_cache import cache_panel
        html = cache_panel(dict(model_type="minimax_m2", num_hidden_layers=62,
                                num_attention_heads=48, num_key_value_heads=8, head_dim=128))
        self.assertIn("253,952.00 字节/token", html)

    def test_hybrid_fixed_state_shapes(self):
        from modelviz_assets.kv_cache import fixed_states
        def sizes(c):
            return [n for _, n in fixed_states(c)]
        kimi = dict(num_hidden_layers=3, linear_attn_config=dict(full_attn_layers=[2], kda_layers=[1,3],
                    num_heads=4, head_dim=8, short_conv_kernel_size=3))
        self.assertEqual(sizes(dict(model_type="kimi_k3", text_config=kimi)), [2048, 1152])
        kimi["linear_attn_config"]["kda_layers"] = [1, 2]
        with self.assertRaises(ValueError):
            sizes(dict(model_type="kimi_linear", **kimi))
        qwen = dict(model_type="qwen3_next", num_hidden_layers=4, full_attention_interval=2,
                    linear_num_key_heads=2, linear_key_head_dim=4, linear_num_value_heads=6,
                    linear_value_head_dim=8, linear_conv_kernel_dim=3)
        self.assertEqual(sizes(qwen), [1536, 768])
        qwen.update(model_type="qwen4_exp_text", ple_layer_ids=[1], ngram_size=3, hc_count=2,
                    hidden_size=12, ple_conv_kernel_size=2)
        self.assertEqual(sizes(dict(text_config=qwen)), [1536, 768, 16, 144])
        nvidia = dict(model_type="nemotron_h", hybrid_override_pattern="M*-EM", mamba_num_heads=2,
                      mamba_head_dim=4, ssm_state_size=8, n_groups=1, conv_kernel=3)
        self.assertEqual(sizes(nvidia), [512, 288])
        nvidia["layers_block_type"]=["linear_attention","full_attention","mlp","moe","linear_attention"]
        self.assertEqual(sizes(nvidia), [512, 288])
        self.assertEqual(sizes(dict(model_type="minicpm_sala", head_dim=8, num_attention_heads=4,
                              mixer_types=["minicpm4","lightning-attn"])), [1024])

    def test_compressor_states_and_engram_sharing(self):
        from modelviz_assets.kv_cache import cache_panel, fixed_states
        t = dict(compress_ratios=[0,4,128,4], num_hidden_layers=3, head_dim=8, index_head_dim=2)
        self.assertEqual([n for _,n in fixed_states(dict(model_type="deepseek_v4", **t))], [1024,256,8192])
        t.update(compress_ratios=[1,2,2], kv_source_layer_ids=[0,1], index_source_layer_ids=[0,1,2],
                 engram_layer_ids=[1,2], sliding_window=2)
        cfg = dict(model_type="deepseek_v41", text_config=t)
        self.assertEqual([n for _,n in fixed_states(cfg)], [128])
        self.assertIn('data-factor="8" data-ratio="1" data-window="0">Engram', cache_panel(cfg))

    def test_encoder_length_and_sliding_window(self):
        from modelviz_assets.kv_cache import cache_panel, cache_terms
        t5 = dict(model_type="t5", num_heads=2, d_kv=4, num_layers=3)
        self.assertIn('data-encoder="96"', cache_panel(t5))
        self.assertNotIn("<input", cache_panel(dict(t5, architectures=["T5EncoderModel"])))
        self.assertNotIn("<input", cache_panel(dict(model_type="bart", architectures=["BartForSequenceClassification"])))
        mistral = dict(model_type="mistral", num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                       num_hidden_layers=3, sliding_window=16)
        self.assertEqual(cache_terms(mistral)[0][0][1:], (3,32,1,15))

    def test_compressed_cache_counts_owners_and_complete_groups(self):
        from modelviz_assets.kv_cache import cache_terms
        terms, _ = cache_terms(dict(model_type="deepseek_v41", text_config=dict(
            num_hidden_layers=4, head_dim=8, sliding_window=2, compress_ratios=[0,2,2,2,1],
            index_head_dim=4, kv_source_layer_ids=[1], index_source_layer_ids=[1,3])))
        def size(s):
            return sum(2*l*d*(min(w,s) if w else s//r) for _,l,d,r,w in terms)
        self.assertEqual([size(s) for s in range(1,5)], [64,152,152,176])

    def test_encoder_and_unknown_model(self):
        from modelviz_assets.kv_cache import cache_panel
        self.assertIn("无需逐 token",cache_panel(dict(model_type="bert")))
        self.assertIn("尚不能确定",cache_panel(dict(model_type="custom",num_attention_heads=8)))


class ParameterPanelTests(unittest.TestCase):
    def test_branch_dimensions_and_routing(self):
        config = glm_fixture()
        config["text_config"]["n_shared_experts"] = 0
        panel = parameter_panel(config)
        self.assertIn('title="text_config.hidden_size"><dt>隐藏维度</dt><dd>12', panel)
        self.assertIn('title="vision_config.hidden_size"><dt>隐藏维度</dt><dd>8', panel)
        self.assertIn('共享专家数</dt><dd>0', panel)
        self.assertIn('每 token 选用的路由专家</dt><dd>2', panel)

    def test_aliases_and_missing_config(self):
        panel = parameter_panel(dict(n_layer=12, n_embd=768, max_length=20, top_k=50))
        self.assertIn('层数</dt><dd>12', panel)
        self.assertIn('隐藏维度</dt><dd>768', panel)
        self.assertNotIn('位置数', panel)
        self.assertNotIn('专家', panel)
        self.assertIn('&lt;custom&gt;', parameter_panel(dict(model_type='<custom>')))

    def test_indexer_topk_is_separate_from_router_and_sampling(self):
        config = dict(index_topk=512, candidate_topk_blocks=2048, num_experts_per_tok=8, top_k=50)
        panel = parameter_panel(dict(text_config=config))
        self.assertIn('title="text_config.index_topk"><dt>注意力索引器 Top-k</dt><dd>512', panel)
        self.assertIn('索引器候选块 Top-k</dt><dd>2,048', panel)
        self.assertIn('每 token 选用的路由专家</dt><dd>8', panel)
        self.assertNotIn('索引器', parameter_panel(dict(top_k=50, topk_group=4, num_experts_per_tok=8)))
        self.assertIn('title="indexer_config.top_k"', parameter_panel(dict(indexer_config={"top_k": 32})))

    def test_qsa_topk_counts_complete_compressed_blocks(self):
        config = dict(model_type="qwen4_exp_text", indexer_budget=2048, indexer_compress_ratio=4)
        panel = parameter_panel(dict(text_config=config))
        self.assertIn('索引器 Top-k（压缩块）</dt><dd>512', panel)
        self.assertIn('索引器预算（token）</dt><dd>2,048', panel)
        self.assertNotIn('压缩块', parameter_panel(dict(config, indexer_compress_ratio=0)))

    def test_latent_dimensions_and_zero_based_vision_features(self):
        panel = parameter_panel(dict(text_config=dict(kv_lora_rank=512, routed_expert_hidden_size=3584),
                                     vision_config=dict(deepstack_visual_indexes=[0, 8, 16])))
        for key, value in (("KV 低秩维度", "512"), ("路由专家输入维度", "3,584"),
                           ("DeepStack 视觉特征层（从 0 开始）", "0 / 8 / 16")):
            self.assertIn(f"{key}</dt><dd>{value}", panel)


def glm_fixture():
    text = dict(hidden_size=12, hc_mult=4, num_hidden_layers=2, vocab_size=100,
                layer_types=["linear_attention", "deepseek_sparse_attention"],
                mlp_layer_types=["dense", "sparse"], linear_attn_config=dict(num_heads=2, head_dim=4),
                num_attention_heads=2, qk_head_dim=4, v_head_dim=4, q_lora_rank=4, kv_lora_rank=4,
                num_experts_per_tok=2, n_routed_experts=4, moe_intermediate_size=8,
                intermediate_size=16, n_shared_experts=1)
    vision = dict(hidden_size=8, spatial_merge_size=2, in_channels=3, temporal_patch_size=2,
                  patch_size=2, depth=1, out_hidden_size=12, num_heads=2)
    return dict(model_type="glm5_next", text_config=text, vision_config=vision)


class DiagramTests(unittest.TestCase):
    def setUp(self):
        self.config = glm_fixture()
        _, self.graphs = glm5_next.build(self.config)
        self.paths = {g["path"]: g for g in self.graphs}

    def test_selected_layer_controls_panels(self):
        layers = overview(self.config, self.graphs)["layers"]
        self.assertEqual([[self.graphs[i]["path"] for i in layer["panels"]] for layer in layers],
                         [["dense"], ["expert", "moe"]])

    def test_reject_invented_module(self):
        glm5_next.validate_decoder(self.graphs)
        self.paths["layers.1"]["nodes"][1][0] = "hc_pre"
        with self.assertRaisesRegex(ValueError, "模块名称"):
            glm5_next.validate_decoder(self.graphs)

    def test_reject_disconnected_calls(self):
        graph = self.paths["layers.0"]
        graph["edges"] = [e for e in graph["edges"] if e[:2] != (1, 8)]
        with self.assertRaisesRegex(ValueError, "数据流"):
            glm5_next.validate_decoder(self.graphs)

    def test_reject_wrong_boundary_shape(self):
        self.paths[""]["edges"][3] = (3, 4, "[B, S, 12]")
        with self.assertRaisesRegex(ValueError, "入口 shape"):
            overview(self.config, self.graphs)

    def test_reject_broken_link(self):
        self.paths["layers.0"]["nodes"][1][1] = len(self.graphs)
        with self.assertRaisesRegex(ValueError, "子图引用"):
            overview(self.config, self.graphs)

    def test_hc_outputs_match_transformers(self):
        import torch
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextHyperConnection
        cfg = SimpleNamespace(hidden_size=12, hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=2,
                              rms_norm_eps=1e-5)
        with torch.device("meta"):
            mod = Glm5NextTextHyperConnection(cfg)
            outputs = mod(torch.empty(2, 3, 4, 12))
        for path in ("hc.attention", "hc.ffn"):
            edges = {(a, b): shape for a, b, shape in self.paths[path]["edges"]}
            for edge, tensor in zip([(5, 7), (6, 7), (3, 4)], outputs, strict=True):
                self.assertEqual(edges[edge].replace("B", "2").replace("S", "3"), str(list(tensor.shape)))

    def test_kda_gate_and_convolution_labels_match_forward(self):
        import torch
        from transformers.models.glm5_next import modeling_glm5_next as impl
        cfg = SimpleNamespace(hidden_size=12, linear_num_heads=2, linear_head_dim=4,
                              linear_conv_kernel_dim=4, hidden_act="silu", rms_norm_eps=1e-5,
                              linear_lower_bound=-5.0, layer_types=["linear_attention"])
        layer = impl.Glm5NextTextLinearAttention(cfg, 0).eval()
        observed = {}
        def capture_gate(module, args):
            observed["z"] = args[1].shape
        hook = layer.o_norm.register_forward_pre_hook(capture_gate)
        try:
            with torch.no_grad(), patch.object(impl, "causal_conv1d_fn", wraps=impl.causal_conv1d_fn) as conv, patch.object(
                    impl, "chunk_kimi_delta_attention", wraps=impl.chunk_kimi_delta_attention) as kda:
                out = layer(torch.randn(2, 3, 12))
        finally:
            hook.remove()
        graph = self.paths["layers.0.attention"]
        labels = {(a,b): s.replace("B", "2").replace("S", "3") for a,b,s in graph["edges"]}
        self.assertEqual(labels[1,2], str(list(conv.call_args.args[0].shape)))
        for key, edge, symbol in [("g",(3,5),"g"), ("beta",(4,5),"β")]:
            self.assertEqual(labels[edge], symbol + " " + str(list(kda.call_args.kwargs[key].shape)))
        self.assertEqual(labels[6,7], "z " + str(list(observed["z"])))
        self.assertEqual(labels[9,10], str(list(out.shape)))

    def test_same_family_with_unreviewed_config(self):
        self.assertFalse(reference_status(self.config, Path("config.json"), ".", {})[0])

    def test_changed_implementation_with_same_config(self):
        import hashlib
        import json
        digest = hashlib.sha256(json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with TemporaryDirectory() as temp:
            impl = Path(temp) / "model.py"
            impl.write_text("changed", "utf8")
            with patch("modelviz_assets.references.GLM_CONFIG", digest), patch(
                    "modelviz_assets.references.implementation", return_value=impl):
                self.assertFalse(reference_status(self.config, impl, ".", {})[0])


class DeepSeekHCTests(unittest.TestCase):
    def test_compression_and_indexer_are_layer_specific(self):
        config = dict(model_type="deepseek_v4", num_hidden_layers=3, hidden_size=12, hc_mult=4,
                      vocab_size=100, compress_ratios=[128, 4, 0, 128], num_attention_heads=2,
                      head_dim=8, q_lora_rank=4, o_groups=2, o_lora_rank=4, num_experts_per_tok=2,
                      moe_intermediate_size=8, n_routed_experts=4, num_hash_layers=0,
                      index_n_heads=4, index_head_dim=2, index_topk=9)
        _, graphs = deepseek_v41.build(config)
        by_path = {g["path"]: g for g in graphs}
        def children(path):
            return {graphs[i]["path"] for _, i in by_path[path]["nodes"] if i is not None}
        self.assertEqual(children("layers.0.attention"), {"compressor.128"})
        self.assertEqual(children("layers.1.attention"), {"compressor.4", "csa.indexer"})
        self.assertEqual(children("layers.2.attention"), set())
        self.assertEqual(children("csa.indexer"), {"csa.index_keys"})
        self.assertIn((3, 5, "[B, C, 8, 2]"), by_path["csa.index_keys"]["edges"])
        self.assertIn((3, 5, "[B, C, 8, 8]"), by_path["compressor.4"]["edges"])
        self.assertIn("min(C, 9)", by_path["csa.indexer"]["note"])
        self.assertEqual(len(overview(config, graphs)["layers"]), 3)

    def test_decoder_links_and_coefficient_sources(self):
        text = dict(num_hidden_layers=2, hidden_size=12, hc_mult=3, vocab_size=100,
                    compress_ratios=[0, 0], num_attention_heads=2, head_dim=4, q_lora_rank=4,
                    o_groups=2, o_lora_rank=4, num_experts_per_tok=2, moe_intermediate_size=8,
                    n_routed_experts=4, num_hash_layers=0, dspark_target_layer_ids=[1],
                    engram_max_ngram_size=2, engram_n_heads=2, engram_head_dim=4, dspark_block_size=3)
        for config in (dict(text, model_type="deepseek_v4"),
                       dict(model_type="deepseek_v41", text_config=text,
                            vision_config=dict(hidden_size=8, patch_size=2, downsample_ratio=2))):
            _, graphs = deepseek_v41.build(config)
            tower = overview(config, graphs)
            by_path = {g["path"]: g for g in graphs}
            for layer in tower["layers"]:
                block = graphs[layer["graph"]]
                for i, name in ((1,"hc.pre_norm"), (3,"hc.post"), (4,"hc.pre_norm"), (6,"hc.post")):
                    self.assertEqual(graphs[block["nodes"][i][1]]["path"], name)
                for a,b,s in block["edges"]:
                    if s.startswith(("post ", "comb ")):
                        path = graphs[block["nodes"][a][1]]["path"]
                        self.assertEqual(path, "hc.pre_norm" if config["model_type"]=="deepseek_v4" else "hc.mixes")
                        self.assertIn(b, (3, 6))
            self.assertIn((4,5,"[B, S, 3, 3]"), by_path["hc.post"]["edges"])
            self.assertIn((4,5,"[B, S, 15]"), by_path["hc.mixes"]["edges"])
            if config["model_type"]=="deepseek_v41":
                self.assertIn((8,4,"attn_pre [B, S, 3]"), block["edges"])
                self.assertIn((9,7,"pre_mix [B, S, 3]"), block["edges"])


class ModuleSemanticsTests(unittest.TestCase):
    def test_minimax_m25_attention_preserves_head_counts(self):
        from modelviz_assets.minimax_m2 import build
        _, graphs = build(dict(hidden_size=3072, intermediate_size=1536, num_attention_heads=48,
                               num_key_value_heads=8, head_dim=128, rotary_dim=64, num_local_experts=256,
                               num_experts_per_tok=8, num_hidden_layers=1, vocab_size=128))
        att = next(g for g in graphs if g["path"] == "layers.0.attention")
        self.assertIn("Q RMSNorm → 分头 → 部分 RoPE（64/128 维）", att["nodes"][2][0])
        gqa = graphs[att["nodes"][6][1]]
        self.assertIn((1, 3, "[B, 8, S, 128]"), gqa["edges"])
        self.assertIn((8, 9, "[B, S, 48, 128]"), gqa["edges"])

    def test_minimax_m3_overview_keeps_trace_and_separates_layer_types(self):
        from modelviz_assets.minimax_m3 import build
        text = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                    head_dim=4, num_local_experts=8, num_experts_per_tok=2, vocab_size=32,
                    dense_intermediate_size=32, intermediate_size=8, shared_intermediate_size=8,
                    moe_layer_freq=[0,1], sparse_attention_config=dict(sparse_attention_freq=[0,1],
                    sparse_num_index_heads=2, sparse_index_dim=4, sparse_block_size=8, sparse_topk_blocks=2))
        vision = dict(hidden_size=4,num_channels=3,num_hidden_layers=2,patch_size=2,
                      img_token_compression_config=dict(spatial_merge_size=2,temporal_patch_size=2))
        paths = ["","lm_head","model.language_model.norm","model.language_model.embed_tokens"]
        for i in range(2):
            paths.extend(f"model.language_model.layers.{i}.{suffix}" for suffix in
                         ("input_layernorm","post_attention_layernorm","self_attn.q_proj","self_attn.k_proj",
                          "self_attn.v_proj","self_attn.o_proj"))
        trace = [dict(path=p,nodes=[],edges=[]) for p in paths]
        extra,tower=build(dict(text_config=text,vision_config=vision),trace)
        all_graphs=trace+extra
        self.assertEqual(all_graphs[tower["root"]]["path"],"m3.overview")
        self.assertEqual([[all_graphs[j]["path"] for j in l["panels"]] for l in tower["layers"]],
                         [["dense"],["expert","moe"]])
        for i in range(2):
            att=next(g for g in extra if g["path"]==f"layers.{i}.attention")
            self.assertEqual(any(all_graphs[j]["path"]=="indexer" for _,j in att["nodes"] if j is not None),bool(i))

    def test_two_families_and_unmatched_implementations(self):
        import torch.nn as nn
        from transformers.models.llama.modeling_llama import LlamaConfig, LlamaMLP
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3MLP
        from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNorm
        from modelviz_assets.semantics import module_semantics

        model = nn.Module()
        model.first = LlamaMLP(LlamaConfig(hidden_size=8, intermediate_size=16, num_attention_heads=2, num_key_value_heads=2))
        model.second = Qwen3MLP(Qwen3Config(hidden_size=8, intermediate_size=32, num_attention_heads=2, num_key_value_heads=2))
        model.different_norm = Qwen3NextRMSNorm(8)
        model.fake = type("Qwen3MLP", (nn.Identity,), {})()
        notes = module_semantics(model, [])["notes"]
        self.assertEqual(notes["first"], notes["second"])
        self.assertNotIn("different_norm", notes)
        self.assertNotIn("fake", notes)
        self.assertIn("32", notes["second.up_proj"]["note"])

    def test_kimi_linear_and_glm_share_kda_with_actual_gate_variant(self):
        from transformers.models.kimi_linear.modeling_kimi_linear import KimiLinearDeltaAttention
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextLinearAttention
        from modelviz_assets.semantics import module_semantics

        cfg = SimpleNamespace(hidden_size=12, linear_num_heads=2, linear_head_dim=4,
                              linear_conv_kernel_dim=3, hidden_act="silu", rms_norm_eps=1e-5,
                              linear_lower_bound=-5.0, layer_types=["linear_attention"])
        for cls, formula in [(KimiLinearDeltaAttention, "softplus"), (Glm5NextTextLinearAttention, "sigmoid(u)")]:
            trace = [{"path": "", "nodes": [], "edges": []}]
            result = module_semantics(cls(cfg, 0), trace)
            details = result["graphs"]
            self.assertEqual(result["notes"][""]["detail"], details[0]["path"])
            self.assertIn("[B, 24, S]", [s for _, _, s in details[0]["edges"]])
            forget = next(g for g in details if g["path"].endswith("::kda.forget"))
            self.assertTrue(any(formula in text for text, _ in forget["nodes"]))
            self.assertTrue(all(child is None or 1 <= child <= len(details)
                                for g in details for _, child in g["nodes"]))


if __name__ == "__main__":
    unittest.main()
