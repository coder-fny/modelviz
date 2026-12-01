# 在 ModelViz 中接入新模型

以下路径相对于包含 `modelviz.py` 的仓库根目录。如果从其他工作区调用，先解析本 skill 目录的真实路径；项目版位于仓库的 `.agents/skills/modelviz-architecture/`，向上三级可找到生成器。依赖安装见该仓库的 `README.md`。已有项目虚拟环境时直接运行，把示例 ID 换成目标 Hugging Face 仓库或本地配置目录，并按需把 `-o` 改成目标工作区的绝对路径。

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe modelviz.py deepseek-ai/DeepSeek-V4-Pro -o reports/deepseek-v4-pro.html
.\.venv\Scripts\python.exe -m unittest test_modelviz
```

**macOS**

```sh
./.venv/bin/python modelviz.py deepseek-ai/DeepSeek-V4-Pro -o reports/deepseek-v4-pro.html
./.venv/bin/python -m unittest test_modelviz
```

公开 CLI 会核对并按需更新当前环境的 Transformers 稳定版。生成后的 HTML 可离线打开。自定义 modeling 先审阅源码，按任务需要决定是否显式启用 `--trust-remote-code`。权重索引能说明参数层级；实际激活 shape 和执行顺序要从 forward 推导或追踪。

**已有报告作为绘图底稿。** 先读每个分支标注的来源。对于来自 Transformers 追踪、模型仓库参考实现或权重索引的部分，找到目标 vLLM 修订实际调用的类与函数，核对并更新该部分的节点、连线、shape 和出处，再发布 vLLM 版。某个 Ascend 算子已核对时，只将该结论用于对应后端和阶段。

| 要改什么 | 从哪里入手 |
|---|---|
| 新架构与适配条件 | `modelviz.py` 的 `report` 和 `modelviz_assets/references.py` 的 `reference_status`。核对相关配置、修订或源码指纹，再注册适配器。参考图与当前模型冲突时记录差异。 |
| 节点、边和子图 | 参照 `modelviz_assets/glm5_next.py` 或同族适配器。图有稳定的路径，节点指向子图，边用生产者、消费者和 shape 表示。多输入显式分边，例如 Router 的索引与权重、共享专家直连隐藏状态。 |
| 主干与布局 | `modelviz_assets/attention_map.js` 提供逐层分布、周期分解和分组框；`tower.js` 将各组嵌入真实主干；`flow.js` 和 `viewer.html` 渲染子图与交互。已有完整循环主干的接入可参考 GLM 或 `Kimi-K3-interactive.html`。新家族需要把实际逐层序列接入相应渲染器。 |
| 参数与缓存 | `modelviz_assets/parameters.py` 和 `kv_cache.py`。核对 head 数、每头维度、缓存 dtype、持有缓存的层及跨层共享条件。 |
| 报告与导出 | 修改生成器或相应模板，重新生成报告。预览时选至少一条跨模块路径，确认下钻到当前层的图；导出 PNG 时等待异步 SVG 布局与内嵌图片完成。 |

**核对两个容易混淆的口径。** Transformers 的输入可能是 `[B,S,H]`，服务后端可能打包成 `[T,H]`，其中 `T` 是本调度步的有效 token 数。TP/EP 图还需说明维度是全层还是单 rank。给 prefill/decode、融合算子和并行通信安排明确的生效条件；只有源码分派或运行记录足以支持时才连入该路径。
