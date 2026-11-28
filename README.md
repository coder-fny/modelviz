# ModelViz

从 Hugging Face 模型链接或本地 `config.json` 生成可离线打开的交互架构图。点击层号查看该层使用的注意力类型，点击模块展开内部运算，沿数据流线读取张量形状。图中的 B 表示批大小，S 表示序列长度。

## 效果预览

**DeepSeek-V4.1-Flash 架构总览。** 图中选中层号 14；带星号的 1 和 14 是含 Engram 的两层。切换层号时，下方主图会同步更新。

![DeepSeek-V4.1-Flash 的混合注意力逐层分布，以及层号 14 的语言主干和 MoE 专家结构](docs/images/deepseek-layer-overview.png)

<details>
<summary>查看点击 hc_post 后的模块详情</summary>

子层输出经 `post` 分配到四路，原残差经 `comb` 加权混合，两条分支相加后输出形状为 `[B, S, 4, 5120]`。

![hc_post 内部运算，两条残差分支的输入输出形状标在数据流线上](docs/images/deepseek-hc-post.png)

</details>

## 在 Windows 上运行

安装 Python 3.12 后，在项目目录的 PowerShell 中运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-modelviz.txt
.\.venv\Scripts\python modelviz.py deepseek-ai/DeepSeek-V4.1-Flash --open
```

以后可以双击 `ModelViz.cmd` 输入模型链接。启动器会检查并更新本地 Transformers，HTML 输出在 `reports/`。

## 读图与模型支持

DeepSeek、GLM、MiniMax 和 Kimi 的已适配配置使用专用结构图。通用模式尝试在 meta 设备上追踪样例前向；无法完成时，报告会注明可用的信息来源，并显示模块树、权重索引或配置。各模型可展开的深度取决于可验证的结构信息。

更多命令、模型适配和批量扫描说明见 [使用指南](ModelViz.md)。Kimi K3 总览沿用了 llmviz 生成的 SVG，图形与渲染组件的来源见 [第三方说明](THIRD_PARTY_NOTICES.md)。
