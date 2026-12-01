# ModelViz

从 Hugging Face 模型链接或本地 `config.json` 生成可离线打开的交互架构图。点击层号查看该层使用的注意力类型，点击模块展开内部运算，沿数据流线读取张量形状。图中的 B 表示批大小，S 表示序列长度。

## 效果预览

**[在线体验 · 选择模型 →](https://coder-fny.github.io/modelviz-demo/)**

七个模型的单文件 HTML 可从[离线示例目录](examples/)下载。要用相同版式绘制其他模型，可在 Codex 中调用 `$modelviz-architecture` 并附上模型链接。[查看绘图 skill](.agents/skills/modelviz-architecture/SKILL.md)

| 模型系列 | 交互报告 |
| --- | --- |
| Kimi | [Kimi-K3](https://coder-fny.github.io/modelviz-demo/models/kimi-k3.html) |
| GLM | [GLM-5.3](https://coder-fny.github.io/modelviz-demo/models/glm-5-3.html) · [GLM-5.3-Flash](https://coder-fny.github.io/modelviz-demo/models/glm-5-3-flash.html) |
| DeepSeek | [DeepSeek-V4.1-Flash](https://coder-fny.github.io/modelviz-demo/models/deepseek-v4-1-flash.html) · [DeepSeek-V4-Pro](https://coder-fny.github.io/modelviz-demo/models/deepseek-v4-pro.html) |
| MiniMax | [MiniMax-M3](https://coder-fny.github.io/modelviz-demo/models/minimax-m3.html) · [MiniMax-M2.5](https://coder-fny.github.io/modelviz-demo/models/minimax-m2-5.html) |

点击下图进入交互报告，选择层号可切换主图。点击 `hc_post` 文字或旁边的 `+` 可展开内部运算，查看每条连线上的张量形状。

[![DeepSeek-V4.1-Flash 层号 14 的架构总览，点击进入在线体验](docs/images/deepseek-layer-overview.png)](https://coder-fny.github.io/modelviz-demo/models/deepseek-v4-1-flash.html)

[下载 DeepSeek-V4.1-Flash 离线 HTML](https://github.com/coder-fny/modelviz/raw/refs/heads/main/examples/deepseek-v4.1-flash.html)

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

## 在 macOS 上运行

**在 Apple Silicon（M 系列）Mac 上生成报告**：安装 Python 3.12，在终端进入项目目录，然后运行下面的命令。使用 Homebrew 的用户可用 `brew install python@3.12` 安装 Python。[Homebrew 安装说明](https://formulae.brew.sh/formula/python@3.12)

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements-modelviz.txt
./.venv/bin/python modelviz.py deepseek-ai/DeepSeek-V4.1-Flash --open
```

`--open` 会用默认浏览器打开生成的报告。下次使用时，在项目目录运行 `./.venv/bin/python modelviz.py`，按提示粘贴新模型的链接即可。

**在任意 Mac 上看图**：直接打开[在线模型列表](https://coder-fny.github.io/modelviz-demo/)，或在 Finder 中双击已下载的 HTML。Intel Mac 也可以用这两种方式浏览；PyPI 上当前没有满足本项目版本要求的 Intel Mac 版 Python 3.12 PyTorch 安装包。

## 读图与模型支持

DeepSeek、GLM、MiniMax 和 Kimi 的已适配配置使用专用结构图。通用模式尝试在 meta 设备上追踪样例前向；无法完成时，报告会注明可用的信息来源，并显示模块树、权重索引或配置。各模型可展开的深度取决于可验证的结构信息。

模型适配、架构图校对依据和批量扫描命令见[使用指南](ModelViz.md)。图形与渲染组件的来源见[第三方说明](THIRD_PARTY_NOTICES.md)。
