# ModelViz

首次安装见首页的 [Windows 步骤](README.md#在-windows-上运行)或 [macOS 步骤](README.md#在-macos-上运行)。安装后，Windows 用户可双击 `ModelViz.cmd`，macOS 用户可在项目目录的终端运行 `./.venv/bin/python modelviz.py`。粘贴 Hugging Face 仓库 ID、模型链接或本地配置目录，按回车即可生成并打开 HTML。默认报告存放在 `reports/`，同名模型再次生成时会更新对应报告。

## 启动时更新 Transformers

启动 ModelViz、批量扫描或逐仓审计时，工具会联网查询 PyPI 最新的稳定发行版，在当前 Python 环境中自动升级 Transformers 及其所需依赖。无法确认版本或升级失败时会显示原因并退出。Windows 启动器使用项目的 .venv。批量任务的子进程共用本次检查结果，下一次独立启动时重新检查。已生成的 HTML 可以继续离线打开。

## Windows 命令行

```powershell
.\.venv\Scripts\python modelviz.py https://huggingface.co/Qwen/Qwen3-0.6B --seq 128 --open
.\.venv\Scripts\python modelviz.py moonshotai/Kimi-K3 -o kimi.html
```

## macOS 终端

```bash
./.venv/bin/python modelviz.py https://huggingface.co/Qwen/Qwen3-0.6B --seq 128 --open
./.venv/bin/python modelviz.py moonshotai/Kimi-K3 -o kimi.html
open kimi.html
```

工具运行需要 modelviz.py、modelviz_assets 目录和 Kimi-K3-interactive.html。生成的每份 HTML 均可单独复制并离线打开。

## 如何读图

- 经过适配的 Kimi K3 配置生成架构总览和可下钻的源码示意图；B、S 可以在浏览器中调整。
- 通用模式用 Transformers 在 meta 设备上创建模型，追踪给定 B、S 的一次样例前向。点击橙色节点进入该次模块调用，边标签显示张量的实际推导维度。可按路径搜索或跳到其他模块。覆盖范围取决于该输入经过的分支。重新运行并传入 --batch 或 --seq 可以更换样例。
- 模型能构建但前向失败时显示注册模块树；模型无法构建时，尝试从权重分片索引或 safetensors 文件头重建参数路径；缺少可读元数据时展示原始配置及原因。对于依赖仓库自定义 Python 的模型，可自行审核代码后显式传入 --trust-remote-code。该选项会在本机执行仓库代码。
- 读取 Hub 的 config.json 需要网络或本地缓存。工具自身不下载权重。样例输入根据模型签名与配置选择文本、图像或音频张量。未走到的多模态或条件分支需额外验证。

## 架构图如何校验

生成器先核对配置指纹和参考实现。Hub 专用图绑定到已核对的仓库修订，或与参考文件内容一致的源码。本地 Transformers 的 GLM 图还会核对实际安装的 modeling 文件。配置或实现发生变化时，工具进入通用解析流程，具体原因可在报告的「配置与解析信息」查看。

GLM、MiniMax 和 DeepSeek 专用图的总览与下钻读取同一份节点和边。切换解码层会同步显示该层调用的 FFN 和专家。生成时逐层检查子图引用、入口和出口的 shape。GLM 适配还从已安装的 DecoderLayer.forward 提取直接调用，对照每一层的模块名和数据依赖。源码推导的边仍依赖适配器对实现的解读。Kimi K3 使用单独的静态交互模板，经过配置和参考实现匹配。

通用报告会识别已核对的门控 MLP、RMSNorm 和线性投影，点开模块可查看说明。MLP 和 RMSNorm 按本地 Transformers 的 forward 运算匹配。已核对的 GLM 与 Kimi Linear KDA 实现会按实例的头数、每头维度、卷积宽度和衰减公式生成可展开的无缓存源码图。整模前向失败时，也可从注册模块树打开已识别的 KDA。只有配置或权重索引时，报告保留对应的元数据视图。

使用以下命令运行离线回归测试。测试包括构造错误模块名、断开连线、改变配置或源码，以及运行 Transformers 的 HC 模块并对照其输出 shape。

```powershell
.\.venv\Scripts\python -m unittest -v test_modelviz
```

在 macOS 终端运行 `./.venv/bin/python -m unittest -v test_modelviz`。

## 架构图校对依据

按检查点版本对照 [InfraTech 的模型架构图集（固定版本）](https://github.com/CalvinXKY/InfraTech/tree/48e358a4b5119c24cf472adc64d0b4f86f894e99/models)。图集用于定位需要核实的模块；报告中的计算顺序、分支和张量维度取自对应配置与实现。

| 检查点 | 在报告中查看 | 实现依据 |
| --- | --- | --- |
| Kimi K3 | 选择第 1、4、13 层，可分别查看首层稠密 FFN、Gated MLA、残差分块边界。展开 MoE 可沿降维、专家分发、路由加权和升维路径读取 shape。 | [Kimi 源码](https://huggingface.co/moonshotai/Kimi-K3/blob/c7945ea0e737dcaddd22c68ddb7639b1407c081c/modeling_kimi_linear.py) |
| DeepSeek V4 Pro | 层号 0 使用 HCA，层号 2 使用 CSA。两者都读取滑动窗口，CSA 额外使用独立的索引键压缩器与学习式 Top-k。 | [DeepSeek 推理实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py) |
| MiniMax M2.5 | 展开注意力，可看到 Q/K 归一化在分头之前，RoPE 作用于每头的 64/128 维。展开 GQA 可查看 48 个查询头与 8 个 KV 头的计算。 | [MiniMax 源码](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/36f171c15db66576b4b40a4011eb77fe9ac770c2/modeling_minimax_m2.py) |
| Step 3.5 Flash | 从配置读取 45 个主干层的分布，以及全注意力的 64 个查询头和滑窗的 96 个查询头。配置末尾另列 3 个 MTP 层。 | [StepFun 配置](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/main/config.json) |

## 批量兼容性

Windows 运行 `.\.venv\Scripts\python modelviz_scan.py`，macOS 运行 `./.venv/bin/python modelviz_scan.py`。工具从两个公开下载榜各读取 200 个仓库，合并后按 model_type 选择代表模型生成报告。扫描完成后，在本地打开 `reports/scan/index.html` 查看每个家族的测试结果。
