"""Scan public Hugging Face Transformers checkpoints and exercise ModelViz by family."""

if __name__ == "__main__":
    from modelviz_assets.runtime import require_latest
    require_latest()

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from huggingface_hub import HfApi
from httpx2 import RequestError

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "reports" / "scan"


def discover(limit):
    rows = {}
    for task in ("text-generation", None):
        for attempt in range(5):
            try:
                models = HfApi().list_models(filter="transformers",pipeline_tag=task,sort="downloads",
                    limit=limit,expand=["config","downloads","pipeline_tag"])
                for m in models:
                    cfg = m.config or {}
                    rows[m.id] = dict(id=m.id,family=cfg.get("model_type") or "",
                                      downloads=m.downloads or 0,task=m.pipeline_tag)
                break
            except (OSError, RequestError):
                if attempt == 4:
                    raise
                time.sleep(1+attempt)
    return list(rows.values())


def exercise(family_rows):
    family, rows = family_rows
    # Prefer publicly downloadable originals over gated releases and large conversions.
    preferred = {"llama":"TinyLlama/TinyLlama-1.1B-Chat-v1.0","qwen3":"Qwen/Qwen3-0.6B",
        "qwen2":"Qwen/Qwen2.5-0.5B","gemma":"google/gemma-2b","gemma3":"google/gemma-3-270m",
        "mistral":"mistralai/Mistral-7B-v0.1","t5":"google-t5/t5-small",
        "gpt2":"openai-community/gpt2","deepseek_v4":"deepseek-ai/DeepSeek-V4-Pro"}
    candidates=list(dict.fromkeys(([preferred[family]] if family in preferred else [])+
                                  [r["id"] for r in rows[:2]]))
    result={"family":family,"count":len(rows),"attempts":[]}
    for repo in candidates:
        target=DEST/(repo.replace("/","_")+".html")
        try:
            run=subprocess.run([sys.executable,"-X","utf8",str(ROOT/"modelviz.py"),repo,"-o",str(target)],
                capture_output=True,text=True,encoding="utf8",errors="replace",timeout=95,
                env={**os.environ,"PYTHONUTF8":"1","HF_HUB_DISABLE_SYMLINKS_WARNING":"1","OMP_NUM_THREADS":"1"})
            if run.returncode or not target.is_file():
                raise RuntimeError((run.stderr or run.stdout).strip()[-450:])
            status=run.stdout.strip().splitlines()[-1].split(" · ")[0]
            result.update(repo=repo,status=status,file=target.name)
            result["attempts"].append([repo,status])
            if status!="配置":
                break
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
            result["attempts"].append([repo,str(exc)])
    result.setdefault("status","无法验证")
    print(family,result["status"],flush=True)
    return result


def save(rows, results):
    esc=html.escape
    report=["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>ModelViz 兼容性</title>",
        "<style>body{max-width:1000px;margin:40px auto;padding:0 20px;font:16px/1.55 system-ui}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;text-align:left;padding:6px}small{color:#654}</style>",
        f"<h1>ModelViz 兼容性</h1><p>{date.today()} · 扫描 {len(rows)} 个去重公开仓库；其中 {sum(not r['family'] for r in rows)} 个未标明 model_type。下表按架构分组，每行对应实际生成报告的样例或最后尝试的仓库。</p>",
        "<p>取样范围为 Hugging Face Transformers 下载榜及其中的文本生成下载榜。完整取样见 <a href='inventory.json'>仓库清单</a>，运行记录见 <a href='results.json'>测试结果</a>。</p>",
        "<p>源码推导图来自专用适配；示例数据流来自 meta 前向；模块结构只覆盖注册关系；权重索引结构来自分片清单或 safetensors 文件头，无法提供激活 shape；配置表示未获得结构图。同一家族的其他仓库仍可能使用不同任务头或自定义算子。</p>",
        "<table><tr><th>架构家族<th>扫描数<th>测试仓库<th>结果"]
    for r in sorted(results,key=lambda r:-r["count"]):
        file=r.get("file")
        status=esc(r["status"])
        link=f'<a href="{esc(file,quote=True)}">{status}</a>' if file else status
        report.append(f'<tr><td>{esc(r["family"])}<td>{r["count"]}<td>{esc(r.get("repo",r["attempts"][-1][0]))}<td>{link}')
    (DEST/"index.html").write_text("".join(report)+"</table></html>",encoding="utf8")
    (DEST/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=1),encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit",type=int,default=200,help="每个下载榜读取的仓库数")
    p.add_argument("--inventory-only",action="store_true")
    p.add_argument("--reuse-inventory",action="store_true")
    args=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/"inventory.json"
    rows=json.loads(path.read_text("utf8")) if args.reuse_inventory else discover(args.limit)
    path.write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding="utf8")
    families=defaultdict(list)
    for r in sorted(rows,key=lambda r:-r["downloads"]):
        if r["family"]:
            families[r["family"]].append(r)
    print(len(rows),"repositories",len(families),"families",flush=True)
    if not args.inventory_only:
        results=[]
        with ThreadPoolExecutor(max_workers=5) as pool:
            for result in pool.map(exercise,families.items()):
                results.append(result)
                save(rows,results)

if __name__=="__main__":
    main()
