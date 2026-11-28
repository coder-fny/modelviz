"""Audit ModelViz's default (remote code disabled) loading path for every inventoried repo."""

if __name__ == "__main__":
    from modelviz_assets.runtime import require_latest
    require_latest()

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
from pathlib import Path
import re
import time

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError
import transformers as tf
from transformers.models.auto.modeling_auto import MODEL_MAPPING

from modelviz_scan import DEST
from modelviz_assets.references import reference_status
from modelviz import report
from types import SimpleNamespace

SAME = "复现：需要自定义代码"
UNKNOWN = "其他：架构未注册"
NATIVE = "已找到本地模型类"
ADAPTED = "已命中专用适配"
BASE = "仅定位到 AutoModel"
ACCESS = "访问受限"
MISSING = "缺少根配置"
ERROR = "其他加载问题"
NETWORK = "取配置失败"


def fetch(row):
    for attempt in range(3):
        try:
            path=Path(hf_hub_download(row["id"],"config.json"))
            return row,path
        except GatedRepoError:
            row.update(status=ACCESS,reason="Hub 要求该仓库的访问许可。")
            break
        except EntryNotFoundError:
            row.update(status=MISSING,reason="仓库根目录没有 config.json。")
            break
        except RepositoryNotFoundError:
            row.update(status=ACCESS,reason="仓库不可见或已移除。")
            break
        except Exception as exc:
            row.update(status=NETWORK,reason=type(exc).__name__)
            time.sleep(attempt+1)
    return row,None


def diagnose(row,path):
    raw=path.read_bytes()
    cfg=json.loads(raw)
    family=cfg.get("model_type") or row.get("family","")
    mapping=cfg.get("auto_map") or {}
    row.update(revision=path.parent.name, family=family, auto_map=mapping, declared=cfg.get("architectures") or [])
    matched, _ = reference_status(cfg, path, row["id"], {"revision": path.parent.name})
    if matched:
        return ADAPTED, "配置与专用图的参考实现匹配。"
    try:
        config=tf.AutoConfig.from_pretrained(path.parent,trust_remote_code=False,local_files_only=True)
        for name in config.architectures or []:
            if isinstance(name,str) and name.isidentifier():
                cls=getattr(tf,name,None)
                if isinstance(cls,type) and issubclass(cls,tf.PreTrainedModel):
                    return NATIVE,name
        if type(config) in MODEL_MAPPING:
            cls=MODEL_MAPPING[type(config)]
            names=", ".join(c.__name__ for c in cls) if isinstance(cls,tuple) else cls.__name__
            return BASE,names
        # Match ModelViz's AutoModel fallback when no built-in architecture class was found.
        tf.AutoModel.from_config(config,trust_remote_code=False)
        return BASE,"AutoModel"
    except Exception as exc:
        msg=str(exc)
        compact=" ".join(msg.split())[:750]
        if "trust_remote_code" in msg or "custom code" in msg or "execute the configuration file" in msg:
            return SAME,"Transformers 禁用远程代码时拒绝加载。映射：" + ", ".join(mapping)
        if "does not recognize" in msg or "Unrecognized configuration class" in msg:
            return UNKNOWN,compact
        return ERROR,compact


def verify_fallback(row):
    for attempt in range(3):
        try:
            link=f"https://huggingface.co/{row['id']}/tree/{row['revision']}"
            _, _, mode = report(SimpleNamespace(source=link,batch=1,seq=8,trust_remote_code=False))
            row["verified_mode"] = mode
            return
        except Exception as exc:
            row["verification_error"] = str(exc)[:350]
            time.sleep(attempt+1)


def write_report(rows):
    rows=sorted(rows,key=lambda r:(r["status"]!=SAME,r["status"],r["id"].lower()))
    (DEST/"custom-code-audit.json").write_text(json.dumps(rows,ensure_ascii=False,indent=1),"utf8")
    counts=Counter(r["status"] for r in rows)
    parts=["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>ModelViz 加载审计</title>",
        "<style>body{max-width:1480px;margin:32px auto;padding:0 22px;font:15px/1.5 system-ui}th,td{text-align:left;padding:7px;border-bottom:1px solid #ddd;vertical-align:top}table{border-collapse:collapse}a{color:#784d10}select,input{font:inherit;padding:5px;margin-right:8px}td{overflow-wrap:anywhere}</style>",
        "<h1>逐仓加载审计</h1>",f"<p>共 {len(rows)} 个仓库 · Transformers {tf.__version__} · 按当前默认加载路径验证配置与模型类解析。前向追踪只引用同仓库已有实测，可能对应不同修订。缺少该记录时显示「未测」。</p>",
        "<p>"+ "　".join(f"{escape(k)} {v}" for k,v in counts.items())+"</p>",
        "<label>结果 <select id='filter'><option value=''>全部</option>"+ "".join(f"<option>{escape(k)}</option>" for k in counts)+"</select></label><label>搜索 <input id='find'></label>",
        "<table><thead><tr><th>仓库 / 配置<th>架构<th>本次判定<th>依据<th>本次生成<th>已有报告</tr></thead><tbody>"]
    for r in rows:
        url="https://huggingface.co/"+r["id"]
        if r.get("revision"):url+="/blob/"+r["revision"]+"/config.json"
        result=escape(r.get("observed","未测"))
        if r.get("file"):result=f'<a href="{escape(r["file"],quote=True)}">{result}</a>'
        parts.append(f'<tr data-status="{escape(r["status"],quote=True)}"><td><a href="{escape(url,quote=True)}">{escape(r["id"])}</a><td>{escape(r.get("family") or "—")}<td>{escape(r["status"])}<td>{escape(r["reason"])}<td>{escape(r.get("verified_mode","—"))}<td>{result}</tr>')
    parts.append("""</tbody></table><script>const rows=[...document.querySelectorAll('tbody tr')];function update(){for(const row of rows)row.hidden=(filter.value&&filter.value!==row.dataset.status)||!row.textContent.toLowerCase().includes(findBox.value.toLowerCase())}const filter=document.querySelector('#filter'),findBox=document.querySelector('#find');filter.onchange=update;findBox.oninput=update;</script></html>""")
    (DEST/"custom-code-audit.html").write_text("".join(parts),"utf8")
    print(dict(counts),flush=True)


def main():
    inventory=json.loads((DEST/"inventory.json").read_text("utf8"))
    models={r["id"]:dict(id=r["id"],family=r["family"],scope="下载榜清单") for r in inventory}
    for r in json.loads((DEST/"results.json").read_text("utf8")):
        for repo,_ in r.get("attempts",[]):
            models.setdefault(repo,dict(id=repo,family=r["family"],scope="额外测试仓库"))
        if r.get("file"):models[r["repo"]].update(observed=r["status"],file=r["file"])
    for repo in ["MiniMaxAI/MiniMax-M2.5","zai-org/GLM-5.3-Flash","moonshotai/Kimi-K3","deepseek-ai/DeepSeek-V4.1-Flash","deepseek-ai/DeepSeek-V4-Pro","Qwen/Qwen3-0.6B","google-bert/bert-base-uncased"]:
        f=DEST.parent/(repo.replace("/","_")+".html")
        if f.is_file():
            entry=models.setdefault(repo,dict(id=repo,scope="额外测试仓库"))
            if "observed" not in entry:
                entry.update(observed="已有报告",file="../"+f.name)
    output=[]
    with ThreadPoolExecutor(max_workers=10) as pool:
        for row,path in pool.map(fetch,models.values()):
            if path:
                try:
                    row["status"],row["reason"]=diagnose(row,path)
                except Exception as exc:
                    row.update(status=ERROR,reason=str(exc)[:500])
            output.append(row)
            if len(output)%100==0:print(len(output),"/",len(models),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(verify_fallback,(r for r in output if r["status"]==SAME)))
    write_report(output)


if __name__=="__main__":
    main()
