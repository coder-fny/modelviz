"""Enforce the current PyPI stable Transformers release before loading model libraries."""
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from filelock import FileLock
from packaging.version import Version


def installed_version():
    try:
        return metadata.version("transformers")
    except metadata.PackageNotFoundError:
        return None


def require_latest():
    # A single invocation shares its verified release with its restarted process
    # and scan workers. Nothing is cached between independent tool launches.
    key = "_MODELVIZ_VERIFIED_TRANSFORMERS"
    wanted = os.environ.get(key)
    if wanted and wanted == installed_version():
        return
    try:
        with urlopen("https://pypi.org/pypi/transformers/json", timeout=12) as response:
            releases = json.load(response)["releases"]
        stable = (Version(name) for name, files in releases.items()
                  if any(not f.get("yanked") for f in files))
        wanted = str(max(v for v in stable if not v.is_prerelease and not v.is_devrelease))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"无法从 PyPI 确认 Transformers 最新稳定版。请检查网络后重试。{exc}")
    # Serialize updates from simultaneous ModelViz launches in this environment.
    with FileLock(str(Path(sys.prefix) / ".modelviz-transformers.lock"), timeout=300):
        current = installed_version()
        if current != wanted:
            print(f"正在更新 Transformers：{current or '未安装'} → {wanted}", flush=True)
            result = subprocess.run([sys.executable, "-m", "pip", "install",
                                     "--upgrade", f"transformers=={wanted}"])
            if result.returncode or installed_version() != wanted:
                sys.exit(f"未能安装 Transformers {wanted}。请检查上方 pip 输出。")
    os.environ[key] = wanted
    if current != wanted:
        # Restart outside the lock and preserve interpreter flags and the original arguments.
        raise SystemExit(subprocess.run([sys.executable, *sys.orig_argv[1:]]).returncode)
