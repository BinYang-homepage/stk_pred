# -*- coding: utf-8 -*-
"""
scripts 入口共用：自动切换到指定 conda 环境的 Python 再运行（os.execv）。

环境变量：
  QUANTLAB_CONDA_ENV   目标环境名，默认 qlab-py39
  QUANTLAB_SKIP_CONDA_ENV  设为 1/true/yes 时跳过（使用当前解释器）
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Optional

DEFAULT_ENV_NAME = "qlab-py39"


def conda_env_python(env_name: str) -> Optional[str]:
    """返回 conda 环境中 python 可执行文件路径；找不到则 None。"""
    conda = shutil.which("conda")
    if not conda:
        return None
    try:
        out = subprocess.run(
            [conda, "info", "--base"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode != 0:
            return None
        base = out.stdout.strip()
    except Exception:
        return None
    if not base:
        return None
    if os.name == "nt":
        path = os.path.join(base, "envs", env_name, "python.exe")
    else:
        path = os.path.join(base, "envs", env_name, "bin", "python")
    return path if os.path.isfile(path) else None


def maybe_reexec_in_conda_env() -> None:
    """若当前解释器不是目标 conda 环境，则 execv 到该环境的 python。"""
    flag = os.environ.get("QUANTLAB_SKIP_CONDA_ENV", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return

    env_name = (os.environ.get("QUANTLAB_CONDA_ENV") or DEFAULT_ENV_NAME).strip() or DEFAULT_ENV_NAME
    target = conda_env_python(env_name)
    if not target:
        print(
            f"[quantlab] 未检测到 conda 或环境 {env_name!r}，继续使用当前解释器:\n  {sys.executable}",
            file=sys.stderr,
        )
        return

    cur = os.path.normcase(os.path.abspath(sys.executable))
    want = os.path.normcase(os.path.abspath(target))
    if cur == want:
        return

    print(f"[quantlab] 切换解释器: -> {target} (conda env: {env_name})", file=sys.stderr)
    os.execv(target, [target] + sys.argv)
