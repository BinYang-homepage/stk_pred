# quantlab/utils/io.py
from __future__ import annotations
import os
from typing import Optional
from datetime import date

import pandas as pd


def ensure_dir(path: Optional[str]) -> None:
    """
    创建目录（若已存在则无操作）。对 None/'' 安全。
    """
    if not path:
        return
    os.makedirs(path, exist_ok=True)


def today_str() -> str:
    return date.today().strftime("%Y-%m-%d")


def _ensure_parent_dir(filepath: str) -> None:
    """
    确保文件所在的父目录存在；对无父目录的相对路径安全。
    """
    parent = os.path.dirname(filepath)
    if parent:
        ensure_dir(parent)


def save_csv(
    df: pd.DataFrame,
    path: str,
    *,
    index: bool = False,
    encoding: str = "utf-8-sig",
    float_format: Optional[str] = None,
) -> None:
    """
    以原子方式保存 CSV：
      1) 写入同目录的临时文件
      2) os.replace 覆盖到目标路径
    好处：避免程序中断导致的半成品文件。
    """
    _ensure_parent_dir(path)
    tmp_path = f"{path}.tmp-{os.getpid()}"
    # 先写临时文件
    df.to_csv(tmp_path, index=index, encoding=encoding, float_format=float_format)
    # 原子替换
    os.replace(tmp_path, path)
