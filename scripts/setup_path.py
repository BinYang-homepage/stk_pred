#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
路径设置模块 - 确保 quantlab 模块能够正确导入
"""

import sys
from pathlib import Path

def setup_project_path():
    """设置项目路径，确保能够导入 quantlab 模块"""
    # 获取项目根目录（scripts 的父目录）
    project_root = Path(__file__).parent.parent
    
    # 添加 src 目录到 Python 路径
    src_path = str(project_root / "src")
    
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    return project_root, src_path

# 自动执行路径设置
if __name__ != "__main__":
    setup_project_path()

