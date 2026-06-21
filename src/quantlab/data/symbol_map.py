# quantlab/data/symbol_map.py
from __future__ import annotations
import os, json, glob, re
from typing import Sequence, Dict, List, Set
import pandas as pd
from tqdm.auto import tqdm

__all__ = [
    "normalize_code",
    "symbol_map_path",
    "encode_symbols",
    "load_symbol_map_or_fail",
    # 仅供本文件使用/离线生成
    "build_symbol_map_from_files",
    "save_symbol_map",
]

# ---------- 规范化 & 过滤 ----------

def normalize_code(x: str) -> str:
    """
    统一为 'sh.600000' / 'sz.000001' 这种小写点号风格；支持 '600000.SH' 'SZ000001' 等。
    """
    s = str(x).strip().lower().replace("-", ".")
    if s.endswith(".sh") or s.endswith(".sz"):
        num, ex = s.split("."); s = f"{ex}.{num}"
    if len(s) >= 2 and s[:2] in ("sh", "sz") and "." not in s:
        s = s[:2] + "." + s[2:]
    return s

# 上交所A：600/601/603/605/688；深市：000/001/002/003/300；排除常见指数前缀
_PAT_SH = re.compile(r"^sh\.(60\d{4}|601\d{3}|603\d{3}|605\d{3}|688\d{3})$")
_PAT_SZ = re.compile(r"^sz\.(000\d{3}|001\d{3}|002\d{3}|003\d{3}|300\d{3})$")
_PAT_INDEXLIKE = re.compile(r"^(sh\.000\d{3}|sz\.399\d{3})$")

def _is_stock_code(norm: str) -> bool:
    if _PAT_INDEXLIKE.match(norm):
        return False
    return bool(_PAT_SH.match(norm) or _PAT_SZ.match(norm))

# ---------- 路径 & 读写 ----------

def symbol_map_path(data_dir: str) -> str:
    p = os.path.join(os.path.abspath(data_dir), "symbol_map")
    os.makedirs(p, exist_ok=True)
    return os.path.join(p, "sym2id.json")

def save_symbol_map(sym2id: Dict[str, int], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sym2id, f, ensure_ascii=False, indent=2)

def load_symbol_map_or_fail(data_dir: str) -> Dict[str, int]:
    """
    只读模式：若不存在直接报错，提示先跑本文件生成。
    """
    path = symbol_map_path(data_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Symbol map not found: {path}\n"
            f"请先运行 quantlab/data/symbol_map.py 生成映射（见文件内 main() 设置）。"
        )
    with open(path, "r", encoding="utf-8") as f:
        sym2id = json.load(f)
    # 基础校验
    if "<UNK>" not in sym2id or sym2id.get("<UNK>") != 0:
        raise ValueError(f"{path} 缺少 '<UNK>':0，请重新生成。")
    return sym2id

def encode_symbols(symbols: Sequence[str], sym2id: Dict[str, int]) -> List[int]:
    unk = sym2id.get("<UNK>", 0)
    return [sym2id.get(normalize_code(s), unk) for s in symbols]

# ---------- 生成（离线用） ----------

def _collect_codes_from_globs(globs_list: Sequence[str]) -> Set[str]:
    uniq: Set[str] = set()
    n_files = 0
    for pat in globs_list:
        for path in glob.glob(pat):
            try:
                df = pd.read_parquet(path) if path.lower().endswith(".parquet") else pd.read_csv(path)
            except Exception:
                continue
            if "code" not in df.columns and "symbol" in df.columns:
                df = df.rename(columns={"symbol": "code"})
            if "code" not in df.columns:
                continue
            codes = (normalize_code(c) for c in df["code"].astype(str).values)
            for c in codes:
                if _is_stock_code(c):
                    uniq.add(c)
            n_files += 1
    if n_files == 0:
        tqdm.write("[Warn] 未匹配到任何文件，请检查通配符。")
    return uniq

def build_symbol_map_from_files(globs_list: Sequence[str]) -> Dict[str, int]:
    codes = sorted(_collect_codes_from_globs(globs_list))
    if not codes:
        raise RuntimeError("未收集到任何股票代码，无法生成映射。")
    # 0 预留给 UNK，其余按字典序从 1 开始，保证稳定
    sym2id = {"<UNK>": 0}
    sym2id.update({c: i + 1 for i, c in enumerate(codes)})
    return sym2id

# ---------- 离线运行入口（PyCharm 直接点运行） ----------

def main():
    # ---- 在这里设置参数（不走命令行）----
    data_dir   = r"E:/PythonWork/quantlab3/data"
    cached_glob = r"E:/PythonWork/quantlab3/data/*_daily.csv"   # 你的本地个股缓存
    force_rebuild = False  # True: 覆盖重建；False: 若已存在则拒绝生成

    out_path = symbol_map_path(data_dir)
    if os.path.exists(out_path) and not force_rebuild:
        raise FileExistsError(f"映射已存在：{out_path}（若需重建，设置 force_rebuild=True）")

    tqdm.write(f"[Stage] 收集代码 from: {cached_glob}")
    sym2id = build_symbol_map_from_files([cached_glob])
    save_symbol_map(sym2id, out_path)

    tqdm.write(f"[OK] 写入映射：{out_path}")
    tqdm.write(f"[Stats] 总股票数={len(sym2id)-1}（<UNK>=0 固定）")
    # 简要预览前 10 条
    sample = sorted([k for k in sym2id.keys() if k != "<UNK>"])[:10]
    tqdm.write(f"[Head] {sample}")

if __name__ == "__main__":
    main()
