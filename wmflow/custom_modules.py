"""自定义积木库: 网页端/agent 新增网络模块 (JSON 落盘 + 运行时注册进 MODULES)。

一条自定义积木 = 名字 + 分类 + 参数 schema + 一段 PyTorch 构建代码, 契约固定:

    def build(in_shapes, **params) -> (nn.Module, out_shapes)

  - in_shapes: 输入形状列表 [(C,H,W), ...] (消息类 1D 为 [(L,)])
  - 返回 (nn.Module 实例, [单一输出形状])
  - n_inputs==1 时 forward 收单个张量; n_inputs==2 时收一个张量列表
    (与内置 concat/residual_add 同约定)
  - auto 参数 (in_ch/ch/out_ch 等) 必须在 build 里写回退 (如 `ch = ch or c`),
    NetSpec 会自动注入/继承这些值

落盘: `<repo>/custom_modules/<slug>.json` (环境变量 `WMFLOW_CUSTOM_MODULES` 可覆盖)。
入库前一律 exec 源码 + 前向冒烟测试; 测试不过不落盘不注册。

安全说明: 这会在服务器进程内执行用户/LLM 提供的 Python 代码 (这是"不预设模块"
的必要代价)。本服务应始终跑在私有网络 + token 鉴权下, 不要映射公网。
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .modules import MODULES, ModuleDef

FORMAT = "wmflow.custom_module/1"
ROOT = Path(__file__).resolve().parent.parent
CUSTOM_DIR = Path(os.environ.get("WMFLOW_CUSTOM_MODULES")
                  or (ROOT / "custom_modules"))

_SLUG_BAD = re.compile(r"[^\w\u4e00-\u9fff\-]+")
_RESERVED = {"CON", "PRN", "AUX", "NUL",
             *(f"COM{i}" for i in range(1, 10)),
             *(f"LPT{i}" for i in range(1, 10))}

# 内置积木名: 自定义不得重名覆盖 (在 import 本模块时 MODULES 只含内置)
_BUILTIN = frozenset(MODULES.keys())
_CUSTOM: Dict[str, ModuleDef] = {}          # 当前已注册的自定义积木

_LOCK = threading.Lock()

_ALLOWED_TYPES = {"int", "float", "str", "bool", "tuple"}


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _slug(name: str) -> str:
    s = _SLUG_BAD.sub("_", (name or "").strip()).strip("_").strip(".")
    if not s:
        raise ValueError("积木名不能为空, 也不能只含非法字符")
    if s.split(".")[0].upper() in _RESERVED:
        raise ValueError(f"'{s}' 是 Windows 保留设备名, 换个名字")
    return s[:48]


def _path(name: str) -> Path:
    p = CUSTOM_DIR / f"{_slug(name)}.json"
    base = CUSTOM_DIR.resolve()
    if p.parent.resolve() != base:
        raise ValueError(f"积木路径越界: {p}")
    return p


def _read(p: Path) -> Dict[str, Any]:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write(p: Path, rec: Dict[str, Any]) -> None:
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.stem + ".",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        tmp = None
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


# ------------------------------------------------------------- 校验/注册
def _norm_params(params: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(params, dict):
        raise ValueError("params 须为 {名: {type, default?, auto?, help?}}")
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in params.items():
        if not isinstance(v, dict):
            raise ValueError(f"参数 '{k}' 的描述须为对象")
        t = v.get("type")
        if t not in _ALLOWED_TYPES:
            raise ValueError(f"参数 '{k}' 的 type 须为 {sorted(_ALLOWED_TYPES)}")
        out[k] = {"type": t, "default": v.get("default"),
                  "auto": bool(v.get("auto")),
                  "help": v.get("help", "")}
    return out


def _rand_tensor(shape: Tuple[int, ...]):
    import torch
    shape = tuple(int(x) for x in shape)
    if len(shape) == 3:
        return torch.rand(1, *shape)
    if len(shape) == 1:
        return torch.rand(1, shape[0])
    raise ValueError(f"smoke 形状须为 (C,H,W) 或 (L,), 实得 {shape}")


def _compile_build(name: str, source: str, smoke_in: List[Tuple[int, ...]],
                   params: Dict[str, Dict[str, Any]], n_inputs: int):
    """exec 源码 → 取 build → 前向冒烟测试。返回 ModuleDef (测试通过才构造)。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math
    ns: Dict[str, Any] = {"torch": torch, "nn": nn, "F": F, "math": math}
    try:
        exec(compile(source, f"<module:{name}>", "exec"), ns)
    except Exception as e:
        raise ValueError(f"源码编译失败: {e}") from e
    build = ns.get("build")
    if not callable(build):
        raise ValueError("源码必须定义 def build(in_shapes, **params) -> (module, out_shapes)")

    if not isinstance(smoke_in, list) or not smoke_in:
        raise ValueError("smoke_in 须为非空形状列表, 如 [[16,32,32]]")
    in_shapes = [tuple(int(x) for x in s) for s in smoke_in]

    defaults = {k: v["default"] for k, v in params.items()
                if v.get("default") is not None}
    try:
        module, out_shapes = build(in_shapes, **defaults)
    except Exception as e:
        raise ValueError(f"build 调用失败: {e}") from e
    if not isinstance(module, nn.Module):
        raise ValueError(f"build 应返回 nn.Module, 实得 {type(module).__name__}")
    if (not isinstance(out_shapes, (list, tuple)) or len(out_shapes) != 1
            or not isinstance(out_shapes[0], (list, tuple))):
        raise ValueError("build 应返回单一输出形状 [(C,H,W)] 或 [(L,)]")
    out_shape = tuple(int(x) for x in out_shapes[0])

    # 前向冒烟: n_inputs==1 传单张量, 2 传列表 (与 NetSpec chain 调用约定一致)
    xs = [_rand_tensor(s) for s in in_shapes]
    inp = xs[0] if n_inputs == 1 else xs
    try:
        module.eval()
        with torch.no_grad():
            out = module(inp)
    except Exception as e:
        raise ValueError(f"前向冒烟测试失败: {e}") from e
    expected = (1,) + out_shape
    if tuple(out.shape) != expected:
        raise ValueError(f"前向输出 {tuple(out.shape)} ≠ 期望 (1,{out_shape})")

    layers = ""  # 描述串由调用方给, 这里不猜
    return ModuleDef(name, layers, "", params, n_inputs, build), out_shape


def register(rec: Dict[str, Any]) -> ModuleDef:
    """把一条 (已校验的) 记录注册进 MODULES。返回 ModuleDef。"""
    name = str(rec["name"])
    params = _norm_params(rec.get("params") or {})
    n_inputs = int(rec.get("n_inputs", 1))
    md, out_shape = _compile_build(name, rec["source"],
                                   rec.get("smoke_in") or [], params, n_inputs)
    md.layers = str(rec.get("layers") or "自定义积木")
    md.category = str(rec.get("category") or "custom")
    md.params = params
    MODULES[name] = md
    _CUSTOM[name] = md
    return md


def _summary(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": rec.get("name") or "",
        "layers": rec.get("layers") or "",
        "category": rec.get("category") or "custom",
        "n_inputs": rec.get("n_inputs", 1),
        "params": rec.get("params") or {},
        "smoke_in": rec.get("smoke_in") or [],
        "source": rec.get("source") or "",
        "created": rec.get("created", ""),
        "updated": rec.get("updated", ""),
        "note": rec.get("note", ""),
    }


# ------------------------------------------------------------------- 增删查
def add(name: str, *, layers: str = "", category: str = "custom",
        params: Optional[Dict[str, Any]] = None,
        smoke_in: Optional[List[List[int]]] = None,
        n_inputs: int = 1, source: str = "", note: str = "",
        overwrite: bool = False) -> Dict[str, Any]:
    """新增/覆盖一条自定义积木 (编译+冒烟通过才落盘并注册)。"""
    slug = _slug(name)
    if slug in _BUILTIN:
        raise ValueError(f"'{slug}' 与内置积木同名, 换一个名字")
    p = _path(slug)
    if p.exists() and not overwrite:
        raise FileExistsError(f"积木 '{slug}' 已存在 (勾选覆盖才重写)")
    if not source.strip():
        raise ValueError("缺 source (build 函数源码)")

    norm_params = _norm_params(params or {})
    with _LOCK:
        if p.exists() and not overwrite:
            raise FileExistsError(f"积木 '{slug}' 已存在 (勾选覆盖才重写)")
        # 先编译+冒烟 (不落盘), 过了再写
        md, _ = _compile_build(slug, source, smoke_in or [], norm_params, n_inputs)
        now = _now()
        rec = {"format": FORMAT, "name": slug,
               "layers": layers.strip() or "自定义积木",
               "category": (category or "custom").strip(),
               "n_inputs": int(n_inputs), "params": norm_params,
               "smoke_in": smoke_in or [], "source": source,
               "note": note, "created": now, "updated": now}
        if p.exists():
            try:
                rec["created"] = _read(p).get("created") or now
            except Exception:
                pass
        _write(p, rec)
        md.layers = rec["layers"]
        md.category = rec["category"]
        md.params = norm_params
        MODULES[slug] = md
        _CUSTOM[slug] = md
    return _summary(rec)


def list_all() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not CUSTOM_DIR.is_dir():
        return out
    entries = []
    for p in CUSTOM_DIR.glob("*.json"):
        try:
            entries.append((p.stat().st_mtime, p))
        except OSError:
            continue
    for _mt, p in sorted(entries, reverse=True):
        try:
            out.append(_summary(_read(p)))
        except Exception as e:
            out.append({"name": p.stem, "error": str(e)})
    return out


def get(name: str) -> Dict[str, Any]:
    p = _path(name)
    if p.is_symlink():
        raise ValueError(f"积木文件是符号链接, 拒绝读取: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"没有这条自定义积木: {p.stem}")
    return _read(p)


def delete(name: str) -> bool:
    p = _path(name)
    with _LOCK:
        if not p.exists() or p.is_symlink():
            raise FileNotFoundError(f"没有这条自定义积木: {p.stem}")
        p.unlink()
        MODULES.pop(p.stem, None)
        _CUSTOM.pop(p.stem, None)
    return True


def load_all() -> Tuple[List[str], List[Dict[str, Any]]]:
    """启动时把已落盘的自定义积木注册进 MODULES。返回 (成功名, 失败记录)。"""
    ok, errs = [], []
    if not CUSTOM_DIR.is_dir():
        return ok, errs
    for p in sorted(CUSTOM_DIR.glob("*.json")):
        try:
            rec = _read(p)
            name = str(rec.get("name") or p.stem)
            if _slug(name) in _BUILTIN:
                raise ValueError(f"与内置积木同名, 已跳过")
            register(rec)
            ok.append(name)
        except Exception as e:
            errs.append({"name": p.stem, "error": str(e)})
    return ok, errs
