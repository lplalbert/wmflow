#!/usr/bin/env python
"""wmflow 网页积木工作台 —— 跑在服务器上, 浏览器打开使用 (零第三方依赖)。

功能:
  - 积木链可视化: 模块级积木卡片 (显示内部层组成, 不显示单层), 可换积木/改参数
  - 自动适配: 通道不符自动插 adapter, 形状表实时回显
  - 服务器资源: 前向测试在服务器 GPU/CPU 真跑, 返回耗时/设备/形状/参数量
  - LLM 专用 prompt: describe/debug/tune 三模式生成; 贴模型回复 JSON 补丁
    → 自动重适配 → 链更新

启动: python webui.py --host 0.0.0.0 --port 7860
(远程访问: 浏览器开 http://<服务器IP>:7860; 端口不通时用 SSH 隧道
 ssh -L 7860:localhost:7860 lpl2025@<服务器IP>)
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from wmflow.modules import MODULES
from wmflow.netspec import NetSpec, NetSpecError
from wmflow.recipes import RECIPES, describe_framework, list_recipes
from wmflow import custom_recipes as crec
from wmflow import custom_modules as cmod
from wmflow import classic
from wmflow import evaluate as ev
from wmflow import llm
from wmflow.imgutil import png_b64 as _png_b64
from wmflow.model_zoo import resolve as resolve_model

ROOT = Path(__file__).parent

# ---------------------------------------------------------------- 操作/报错日志
# 用户操作由前端显式上报; API 异常由服务端自动记录 (含 traceback)。
# 内存保留最近 500 条供界面轮询, 同时落盘 ~/.wmflow_ui_log.jsonl 便于事后排查。
UI_LOG_PATH = os.path.join(os.path.expanduser("~"), ".wmflow_ui_log.jsonl")
UI_LOG_MAX = 500
_ui_log = deque(maxlen=UI_LOG_MAX)
_ui_log_lock = threading.Lock()
_LOGGED_OPS = {"run_demo", "assemble", "trace", "recipe_save", "recipe_import",
               "module_add", "train_start", "eval_start", "agent", "recipe_delete"}


def ui_log(kind: str, name: str, detail: str = "", error: str = "") -> None:
    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": kind,                 # action / api / error / js
        "name": str(name)[:120],
        "detail": str(detail)[:400],
        "error": str(error)[:1200],
    }
    with _ui_log_lock:
        _ui_log.append(rec)
        try:
            with open(UI_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass


def op_ui_log(d):
    n = max(1, min(int(d.get("n", 100)), UI_LOG_MAX))
    with _ui_log_lock:
        rows = list(_ui_log)[-n:]
    return {"ok": True, "logs": rows, "path": UI_LOG_PATH}


def op_ui_log_add(d):
    ui_log(d.get("kind", "action"), d.get("name", ""),
           d.get("detail", ""), d.get("error", ""))
    return {"ok": True}


def op_ui_log_clear(_d):
    with _ui_log_lock:
        _ui_log.clear()
        try:
            open(UI_LOG_PATH, "w", encoding="utf-8").close()
        except OSError:
            pass
    return {"ok": True}


def read_index_html() -> bytes:
    # 源码树与 Wheel 安装都是 webui.py 与 wmflow/ 平级, 首选包内文件;
    # 兜底 importlib.resources 覆盖其他安装布局。
    cand = ROOT / "wmflow" / "webui_index.html"
    if cand.is_file():
        return cand.read_bytes()
    from importlib import resources
    return resources.files("wmflow").joinpath("webui_index.html").read_bytes()

# 访问令牌: 空 = 不鉴权 (默认, 适合本地/SSH 隧道); 非空时 /api/* 必须带
# X-Wmflow-Token 头或 ?token= 查询参数。可用 --token 或 WMFLOW_WEBUI_TOKEN 设置。
TOKEN = ""


# ---------------------------------------------------------------- helpers
def build_report(spec: NetSpec):
    try:
        built = spec.build()
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {
        "ok": True,
        "out_shape": list(built.out_shape),
        "auto_adapters": built.auto_adapters,
        "table": [{
            "id": b.id, "type": b.type,
            "in": [list(s) for s in b.in_shapes],
            "out": [list(s) for s in b.out_shapes],
            "params": {k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in b.params.items()},
        } for b in built.modules],
    }


def op_modules(_d):
    out = {}
    for name, md in MODULES.items():
        out[name] = {
            "layers": md.layers, "category": md.category,
            "n_inputs": md.n_inputs,
            "params": {k: {"type": getattr(v.get("type"), "__name__",
                                          str(v.get("type"))),
                           "default": (list(v["default"])
                                       if isinstance(v.get("default"), tuple)
                                       else v.get("default")),
                           "auto": bool(v.get("auto"))}
                       for k, v in md.params.items()},
            "describe": md.describe(),
        }
    return {"modules": out}


def op_recipes(_d):
    """框架/配方总表: 全部内置 NetSpec 配方 + 元信息 + 传统算法清单。

    不再在这里渲染 prompt (10 个配方全渲染要好几秒), prompt 按需走 /api/prompt。
    """
    out = {}
    for name, fn in RECIPES.items():
        enc, dec, meta = fn()
        out[name] = {"meta": meta, "encoder": enc.spec, "decoder": dec.spec}
    return {"recipes": out, "frameworks": list_recipes(),
            "classic": classic.meta_list()}


def op_layers(_d):
    """攻击层清单 (评测/流水线下拉共用) + 几个常用套件预设。"""
    from wmflow.nodes_core import LAYER_DOC, all_layer_names
    layers = [{"name": n, "doc": LAYER_DOC.get(n, n)} for n in all_layer_names()]
    presets = {
        "基础": ["none", "jpeg95", "jpeg75", "blur", "noise"],
        "强鲁棒": ["none", "jpeg50", "crop", "resize", "rotate", "noise"],
        "屏摄": ["none", "screen_shoot", "moire", "brightness", "gamma", "jpeg75"],
        "全量": [l["name"] for l in layers],
    }
    return {"layers": layers, "presets": presets}


def op_build(d):
    try:
        spec = NetSpec(d["spec"])
    except Exception as e:
        return {"report": {"ok": False, "error": f"spec 解析失败: {e}"}}
    return {"report": build_report(spec), "prompt": spec.render_prompt()}


def op_swap(d):
    try:
        spec = NetSpec(d["spec"])
        new = spec.apply_patch(d.get("patch", []))
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "spec": new.spec,
            "report": build_report(new), "prompt": new.render_prompt()}


def op_prompt(d):
    mode = d.get("mode", "describe")
    fw = d.get("framework")
    if fw and fw in RECIPES and d.get("use_framework"):
        if mode == "describe":
            return {"prompt": describe_framework(fw)}
        spec = RECIPES[fw]()[0]
    else:
        spec = NetSpec(d["spec"])
    if mode == "describe":
        text = spec.render_prompt()
    elif mode == "debug":
        text = llm.debug_prompt(spec, d.get("problem", ""), d.get("traceback", ""))
    else:
        text = llm.tune_prompt(spec, d.get("metrics", {}),
                               d.get("goal", "降低 BER 同时保持 PSNR"),
                               d.get("constraints", ""))
    return {"prompt": text}


def op_apply_reply(d):
    try:
        spec = NetSpec(d["spec"])
        new = llm.apply_response(spec, d["reply"])
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "spec": new.spec,
            "report": build_report(new), "prompt": new.render_prompt()}


def op_forward(d):
    try:
        spec_e = NetSpec(d["encoder"])
        spec_d = NetSpec(d["decoder"])
        eb, db = spec_e.build(), spec_d.build()
    except Exception as e:
        return {"ok": False, "error": str(e)}
    try:
        import torch
    except ImportError:
        return {"ok": False, "error": "服务器环境缺 torch"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    em = eb.as_module().to(device).eval()
    dm = db.as_module().to(device).eval()
    msg_len = spec_e.inputs["message"][0]
    size = spec_e.inputs["image"][1]
    n = int(d.get("batch", 2))
    x = torch.rand(n, 3, size, size, device=device)
    m = (torch.rand(n, msg_len, device=device) > 0.5).float()
    try:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            y = em({"image": x, "message": m})
            logit = dm({"image": y})
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
    except Exception as e:
        return {"ok": False, "error": f"前向失败: {e}"}
    params = (sum(p.numel() for p in em.parameters())
              + sum(p.numel() for p in dm.parameters()))
    return {
        "ok": True, "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "ms": round(dt, 1),
        "enc_out": list(y.shape), "dec_out": list(logit.shape),
        "params": params,
        "enc_range": [round(float(y.min()), 4), round(float(y.max()), 4)],
    }


# ---------------------------------------------------------------- demo 图像工具
def _thumb(t):
    """torch 张量 (B,C,H,W) 或 (B,L) → 缩略图 base64 / 比特列表。"""
    import numpy as np
    a = t.detach().cpu().numpy()[0] if hasattr(t, "detach") else np.asarray(t)[0]
    if a.ndim == 3:  # (C,H,W)
        if a.shape[0] == 3:
            return {"kind": "image", "png": _png_b64(a.transpose(1, 2, 0))}
        m = a.mean(axis=0)                       # 特征图 → 通道均值热图
        lo, hi = float(m.min()), float(m.max())
        m = (m - lo) / (hi - lo + 1e-9)
        return {"kind": "feat", "png": _png_b64(m),
                "ch": a.shape[0], "range": [round(lo, 3), round(hi, 3)]}
    return {"kind": "vec", "values": [round(float(v), 3) for v in a[:256]]}


def _demo_cover(size, upload_b64=None):
    """演示载体: 用户上传图 (base64 dataURL) 或合成纹理图。"""
    import base64
    import cv2
    import numpy as np
    if upload_b64:
        raw = base64.b64decode(upload_b64.split(",", 1)[-1])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.resize(img, (size, size))
            return img[:, :, ::-1].astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = np.stack([
        0.5 + 0.4 * np.sin(6 * xx + 3 * yy),
        0.5 + 0.4 * np.sin(9 * yy + np.cos(4 * xx)),
        0.5 + 0.4 * np.cos(7 * (xx + yy)),
    ], axis=-1)
    rng = np.random.default_rng(11)
    img += rng.normal(0, 0.03, img.shape)
    # 画点几何纹理, 利于看水印/攻击差异
    img = np.ascontiguousarray(img)
    cv2.circle(img, (size // 3, size // 2), size // 5, (0.9, 0.2, 0.2), -1)
    cv2.rectangle(img, (size // 2, size // 4), (size * 5 // 6, size * 3 // 4),
                  (0.2, 0.3, 0.9), -1)
    return np.clip(img, 0, 1).astype(np.float32)


def _resolve_demo_model(d):
    """解析演示用模型 (委托 wmflow.model_zoo, 与评测/CLI 同一套优先级)。

    返回 dict: encode/decode/msg_len/size/status/note。
    - ckpt 里存着训练时的 spec_enc/spec_dec (结构快照), 只要没给显式混搭 spec 就用它,
      因此配方被删除/改写后旧 ckpt 仍按原结构回放。
    - status: 'trained' (已载入 ckpt 权重) / 'untrained' (随机初始化) /
      'algorithmic' (传统算法, 无权重)。
    """
    return resolve_model(d)


def op_run_demo(d):
    """全流程真跑: 载体→嵌入→攻击→提取, 逐节点输出可视化 + 指标。"""
    import numpy as np
    d = dict(d)
    try:
        m = _resolve_demo_model(d)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    encode, decode = m["encode"], m["decode"]
    msg_len, size, status, note = (m["msg_len"], m["size"],
                                   m["status"], m["note"])

    strength = float(d.get("strength", 1.0))
    seed = int(d.get("seed", 0))
    layer = d.get("layer", "none")
    preset = d.get("preset", "none")

    cover = _demo_cover(size, d.get("cover_upload"))
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=msg_len).astype(np.uint8)
    embedded = encode(cover, bits, strength)
    attacked = embedded.copy()
    attack_params = {}
    if layer not in ("", "none"):
        from wmflow.nodes_core import run_layer
        attacked, attack_params = run_layer(
            layer, attacked, np.random.default_rng(seed + 1))
    if preset not in ("", "none"):
        from wmflow.nodes_core import TranscodeChain
        attacked, p2 = TranscodeChain().execute(attacked, preset)
        attack_params.update(p2)
    dec_bits = decode(attacked)
    L = min(len(dec_bits), len(bits))   # 防御: 组装头长不齐时按短边比较
    errs = int(np.sum(dec_bits[:L] != bits[:L]))
    mse = float(np.mean((embedded - cover) ** 2))
    mse_a = float(np.mean((attacked - cover) ** 2))

    return {
        "ok": True, "trained": status == "trained", "model_status": status,
        "msg_len": msg_len, "structure_note": note,
        "attack_params": attack_params,
        "nodes": {
            "cover": {"kind": "image", "png": _png_b64(cover)},
            "message": {"kind": "bits", "bits": bits.tolist()},
            "embedded": {"kind": "image", "png": _png_b64(embedded),
                         "psnr": round(10 * np.log10(1.0 / max(mse, 1e-10)), 2)},
            "attacked": {"kind": "image", "png": _png_b64(attacked),
                         "psnr": round(10 * np.log10(1.0 / max(mse_a, 1e-10)), 2)},
            "decoded": {"kind": "bits", "bits": dec_bits.tolist(),
                        "ref": bits.tolist()},
            "metrics": {"ber": round(errs / max(L, 1), 4),
                        "bit_errors": errs, "n_bits": int(L),
                        "psnr_embed": round(10 * np.log10(1.0 / max(mse, 1e-10)), 2),
                        "psnr_attacked": round(10 * np.log10(1.0 / max(mse_a, 1e-10)), 2)},
        },
    }


def op_trace(d):
    """逐积木前向追踪: 每块输出缩略图 (特征图取通道均值) + 形状。"""
    spec = NetSpec(d["spec"])
    built = spec.build()
    import numpy as np
    try:
        import torch
    except ImportError:
        return {"ok": False, "error": "缺 torch"}
    size = next(v[1] for v in spec.inputs.values() if len(v) == 3)
    msg_len = next((v[0] for v in spec.inputs.values() if len(v) == 1), None)
    inp = {}
    if "image" in spec.inputs:
        inp["image"] = torch.from_numpy(np.ascontiguousarray(
            _demo_cover(size).transpose(2, 0, 1)))[None].float()
    if msg_len and "message" in spec.inputs:
        rng = np.random.default_rng(0)
        inp["message"] = torch.from_numpy(
            rng.integers(0, 2, size=msg_len).astype(np.float32))[None]
    out, env = built.forward_trace(inp)
    thumbs = {}
    for k, v in env.items():
        thumbs[k] = {"shape": list(v.shape) if hasattr(v, "shape") else None,
                     **_thumb(v)}
    return {"ok": True, "output": built.output_id, "thumbs": thumbs}


def op_panorama(d):
    """编码器 + 攻击层 + 解码器**一次前向**的整链追踪。

    和 op_trace(单独一侧) 的区别: 这里 decoder 的输入是编码器真输出再经攻击层,
    所以中间图、PSNR、BER 都是同一条数据流上的, 能整体看懂一个水印框架。
    返回 enc/dec 两侧的逐积木 thumbs + 链路节点 + 指标。
    """
    import numpy as np
    import torch

    try:
        fw = str(d.get("framework") or "hidden")
        ck = None
        # 传统 (非学习) 算法没有积木链, 用闭包跑同一条链路, 只画算法块
        if fw.startswith("algo:") or fw == "lsb_toy":
            from wmflow.model_zoo import resolve as _resolve
            model = _resolve({"framework": fw, "msg_len": d.get("msg_len"),
                              "size": d.get("size") or 128})
            size, msg_len = int(model["size"]), int(model["msg_len"])
            cover = _demo_cover(size, d.get("cover_upload"))
            seed = int(d.get("seed", 0))
            bits = np.random.default_rng(seed).integers(0, 2, size=msg_len).astype(np.uint8)
            strength = float(d.get("strength", 1.0))
            emb = model["encode"](cover, bits, strength)
            attacked = np.ascontiguousarray(emb)
            layer = d.get("layer", "none") or "none"
            attack_params = {}
            if layer != "none":
                from wmflow.nodes_core import run_layer
                attacked, attack_params = run_layer(
                    layer, attacked, np.random.default_rng(seed + 1))
            dec_bits = model["decode"](attacked)
            L = min(len(dec_bits), len(bits))
            errs = int(np.sum(dec_bits[:L] != bits[:L]))
            mse = float(np.mean((emb - cover) ** 2))
            mse_a = float(np.mean((attacked - cover) ** 2))
            return {
                "ok": True, "framework": fw, "note": model["note"],
                "size": size, "msg_len": msg_len, "layer": layer,
                "attack_params": attack_params, "algorithmic": True,
                "enc": {"spec": None, "output": None, "thumbs": {},
                        "title": model["note"] + " · 嵌入"},
                "dec": {"spec": None, "output": None, "thumbs": {},
                        "title": model["note"] + " · 提取"},
                "nodes": {
                    "cover": {"kind": "image", "png": _png_b64(cover)},
                    "message": {"kind": "bits", "bits": bits.astype(np.uint8).tolist()},
                    "embedded": {"kind": "image", "png": _png_b64(emb),
                                 "psnr": round(float(10 * np.log10(1 / max(mse, 1e-10))), 2)},
                    "attacked": {"kind": "image", "png": _png_b64(attacked),
                                 "psnr": round(float(10 * np.log10(1 / max(mse_a, 1e-10))), 2)},
                    "decoded": {"kind": "bits", "bits": np.asarray(dec_bits).tolist(),
                                "ref": bits.astype(np.uint8).tolist()},
                },
                "metrics": {"ber": round(errs / max(L, 1), 4), "bit_errors": errs,
                            "n_bits": L,
                            "psnr_embed": round(float(10 * np.log10(1 / max(mse, 1e-10))), 2),
                            "psnr_attacked": round(float(10 * np.log10(1 / max(mse_a, 1e-10))), 2)},
            }
        # 模型来源优先级与 model_zoo.resolve 一致: 组装台暂存 > ckpt > 内置配方
        if d.get("enc_spec") and d.get("dec_spec"):
            enc_s, dec_s = NetSpec(d["enc_spec"]), NetSpec(d["dec_spec"])
            note = "组装台暂存结构"
        else:
            ck = None
            if d.get("ckpt_path"):
                from wmflow.train import RUNS_DIR
                real = os.path.realpath(d["ckpt_path"])
                runs_root = os.path.realpath(RUNS_DIR)
                if not (real == runs_root or real.startswith(runs_root + os.sep)):
                    raise ValueError("ckpt 须在 runs/ 目录下")
                ck = torch.load(real, map_location="cpu", weights_only=True)
            if ck is not None:
                enc_s, dec_s = NetSpec(ck["spec_enc"]), NetSpec(ck["spec_dec"])
                note = f"训练权重 ({ck.get('recipe') or ck.get('framework') or 'ckpt'})"
            else:
                if fw.startswith("custom:"):
                    from wmflow import custom_recipes as crec
                    enc_s, dec_s, _meta = crec.pair(fw.split(":", 1)[1])
                elif fw in RECIPES:
                    enc_s, dec_s, _meta = RECIPES[fw]()
                else:
                    raise ValueError(f"未知框架 '{fw}'")
                note = "内置配方"
        size = int(enc_s.inputs["image"][1])
        msg_len = int(enc_s.inputs["message"][0])
        # 跨框架混搭时 dec 的 bit_head 消息长要和 enc 对齐
        want = msg_len
        heads = [{"id": m["id"], "params": {"msg_len": want}}
                 for m in dec_s.modules if m["type"] == "bit_head"]
        if heads and dec_s.modules[-1].get("params", {}).get("msg_len") != want:
            dec_s = dec_s.apply_patch(heads)

        enc_b, dec_b = enc_s.build(), dec_s.build()
        enc_m, dec_m = enc_b.as_module(), dec_b.as_module()
        if ck is not None:
            enc_m.load_state_dict(ck["enc"])
            dec_m.load_state_dict(ck["dec"])
        enc_m.eval(); dec_m.eval()

        cover = _demo_cover(size, d.get("cover_upload"))
        seed = int(d.get("seed", 0))
        bits = np.random.default_rng(seed).integers(0, 2, size=msg_len).astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(cover.transpose(2, 0, 1)))[None].float()
        m = torch.from_numpy(bits)[None]
        with torch.no_grad():
            emb, env_e = enc_b.forward_trace({"image": x, "message": m})
            strength = float(d.get("strength", 1.0))
            emb_np = (1 - strength) * cover + strength * np.clip(
                emb[0].permute(1, 2, 0).cpu().numpy(), 0, 1)
            attacked = np.ascontiguousarray(emb_np)
            layer = d.get("layer", "none") or "none"
            attack_params = {}
            if layer != "none":
                from wmflow.nodes_core import run_layer
                attacked, attack_params = run_layer(
                    layer, attacked, np.random.default_rng(seed + 1))
            ax = torch.from_numpy(np.ascontiguousarray(attacked.transpose(2, 0, 1)))[None].float()
            logits, env_d = dec_b.forward_trace({"image": ax})
            dec_bits = (logits[0] > 0).cpu().numpy().astype(np.uint8)

        def thumbs_of(env, spec):
            inp = set(spec.inputs)
            return {k: {"shape": list(v.shape) if hasattr(v, "shape") else None,
                        **_thumb(v)}
                    for k, v in env.items() if k not in inp}

        errs = int(np.sum(dec_bits != bits.astype(np.uint8)))
        mse = float(np.mean((emb_np - cover) ** 2))
        mse_a = float(np.mean((attacked - cover) ** 2))
        return {
            "ok": True, "framework": fw, "note": note,
            "size": size, "msg_len": msg_len, "layer": layer,
            "attack_params": attack_params,
            "enc": {"spec": enc_s.spec, "output": enc_b.output_id,
                    "thumbs": thumbs_of(env_e, enc_s)},
            "dec": {"spec": dec_s.spec, "output": dec_b.output_id,
                    "thumbs": thumbs_of(env_d, dec_s)},
            "nodes": {
                "cover": {"kind": "image", "png": _png_b64(cover)},
                "message": {"kind": "bits", "bits": bits.astype(np.uint8).tolist()},
                "embedded": {"kind": "image", "png": _png_b64(emb_np),
                             "psnr": round(float(10 * np.log10(1 / max(mse, 1e-10))), 2)},
                "attacked": {"kind": "image", "png": _png_b64(attacked),
                             "psnr": round(float(10 * np.log10(1 / max(mse_a, 1e-10))), 2)},
                "decoded": {"kind": "bits", "bits": dec_bits.tolist(),
                            "ref": bits.astype(np.uint8).tolist()},
            },
            "metrics": {"ber": round(errs / msg_len, 4), "bit_errors": errs,
                        "n_bits": msg_len,
                        "psnr_embed": round(float(10 * np.log10(1 / max(mse, 1e-10))), 2),
                        "psnr_attacked": round(float(10 * np.log10(1 / max(mse_a, 1e-10))), 2)},
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ---------------------------------------------------------------- 数据集/训练
_env_roots = os.environ.get("WMFLOW_FS_ROOTS")
FS_ROOTS = ([r for r in _env_roots.split(os.pathsep) if r] if _env_roots
            else ["/home/lpl2025", "/data", "/mnt", "/root"])


def op_defaults(_d):
    """前端默认值: 优先 /mnt/xsj2023/Datasets，逐台探测常见数据集根兜底。
    8GPU 上该路径已软链到 /data/xsj/dataset；其他机器若没有则回退候选，
    避免目录浏览器一进来就报「不是目录」。"""
    candidates = [
        "/mnt/xsj2023/Datasets", "/mnt/xsj2023", "/mnt/lpl/datasets",
        "/data/xsj/dataset", "/data/hsj/Datasets", "/data",
    ]
    pref = candidates[0]
    root = next((p for p in candidates if os.path.isdir(p)), "")
    if not root:
        root = next((r for r in FS_ROOTS if os.path.isdir(r)), "")
    exists = os.path.isdir(pref)
    return {"ok": True, "dataset_root": root, "preferred": pref,
            "preferred_exists": exists, "fs_roots": FS_ROOTS,
            "candidates": candidates}


def op_fs(d):
    """服务器目录浏览: 子目录 + 图片数 (数据集选择用)。"""
    import os
    from wmflow.train import scan_dataset
    path = d.get("path", "")
    if not path:
        return {"roots": [r for r in FS_ROOTS if os.path.isdir(r)]}
    real = os.path.realpath(path)
    if not any(real == r or real.startswith(r + os.sep) for r in FS_ROOTS):
        return {"error": f"路径须在 {FS_ROOTS} 之下"}
    if not os.path.isdir(real):
        return {"error": f"不是目录: {real}"}
    # 校验走 realpath（防越界），浏览保留用户输入的路径写法：
    # 8GPU 上 /mnt/xsj2023/Datasets 是软链，若传 realpath 会让子目录路径
    # 变成 /data/xsj/dataset/...，与用户选的默认根不一致。
    info = scan_dataset(path)
    info["parent"] = os.path.dirname(path.rstrip("/")) or "/"
    return info


def _under_roots(path: str):
    """路径是否落在 FS_ROOTS 白名单内 → (realpath, 错误信息)。"""
    real = os.path.realpath(path)
    roots = [os.path.realpath(r) for r in FS_ROOTS]
    if not any(real == r or real.startswith(r + os.sep) for r in roots):
        return real, f"路径须在 {FS_ROOTS} 之下"
    if not os.path.isdir(real):
        return real, f"目录不存在: {real}"
    return real, None


def op_train_start(d):
    """启动训练。数据集路径必须落在 FS_ROOTS 白名单内 (与目录浏览同一约束,
    否则可绕过白名单让服务器读任意目录); 顺带校验 val_ratio 合法性。

    两类结构来源:
      - framework 内置/自定义配方 (custom:<名>) —— 老路径
      - enc_spec + dec_spec (组装台当前结构) —— 直接开训, 不必先存配方
    """
    from wmflow.train import start_training, ATTACKS
    cfg = dict(d)
    dp = str(cfg.get("dataset_path", "") or "")
    if not dp:
        return {"ok": False, "error": "缺数据集路径 dataset_path"}
    real, err = _under_roots(dp)
    if err:
        return {"ok": False, "error": err}

    bench = bool(cfg.get("enc_spec") and cfg.get("dec_spec"))
    if bench:
        try:
            enc = NetSpec(cfg["enc_spec"])
            NetSpec(cfg["dec_spec"])
            enc.build()
            if "message" not in enc.inputs:
                return {"ok": False, "error": "encoder 侧缺 message 输入 (不是编码器)"}
        except Exception as e:
            return {"ok": False, "error": f"组装台结构非法: {e}"}
        cfg["framework"] = cfg.get("framework") or "bench"
    elif not cfg.get("framework"):
        return {"ok": False, "error": "缺参数 framework (或传组装台结构 enc_spec/dec_spec)"}

    try:
        vr = float(cfg.get("val_ratio", 0.1))
    except (TypeError, ValueError):
        return {"ok": False, "error": "val_ratio 必须是数字"}
    if not (0.0 <= vr < 1.0):
        return {"ok": False, "error": f"val_ratio 须在 [0,1) 区间, 当前 {vr}"}
    cfg["val_ratio"] = vr
    cfg["dataset_path"] = real
    att = [a for a in cfg.get("attacks", []) if a in ATTACKS]
    cfg["attacks"] = att or ["combo"]
    return {"ok": True, "result": start_training(cfg)}


# ---------------------------------------------------------------- 批量评测
def op_eval_start(d):
    """启动批量评测 (后台线程, 结果轮询 /api/eval_status)。"""
    cfg = dict(d)
    dp = str(cfg.get("dataset_path", "") or "").strip()
    if dp:
        real, err = _under_roots(dp)
        if err:
            return {"ok": False, "error": err}
        cfg["dataset_path"] = real
    else:
        cfg["dataset_path"] = ""
    try:
        if cfg.get("enc_spec") and cfg.get("dec_spec"):
            cfg["framework"] = cfg.get("framework") or "bench"
        return {"ok": True, "result": ev.start_eval(cfg)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def op_eval_status(_d):
    return {"ok": True, "state": ev.STATE.snapshot()}


def op_eval_stop(_d):
    return {"ok": True, "msg": ev.stop_eval()}


def op_eval_csv(_d):
    """把最近一次评测结果导成 CSV 文本。"""
    res = ev.STATE.result or {}
    if not res.get("rows"):
        return {"ok": False, "error": "还没有评测结果"}
    name = str(res.get("model", {}).get("framework") or "model").replace(":", "-")
    return {"ok": True, "filename": f"eval_{name}_{time.strftime('%m%d_%H%M%S')}.csv",
            "csv": ev.result_csv(res)}


def op_train_status(_d):
    from wmflow.train import STATE
    return {"ok": True, "state": STATE.snapshot()}


def op_train_stop(_d):
    from wmflow.train import STATE
    STATE.stop_flag = True
    return {"ok": True, "msg": "停止信号已发"}


def op_runs(_d):
    """列出训练产出 ckpt (供 run_demo 加载)。"""
    from wmflow.train import RUNS_DIR
    import os
    out = []
    if os.path.isdir(RUNS_DIR):
        for name in sorted(os.listdir(RUNS_DIR), reverse=True)[:10]:
            rd = os.path.join(RUNS_DIR, name)
            cks = sorted(f for f in os.listdir(rd) if f.endswith(".pt"))
            if cks:
                out.append({"run": name,
                            "ckpt": os.path.join(rd, cks[-1]),
                            "n_ckpts": len(cks)})
    return {"runs": out}


_LEGACY_META: dict = {}


def _legacy_ckpt_meta(run_dir: str, cks: list):
    """旧 run (无 history.json): 从最新 ckpt 抠框架/尺寸/消息长等摘要。
    weights_only=True 加载, 按 (路径, mtime) 进程内缓存避免每次请求都读大文件。"""
    import os
    if not cks:
        return None
    newest = os.path.join(run_dir, cks[-1])
    try:
        mt = os.path.getmtime(newest)
    except OSError:
        return None
    cached = _LEGACY_META.get(newest)
    if cached and cached.get("_mtime") == mt:
        return {k: v for k, v in cached.items() if k != "_mtime"}
    try:
        import torch
        ck = torch.load(newest, map_location="cpu", weights_only=True)
        cfg = ck.get("config") or {}
        meta = {"framework": ck.get("framework"), "size": ck.get("size"),
                "msg_len": ck.get("msg_len"), "epochs": ck.get("epoch"),
                "attacks": cfg.get("attacks"),
                "dataset_path": cfg.get("dataset_path"), "_mtime": mt}
        _LEGACY_META[newest] = meta
        return {k: v for k, v in meta.items() if k != "_mtime"}
    except Exception:
        return None


def op_runs_list(_d):
    """跨 run 对比: 扫描 runs/, 汇总各 run 的 history.json (含逐 epoch 曲线数据)
    与 ckpt 数; 旧 run 降级为摘要 (无曲线)。"""
    from wmflow.train import RUNS_DIR
    import os
    out = []
    if not os.path.isdir(RUNS_DIR):
        return {"runs": out}
    for name in sorted(os.listdir(RUNS_DIR), reverse=True):
        rd = os.path.join(RUNS_DIR, name)
        if not os.path.isdir(rd):
            continue
        try:
            cks = sorted(f for f in os.listdir(rd) if f.endswith(".pt"))
        except OSError:
            continue
        rec = {"name": name, "n_ckpts": len(cks),
               "mtime": os.path.getmtime(rd), "history": None}
        hj = os.path.join(rd, "history.json")
        if os.path.isfile(hj):
            try:
                with open(hj, "r", encoding="utf-8") as f:
                    h = json.load(f)
                for k in ("framework", "recipe", "size", "msg_len",
                          "dataset_path", "n_images", "attacks", "epochs",
                          "batch_size", "lr", "strength", "val_ratio", "seed",
                          "started_at", "updated_at", "finished"):
                    rec[k] = h.get(k)
                rec["history"] = h.get("history") or []
            except Exception as e:
                rec["error"] = f"history.json 读取失败: {e}"
        else:
            rec["legacy"] = True
            meta = _legacy_ckpt_meta(rd, cks)
            if meta:
                rec.update(meta)
        out.append(rec)
    return {"runs": out}


def op_components(_d):
    """组件库: 各框架的积木段货架 + 自由单积木 + 我的配方。"""
    from wmflow.components import segment_spec, single_module_segments
    groups = []
    for fw, fn in RECIPES.items():
        enc, dec, meta = fn()
        groups.append({
            "framework": fw, "paper": meta.get("paper", ""),
            "encoder": segment_spec(enc.spec),
            "decoder": segment_spec(dec.spec),
        })
    return {"groups": groups, "modules": single_module_segments(),
            "custom": crec.list_all()}


def op_assemble(d):
    """组件段拼装 → NetSpec + 形状报告 + prompt。"""
    from wmflow.components import assemble
    try:
        spec_dict = assemble(d.get("segments", []),
                             d.get("mode", "encoder"),
                             int(d.get("msg_len", 64)),
                             int(d.get("size", 128)))
        ns = NetSpec(spec_dict)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "spec": ns.spec, "report": build_report(ns),
            "prompt": ns.render_prompt()}


# ---------------------------------------------------------------- 自定义配方
def _recipe_side(side, part):
    """解析配方一侧网络的来源: 组装台 bench(spec) / 内置框架 framework / 已存 custom。

    只允许一种来源字段; 同时给多个直接拒绝, 免得多余字段被静默忽略 (曾默认按 kind 取)。
    """
    if not isinstance(side, dict) or not side:
        raise ValueError(f"缺 {part} 侧网络 (可来自组装台/内置框架/已存配方)")
    given = [k for k in ("spec", "framework", "name") if side.get(k)]
    if len(given) > 1:
        raise ValueError(f"{part} 侧同时给了 {given}, 只能选一种来源")
    kind = side.get("kind") or (
        "bench" if side.get("spec") else
        "framework" if side.get("framework") else
        "custom" if side.get("name") else "")
    if kind == "bench":
        if not side.get("spec"):
            raise ValueError(f"{part} 侧声明来自组装台但没有 spec (先点构建校验)")
        return side["spec"]
    if kind == "framework":
        fw = side.get("framework")
        if fw not in RECIPES:
            raise ValueError(f"未知内置框架 '{fw}', 可选: {sorted(RECIPES)}")
        kw = {}
        if side.get("msg_len"):
            kw["msg_len"] = int(side["msg_len"])
        if side.get("size"):
            kw["size"] = int(side["size"])
        enc, dec, _meta = RECIPES[fw](**kw)
        return (enc if part == "encoder" else dec).spec
    if kind == "custom":
        enc, dec, _meta = crec.pair(side.get("name"))
        return (enc if part == "encoder" else dec).spec
    raise ValueError(f"不认识的来源 kind='{kind}' (bench/framework/custom)")


def op_recipe_save(d):
    """把组装台/混搭结果存成自定义配方 (自动对齐 dec 消息长 + 硬校验)。"""
    name = (d.get("name") or "").strip()
    if not name:
        return {"ok": False, "error": "配方名不能为空"}
    try:
        enc_spec = _recipe_side(d.get("encoder"), "encoder")
        dec_spec = _recipe_side(d.get("decoder"), "decoder")
        summary = crec.save(name, enc_spec, dec_spec,
                            title=d.get("title"), note=d.get("note", ""),
                            source=d.get("source"),
                            overwrite=bool(d.get("overwrite")))
    except FileExistsError as e:
        return {"ok": False, "exists": True, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "recipe": summary}


def op_recipe_list(_d):
    """列出全部自定义配方。"""
    return {"ok": True, "recipes": crec.list_all(),
            "dir": str(crec.CUSTOM_DIR)}


def op_recipe_get(d):
    """取一条配方: 两张 NetSpec + 形状报告 + prompt + 拆好的积木段 (可回组装台续改)。"""
    from wmflow.components import segment_spec
    try:
        rec = crec.get(d["name"])
    except Exception as e:
        return {"ok": False, "error": str(e)}
    enc, dec = NetSpec(rec["encoder"]), NetSpec(rec["decoder"])
    return {"ok": True, "recipe": rec,
            "report": {"encoder": build_report(enc), "decoder": build_report(dec)},
            "segments": {"encoder": segment_spec(enc.spec),
                         "decoder": segment_spec(dec.spec)},
            "prompt": enc.render_prompt() + "\n\n" + dec.render_prompt()}


def op_recipe_delete(d):
    try:
        crec.delete(d["name"])
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "name": d["name"]}


def op_recipe_export(d):
    """导出为 JSON 文本 (前端可复制/下载)。"""
    try:
        fname, text = crec.export(d["name"])
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "filename": fname, "json": text}


def op_recipe_import(d):
    """从粘贴的 JSON 导入配方 (name 可改名, overwrite 覆盖)。"""
    payload = d.get("json") or d.get("payload")
    if not payload:
        return {"ok": False, "error": "缺 JSON 内容"}
    try:
        summary = crec.import_json(payload, name=d.get("name") or None,
                                   overwrite=bool(d.get("overwrite")))
    except FileExistsError as e:
        return {"ok": False, "exists": True, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "recipe": summary}


# ---------------------------------------------------------------- 自定义积木
def op_module_list(_d):
    """列出全部自定义积木 (含源码, 供前端查看/编辑)。"""
    return {"ok": True, "modules": cmod.list_all(),
            "dir": str(cmod.CUSTOM_DIR),
            "builtin": sorted(MODULES.keys())}


def op_module_add(d):
    """新增/覆盖自定义积木 (编译+冒烟通过才落盘并注册)。"""
    try:
        summary = cmod.add(d.get("name") or "", layers=d.get("layers", ""),
                           category=d.get("category", "custom"),
                           params=d.get("params"), smoke_in=d.get("smoke_in"),
                           n_inputs=int(d.get("n_inputs", 1)),
                           source=d.get("source") or "",
                           note=d.get("note", ""),
                           overwrite=bool(d.get("overwrite")))
    except FileExistsError as e:
        return {"ok": False, "exists": True, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "module": summary,
            "builtin": sorted(MODULES.keys())}


def op_module_delete(d):
    try:
        cmod.delete(d["name"])
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "name": d["name"]}


# ---------------------------------------------------------------- agent
def op_agent(d):
    """自然语言 → LLM → 结构化动作 (改网络 / 新增积木) → 执行并回显。"""
    instruction = (d.get("instruction") or "").strip()
    if not instruction:
        return {"ok": False, "error": "指令不能为空"}

    spec = None
    if d.get("spec"):
        try:
            spec = NetSpec(d["spec"])
        except Exception as e:
            return {"ok": False, "error": f"spec 解析失败: {e}"}

    prompt = llm.agent_prompt(instruction, spec, d.get("extra_context", ""))
    try:
        raw = llm.call_llm(prompt, system="你是 wmflow 水印网络的架构助手, 只输出 JSON。")
    except Exception as e:
        return {"ok": False, "error": f"LLM 调用失败: {e}",
                "prompt": prompt,
                "hint": "在服务器设 WMFLOW_LLM_BASE_URL / WMFLOW_LLM_API_KEY / "
                        "WMFLOW_LLM_MODEL 环境变量后重启 webui"}

    try:
        parsed = llm.parse_agent_response(raw)
    except Exception as e:
        return {"ok": False, "error": f"回复解析失败: {e}", "raw": raw}

    summary = parsed["summary"]
    added, errors = [], []
    new_spec = spec.spec if spec is not None else None
    for act in parsed["actions"]:
        if not isinstance(act, dict):
            errors.append(f"动作应为对象, 实得 {act!r}")
            continue
        kind = act.get("kind")
        try:
            if kind == "module_add":
                mod = act.get("module") or {}
                r = cmod.add(mod.get("name") or "", layers=mod.get("layers", ""),
                             category=mod.get("category", "custom"),
                             params=mod.get("params"),
                             smoke_in=mod.get("smoke_in"),
                             n_inputs=int(mod.get("n_inputs", 1)),
                             source=mod.get("source") or "",
                             note=mod.get("note", ""),
                             overwrite=bool(mod.get("overwrite")))
                added.append(r["name"])
            elif kind == "patch":
                if new_spec is None:
                    raise ValueError("patch 动作需要当前网络 (spec)")
                new_spec = NetSpec(new_spec).apply_patch(act.get("patch") or []).spec
            else:
                errors.append(f"未知动作 kind='{kind}' (patch/module_add)")
        except Exception as e:
            errors.append(f"[{kind}] {e}")

    return {"ok": not errors, "summary": summary,
            "new_spec": new_spec, "added_modules": added, "errors": errors,
            "raw": raw}



def op_chain_repair(d):
    """验证并修复用户组装的 encoder→attack→decoder 整链路。"""
    enc = d.get("encoder_spec")
    dec = d.get("decoder_spec")
    if not isinstance(enc, dict) or not isinstance(dec, dict):
        return {"ok": False, "error": "请先暂存 encoder 与 decoder 两侧结构"}
    diagnostic = d.get("diagnostic", "")
    if not isinstance(diagnostic, str):
        diagnostic = str(diagnostic)
    layer = d.get("attack_layer") or "none"
    try:
        from wmflow.chain_repair import repair_chain
        return repair_chain(enc, dec, diagnostic=diagnostic,
                            attack_layer=str(layer),
                            max_rounds=d.get("max_rounds", 2))
    except Exception as exc:
        return {"ok": False, "error": f"整链路修复失败: {type(exc).__name__}: {exc}"}

OPS = {
    "modules": op_modules, "recipes": op_recipes, "build": op_build,
    "swap": op_swap, "prompt": op_prompt, "apply_reply": op_apply_reply,
    "forward": op_forward, "run_demo": op_run_demo, "trace": op_trace,
    "panorama": op_panorama,
    "layers": op_layers, "defaults": op_defaults,
    "fs": op_fs, "train_start": op_train_start, "train_status": op_train_status,
    "train_stop": op_train_stop, "runs": op_runs, "runs_list": op_runs_list,
    "eval_start": op_eval_start, "eval_status": op_eval_status,
    "eval_stop": op_eval_stop, "eval_csv": op_eval_csv,
    "components": op_components, "assemble": op_assemble,
    "recipe_save": op_recipe_save, "recipe_list": op_recipe_list,
    "recipe_get": op_recipe_get, "recipe_delete": op_recipe_delete,
    "recipe_export": op_recipe_export, "recipe_import": op_recipe_import,
    "module_list": op_module_list, "module_add": op_module_add,
    "module_delete": op_module_delete, "agent": op_agent,
    "chain_repair": op_chain_repair,
    "ui_log": op_ui_log, "ui_log_add": op_ui_log_add,
    "ui_log_clear": op_ui_log_clear,
}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(
            body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self):
        """token 为空则不鉴权; 否则校验请求头或 query 里的 token。"""
        if not TOKEN:
            return True
        given = self.headers.get("X-Wmflow-Token", "")
        if not given:
            given = parse_qs(urlparse(self.path).query).get("token", [""])[0]
        return hmac.compare_digest(str(given), TOKEN)

    def _deny(self):
        self._send(401, {"ok": False,
                         "error": "未授权: 请在 URL 加 ?token=... 或在请求头带 X-Wmflow-Token"})

    def do_GET(self):
        # 先剥掉 ?query 再匹配路径: 否则 `/?token=...` 这种带参首页会落到 404
        # (token 鉴权模式下文档/e2e 都用 `/?token=xxx` 打开页面)。
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, read_index_html(),
                       "text/html; charset=utf-8")
        elif path == "/favicon.ico":
            self._send(204, b"")
        elif path.startswith("/api/"):
            if not self._authorized():
                self._deny()
                return
            op = path[len("/api/"):]
            if op in OPS:
                try:
                    result = OPS[op]({})
                    if op in _LOGGED_OPS:
                        ui_log("api", op, "GET")
                    self._send(200, result)
                except Exception as e:
                    ui_log("error", op, "GET", traceback.format_exc())
                    self._send(500, {"error": str(e)})
            else:
                self._send(404, {"error": f"未知接口 {op}"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            self._deny()
            return
        ln = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(ln) or b"{}"
        try:
            # 浏览器是 UTF-8; Windows 下 curl/PowerShell 手搓请求可能是 GBK,
            # 先按 UTF-8 解, 失败再按 gb18030 兜一次 (中文配方名/备注别直接 400)。
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("gb18030")
            d = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            self._send(400, {"error": f"JSON 解析失败: {e}"})
            return
        op = self.path[len("/api/"):].split("?")[0] if self.path.startswith("/api/") else ""
        if op not in OPS:
            self._send(404, {"error": f"未知接口 {op}"})
            return
        try:
            result = OPS[op](d)
            if op in _LOGGED_OPS:
                # 参数只留摘要, 别把 base64 图片/长 prompt 写进日志
                brief = {k: (str(v)[:80] if k != "cover_upload" else "<upload>")
                         for k, v in list(d.items())[:8]}
                ui_log("api", op, json.dumps(brief, ensure_ascii=False))
            self._send(200, result)
        except Exception as e:
            ui_log("error", op, json.dumps(
                {k: str(v)[:80] for k, v in list(d.items())[:6]},
                ensure_ascii=False), traceback.format_exc())
            self._send(500, {"error": str(e)})

    def log_message(self, fmt, *args):  # 安静点
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--token", default=None,
                    help="访问令牌; 缺省读 WMFLOW_WEBUI_TOKEN, 为空则不鉴权")
    args = ap.parse_args()
    global TOKEN
    TOKEN = args.token or os.environ.get("WMFLOW_WEBUI_TOKEN") or ""
    # 启动时把已落盘的自定义积木注册进 MODULES (失败只告警不阻断启动)
    try:
        ok_names, errs = cmod.load_all()
        if ok_names:
            print(f"wmflow 自定义积木已加载: {', '.join(ok_names)}")
        for e in errs:
            print(f"[warn] 自定义积木加载失败 {e['name']}: {e['error']}")
    except Exception as e:
        print(f"[warn] 自定义积木加载异常: {e}")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    tip = " (已启用 token 鉴权)" if TOKEN else " (未鉴权, 勿映射公网)"
    print(f"wmflow webui: http://{args.host}:{args.port}{tip}  "
          f"(远程: http://<服务器IP>:{args.port}; 端口不通走 SSH 隧道 "
          f"ssh -L {args.port}:localhost:{args.port} lpl2025@<服务器IP>)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
