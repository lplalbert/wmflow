"""模型解析层: 把「框架 / 自定义配方 / ckpt / 组装台结构 / 传统算法」统一成
同一组 encode/decode 闭包, 供流水线 (run_demo)、批量评测 (evaluate)、命令行共用。

优先级 (与既往裁决一致):
    ckpt 的结构快照 > 显式混搭 spec > 自定义配方 > 内置配方
传入 `d` 的字段:
    framework: 内置框架名 / "custom:<名>" / "algo:<名>"
    custom_recipe: 等价写法 (配方名)
    ckpt_path: runs/ 下的 .pt (带 spec_enc/spec_dec 快照)
    enc_spec/dec_spec: 组装台两段 NetSpec (显式混搭)
    size: 仅在内置配方/算法无固定尺寸时使用

返回 dict:
    encode(cover, bits, strength) / decode(img) / msg_len / size /
    status('trained'|'untrained'|'algorithmic') / note / framework / trained
"""
from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np

from . import classic
from . import custom_recipes as crec
from .netspec import NetSpec
from .recipes import RECIPES


def resolve(d: Dict[str, Any]) -> Dict[str, Any]:
    """解析模型来源 → encode/decode 闭包 + 元信息 (见模块 docstring)。"""
    fw = str(d.get("framework") or "hidden")

    # 传统 (非学习) 算法: 不走 torch, 也没有结构快照
    if fw.startswith("algo:"):
        name = fw.split(":", 1)[1]
        model = classic.make(name, msg_len=d.get("msg_len"),
                             size=d.get("size"))
        status = "algorithmic"
        return {
            "encode": lambda cover, bits, s: model.encode(cover, bits, s),
            "decode": lambda img: model.decode(img),
            "msg_len": model.msg_len, "size": int(d.get("size") or 128),
            "status": status, "trained": False,
            "framework": fw, "note": model.title,
            "algo": name,
        }
    # 兼容旧入口: lsb_toy 视作算法模型的别名
    if fw == "lsb_toy" and not d.get("ckpt_path") and not d.get("enc_spec"):
        model = classic.make("lsb", msg_len=d.get("msg_len") or 64,
                             size=d.get("size"))
        return {
            "encode": lambda cover, bits, s: model.encode(cover, bits, s),
            "decode": lambda img: model.decode(img),
            "msg_len": model.msg_len, "size": int(d.get("size") or 128),
            "status": "algorithmic", "trained": False,
            "framework": "algo:lsb", "note": "LSB 玩具嵌入 (确定性算法)",
            "algo": "lsb",
        }

    explicit_mix = bool(d.get("enc_spec"))
    recipe_name = d.get("custom_recipe")
    if not recipe_name and fw.startswith("custom:"):
        recipe_name = fw.split(":", 1)[1]

    ck = None
    note = None
    ckpt_path = d.get("ckpt_path")
    if ckpt_path:
        import torch
        from .train import RUNS_DIR
        real = os.path.realpath(ckpt_path)
        runs_root = os.path.realpath(RUNS_DIR)
        # 前缀校验必须带分隔符, 否则 /path/runs_evil 会被误判成在 /path/runs 下
        if not (real == runs_root or real.startswith(runs_root + os.sep)):
            raise ValueError("ckpt 须在 runs/ 目录下")
        try:
            # ckpt 只含基本类型+张量: weights_only=True 防恶意 pickle 注入
            ck = torch.load(real, map_location="cpu", weights_only=True)
        except Exception as e:
            raise ValueError(f"ckpt 读取失败: {e}")

    if ck is not None and not explicit_mix:
        enc, dec = NetSpec(ck["spec_enc"]), NetSpec(ck["spec_dec"])
        size = int(ck.get("size") or enc.inputs["image"][1])
        src = ck.get("recipe") or ck.get("framework") or "ckpt"
        if recipe_name:
            try:
                cur_e, cur_d, _m = crec.pair(recipe_name)
                same = (cur_e.spec.get("modules") == ck["spec_enc"].get("modules")
                        and cur_d.spec.get("modules") == ck["spec_dec"].get("modules"))
                if not same:
                    note = (f"配方 {recipe_name} 的结构已被改动, "
                            f"实际按 ckpt 训练时的结构快照渲染")
            except Exception:
                note = f"配方 {recipe_name} 已不存在, 按 ckpt 的结构快照渲染"
        elif fw not in ("custom", "lsb_toy", src):
            note = (f"已按 ckpt 结构快照 ({src} {size}²/"
                    f"{ck.get('msg_len')}bit) 渲染, 忽略所选框架 {fw}")
    else:
        size = int(d.get("size", 128))
        if explicit_mix:
            enc, dec = NetSpec(d["enc_spec"]), NetSpec(d["dec_spec"])
            size = int(d["enc_spec"]["input"]["image"][1])
            # dec 的 bit_head 消息长对齐 enc (跨框架混搭 30bit <-> 256bit)
            want = enc.inputs["message"][0]
            heads = [{"id": m["id"], "params": {"msg_len": want}}
                     for m in dec.modules if m["type"] == "bit_head"]
            if heads and dec.modules[-1].get("params", {}).get("msg_len") != want:
                dec = dec.apply_patch(heads)
        elif recipe_name:
            enc, dec, _meta = crec.pair(recipe_name)
        else:
            if fw not in RECIPES:
                raise ValueError(f"未知框架 '{fw}' (内置: {sorted(RECIPES)}, "
                                 f"自定义配方用 custom:<名>, 传统算法用 algo:<名>)")
            enc, dec, _meta = RECIPES[fw]()

    eb, db = enc.build(), dec.build()
    # 尺寸以结构为准: 配方/配方文件自带固定尺寸, 表单里的 size 只在没有结构时用
    # (曾按表单 size 造载体、按结构 128 建网 → concat 尺寸对不上直接崩)
    size = int(enc.inputs["image"][1])
    msg_len = int(enc.inputs["message"][0])
    enc_mod, dec_mod = eb.as_module(), db.as_module()   # 只建一次, 权重就落这个实例
    enc_mod.eval()
    dec_mod.eval()
    status = "untrained"
    if ck is not None:
        try:
            enc_mod.load_state_dict(ck["enc"])
            dec_mod.load_state_dict(ck["dec"])
        except Exception as e:
            raise ValueError(f"ckpt 与当前结构不匹配 (权重无法载入): {e}")
        status = "trained"

    def encode(cover, bits, s):
        import torch
        x = torch.from_numpy(np.ascontiguousarray(
            cover.transpose(2, 0, 1)))[None].float()
        m = torch.from_numpy(np.asarray(bits, dtype=np.float32))[None]
        with torch.no_grad():
            y = enc_mod({"image": x, "message": m})[0]
        out = y.permute(1, 2, 0).cpu().numpy()
        return (1 - s) * cover + s * np.clip(out, 0, 1)

    def decode(img):
        import torch
        x = torch.from_numpy(np.ascontiguousarray(
            img.transpose(2, 0, 1)))[None].float()
        with torch.no_grad():
            logit = dec_mod({"image": x})[0]
        # bit_head 出的是 logits (Linear 无激活), BCEWithLogits 的判决边界是 0
        return (logit > 0).cpu().numpy().astype(np.uint8)

    return {"encode": encode, "decode": decode, "msg_len": msg_len,
            "size": size, "status": status, "trained": status == "trained",
            "note": note, "framework": fw}
