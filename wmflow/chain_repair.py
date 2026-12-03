"""整条水印网络链路的诊断与受约束自动修复 Agent。

仅接受 encoder/decoder NetSpec patch。每轮候选都必须通过 build、前向、消息
长度、训练损失反传、有限梯度和指定攻击提取检查；未通过的候选不会返回为可载入结果。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

import numpy as np

from .netspec import NetSpec

MAX_REPAIR_ROUNDS = 2
MAX_IMAGE_SIDE = 512
MAX_IMAGE_PIXELS = 256 * 256
MAX_MODULES = 128


def validate_chain(encoder_spec: Dict[str, Any], decoder_spec: Dict[str, Any],
                   attack_layer: str = "none", seed: int = 17) -> Dict[str, Any]:
    """在 CPU 上跑一轮小批量训练梯度和推理攻击，返回定位信息而非抛异常。"""
    stage = "读取结构"
    torch_rng_state = None
    try:
        import torch
        torch_rng_state = torch.random.get_rng_state()
        import torch.nn.functional as F
        from .nodes_core import all_layer_names, run_layer

        enc = NetSpec(encoder_spec)
        dec = NetSpec(decoder_spec)
        ei, di = enc.inputs, dec.inputs
        if "image" not in ei or "message" not in ei:
            raise ValueError("encoder 输入必须包含 image 和 message")
        if "image" not in di:
            raise ValueError("decoder 输入必须包含 image")
        image_shape = tuple(ei["image"])
        dec_image_shape = tuple(di["image"])
        msg_shape = tuple(ei["message"])
        if len(image_shape) != 3 or len(dec_image_shape) != 3:
            raise ValueError("image 输入形状须为 [C,H,W]")
        if len(msg_shape) != 1:
            raise ValueError("message 输入形状须为 [msg_len]")
        if image_shape != dec_image_shape:
            raise ValueError(f"编解码 image 输入不一致: encoder={image_shape}, decoder={dec_image_shape}")
        if image_shape[0] != 3:
            raise ValueError(f"当前训练链要求 RGB 三通道，实际 encoder image={image_shape}")
        if image_shape[1] != image_shape[2] or image_shape[1] < 16:
            raise ValueError(f"当前链路要求正方形且边长≥16，实际 {image_shape[1:]}")
        if image_shape[1] > MAX_IMAGE_SIDE:
            raise ValueError(f"链路 smoke 限制最大边长 {MAX_IMAGE_SIDE}，实际 {image_shape[1]}")
        msg_len = msg_shape[0]
        if msg_len <= 0 or msg_len > 512:
            raise ValueError(f"链路 smoke 的 message 长度须在 1..512，实际 {msg_len}")
        if image_shape[1] * image_shape[2] > MAX_IMAGE_PIXELS:
            raise ValueError(f"链路 smoke 限制输入不超过 {MAX_IMAGE_PIXELS} 像素，实际 {image_shape[1]}×{image_shape[2]}")
        for side, net_spec in (("encoder", enc.spec), ("decoder", dec.spec)):
            if len(net_spec.get("modules", [])) > MAX_MODULES:
                raise ValueError(f"{side} 最多检查 {MAX_MODULES} 个模块")
            for module in net_spec.get("modules", []):
                params = module.get("params") or {}
                for key in ("in_ch", "out_ch", "ch", "growth"):
                    value = params.get(key)
                    if value is not None and (not isinstance(value, int) or value < 1 or value > 1024):
                        raise ValueError(f"积木 {module.get('id')} 参数 {key} 超出 1..1024: {value!r}")
                value = params.get("n_layers")
                if value is not None and (not isinstance(value, int) or value < 1 or value > 64):
                    raise ValueError(f"积木 {module.get('id')} 参数 n_layers 超出 1..64: {value!r}")
        if attack_layer not in all_layer_names():
            raise ValueError(f"未知攻击层 {attack_layer!r}")

        stage = "encoder/decoder build"
        eb, db = enc.build(), dec.build()
        enc_net, dec_net = eb.as_module().cpu(), db.as_module().cpu()
        enc_net.train()
        dec_net.train()

        stage = "前向与输出形状"
        local_rng = torch.Generator(device="cpu").manual_seed(int(seed))
        batch = 2
        cover = torch.rand((batch, *image_shape), dtype=torch.float32, generator=local_rng)
        bits = torch.randint(0, 2, (batch, msg_len), dtype=torch.int64,
                             generator=local_rng).float()
        marked = enc_net({"image": cover, "message": bits})
        expected_image = (batch, *image_shape)
        if tuple(marked.shape) != expected_image:
            raise ValueError(f"encoder 输出应为 {expected_image}，实际 {tuple(marked.shape)}；检查输出积木/残差接线")
        logits = dec_net({"image": marked.clamp(0, 1)})
        if tuple(logits.shape) != (batch, msg_len):
            raise ValueError(f"decoder logits 应为 {(batch, msg_len)}，实际 {tuple(logits.shape)}；检查 bit_head.msg_len 与 encoder.message")
        if not torch.isfinite(marked).all() or not torch.isfinite(logits).all():
            raise ValueError("前向输出出现 NaN/Inf")

        stage = "训练梯度"
        loss_image = F.mse_loss(marked, cover)
        loss_message = F.binary_cross_entropy_with_logits(logits, bits)
        loss = loss_image + loss_message
        if not torch.isfinite(loss):
            raise ValueError("训练 smoke loss 出现 NaN/Inf")
        loss.backward()
        grad_report = {}
        for side, net in (("encoder", enc_net), ("decoder", dec_net)):
            missing = []
            for module_id, module in net.blocks.items():
                params = [p for p in module.parameters() if p.requires_grad]
                if not params:  # 无参数融合节点 (如 residual_add) 不参与梯度门禁
                    continue
                grads = [p.grad for p in params if p.grad is not None]
                nonfinite = any(not bool(torch.isfinite(g).all().item()) for g in grads)
                nonzero = any(torch.count_nonzero(g).item() > 0 for g in grads)
                if not grads or nonfinite or not nonzero:
                    missing.append(module_id)
            grad_report[side] = {"missing_or_zero_modules": missing}
            if missing:
                raise ValueError(f"{side} 以下积木没有有效梯度: {', '.join(missing)}；检查 output/from 接线和 loss 路径")

        stage = f"攻击测试 ({attack_layer})"
        enc_net.eval()
        dec_net.eval()
        with torch.no_grad():
            marked_eval = enc_net({"image": cover, "message": bits}).clamp(0, 1)
            images = marked_eval.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
            extracted = []
            for i, image in enumerate(images):
                attacked, _ = run_layer(attack_layer, image.copy(),
                                        np.random.default_rng(seed + i))
                arr = np.ascontiguousarray(np.clip(attacked, 0, 1).astype(np.float32))
                x = torch.from_numpy(arr.transpose(2, 0, 1))[None]
                pred = dec_net({"image": x})
                if tuple(pred.shape) != (1, msg_len):
                    raise ValueError(f"攻击后 decoder 输出形状错误: {tuple(pred.shape)}，期望 (1,{msg_len})")
                if not torch.isfinite(pred).all():
                    raise ValueError(f"攻击后 decoder 输出出现 NaN/Inf，攻击层={attack_layer}")
                extracted.append((pred > 0).float())
            pred_bits = torch.cat(extracted, dim=0)
            ber = float((pred_bits != bits).float().mean().item())

        return {"ok": True, "stage": "完成", "error": "",
                "encoder_output": list(eb.out_shape), "decoder_output": list(db.out_shape),
                "message_length": msg_len, "attack_layer": attack_layer,
                "auto_adapters": {"encoder": eb.auto_adapters, "decoder": db.auto_adapters},
                "gradient": grad_report, "loss": round(float(loss.detach().item()), 6),
                "ber": round(ber, 6)}
    except Exception as exc:
        return {"ok": False, "stage": stage, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if torch_rng_state is not None:
            torch.random.set_rng_state(torch_rng_state)


def _repair_prompt(encoder: NetSpec, decoder: NetSpec, diagnostic: str,
                   validation: Dict[str, Any], prior: str = "") -> str:
    return "\n".join([
        "# wmflow 整条水印链路修复 Agent",
        "目标链路是 encoder(image,message) -> marked image -> attack -> decoder(image) -> msg_len logits，并须支持训练反向传播。",
        "请只修改导致已报告验证失败的最少积木；不要重写无关结构，不要杜撰积木类型。通道可由 NetSpec 自动插 adapter；空间尺寸/残差接线需显式自洽。",
        "只输出 JSON 对象：{\"summary\":\"...\",\"encoder_patch\":[...],\"decoder_patch\":[...]}。patch 使用 NetSpec.apply_patch 格式。不要输出代码、shell 命令或 module_add。",
        "每个 patch 都会先 build，再实际跑前向、梯度和攻击验收；不通过的方案不会被载入。",
        "",
        "## 用户补充诊断",
        diagnostic.strip() or "未提供补充；按自动诊断修复。",
        "",
        "## 最近一次链路验证失败",
        json.dumps(validation, ensure_ascii=False, indent=2),
        prior,
        "",
        "## Encoder NetSpec",
        encoder.render_prompt(),
        "",
        "## Decoder NetSpec",
        decoder.render_prompt(),
    ])


def _parse_repair(text: str) -> Dict[str, Any]:
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    blob = match.group(1).strip() if match else text
    decoder = json.JSONDecoder()
    start = blob.find("{")
    if start < 0:
        raise ValueError("Agent 回复中找不到 JSON")
    data, _end = decoder.raw_decode(blob[start:])
    if not isinstance(data, dict):
        raise ValueError("Agent 回复必须是 JSON 对象")
    for key in ("encoder_patch", "decoder_patch"):
        value = data.get(key, [])
        if not isinstance(value, list) or any(not isinstance(p, dict) for p in value):
            raise ValueError(f"{key} 必须是 patch 对象列表")
    return data


def repair_chain(encoder_spec: Dict[str, Any], decoder_spec: Dict[str, Any],
                 diagnostic: str = "", attack_layer: str = "none",
                 max_rounds: int = MAX_REPAIR_ROUNDS) -> Dict[str, Any]:
    """验证用户网络；失败时迭代 LLM patch，只有全链路验证通过才返回候选。"""
    enc, dec = NetSpec(encoder_spec), NetSpec(decoder_spec)
    max_rounds = max(1, min(int(max_rounds), MAX_REPAIR_ROUNDS))
    validation = validate_chain(enc.spec, dec.spec, attack_layer)
    if validation["ok"]:
        return {"ok": True, "repaired": False, "summary": "整条链路已通过验证，无需修改。",
                "encoder_spec": enc.spec, "decoder_spec": dec.spec,
                "validation": validation, "attempts": []}
    if validation.get("stage", "").startswith("攻击测试") and any(
            token in validation.get("error", "").lower()
            for token in ("cv2", "opencv", "numpy", "abi", "dll load")):
        return {"ok": False, "error": "攻击测试依赖的图像运行环境不可用；这是环境问题，未调用模型修改网络。",
                "stage": validation.get("stage"), "validation": validation, "attempts": []}

    attempts = []
    for round_no in range(1, max_rounds + 1):
        prompt = _repair_prompt(enc, dec, diagnostic, validation,
                                "\n## 之前的尝试\n" + json.dumps(attempts, ensure_ascii=False)
                                if attempts else "")
        try:
            from .llm import call_llm
            raw = call_llm(prompt, system="你是 wmflow 整条网络链路的修复 Agent。只给最小 NetSpec patch JSON。")
        except Exception as exc:
            return {"ok": False, "error": f"修复 Agent 调用失败: {exc}",
                    "stage": validation.get("stage"), "validation": validation,
                    "attempts": attempts, "prompt": prompt}
        try:
            parsed = _parse_repair(raw)
            enc_patch = parsed["encoder_patch"]
            dec_patch = parsed["decoder_patch"]
            if not enc_patch and not dec_patch:
                raise ValueError("回复没有提供 encoder_patch 或 decoder_patch")
            candidate_enc = enc.apply_patch(enc_patch) if enc_patch else enc
            candidate_dec = dec.apply_patch(dec_patch) if dec_patch else dec
            next_validation = validate_chain(candidate_enc.spec, candidate_dec.spec, attack_layer)
            attempts.append({"round": round_no, "summary": str(parsed.get("summary") or ""),
                             "validation": next_validation})
            if next_validation["ok"]:
                return {"ok": True, "repaired": True,
                        "summary": str(parsed.get("summary") or "链路修复并通过验证"),
                        "encoder_spec": candidate_enc.spec, "decoder_spec": candidate_dec.spec,
                        "validation": next_validation, "attempts": attempts}
            enc, dec, validation = candidate_enc, candidate_dec, next_validation
        except Exception as exc:
            attempts.append({"round": round_no, "error": f"{type(exc).__name__}: {exc}", "raw": raw[:4000]})
    return {"ok": False, "error": "达到修复轮数上限，候选结构仍未通过整链路验证；原网络未改动。",
            "stage": validation.get("stage"), "validation": validation,
            "attempts": attempts}
