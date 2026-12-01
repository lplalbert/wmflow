"""训练侧可微攻击的回归测试 (需要 torch)。

python tests/test_train_attacks.py

重点守两个曾让"带攻击训练"完全失效的坑:
  1. jpeg_approx 的量纲: 量化表是 0..255 域的, 图像是 0..1 浮点;
  2. jpeg_approx 的梯度: forward 走量化, backward 必须绕过量化。
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wmflow.train import apply_attacks, atk_jpeg_approx  # noqa: E402


def test_jpeg_approx_not_black_and_monotonic():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 64, 64)
    outs = {}
    for q in (95, 75, 50):
        a = atk_jpeg_approx(x, np.random.default_rng(0), quality=q)
        assert a.shape == x.shape, f"q{q}: 形状 {a.shape}"
        assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
        # 曾经因为把 0..255 的量化表直接套在 0..1 浮点上, 输出全是 0
        assert float(a.std()) > 0.05, (
            f"q{q}: JPEG 输出几乎全黑/全白 (std={float(a.std()):.4f}), "
            "检查量化量纲 (是否 *255 /255)")
        outs[q] = float((a - x).abs().mean())
    # 质量越低失真越大
    assert outs[95] < outs[75] < outs[50], (
        f"失真未按质量单调: q95={outs[95]:.4f} q75={outs[75]:.4f} "
        f"q50={outs[50]:.4f}")
    print(f"[ok] JPEG 量纲: q95/q75/q50 失真 "
          f"{outs[95]:.4f}/{outs[75]:.4f}/{outs[50]:.4f}, 非全黑")


def test_jpeg_approx_keeps_decoder_gradient():
    torch.manual_seed(0)
    from wmflow.recipes import hidden

    enc_s, dec_s, _ = hidden(size=64)
    enc = enc_s.build().as_module()
    dec = dec_s.build().as_module()
    ml = enc_s.inputs["message"][0]
    x = torch.rand(2, 3, 64, 64)
    b = (torch.rand(2, ml) > 0.5).float()
    emb = enc({"image": x, "message": b})

    def grad_of_dec(img):
        dec.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            dec({"image": img}), b)
        loss.backward()
        return sum(float(p.grad.abs().mean())
                   for p in dec.parameters() if p.grad is not None)

    g_clean = grad_of_dec(emb.detach())
    g_jpeg = grad_of_dec(atk_jpeg_approx(
        emb.detach(), np.random.default_rng(0), quality=75))
    # 曾经 STE 把量化后的 coef 直接反传, 梯度缩到 1/10 以下,
    # 带 JPEG 训练时解码器学不到东西, BER 永远 0.5
    assert g_jpeg > g_clean * 0.5, (
        f"JPEG 后解码器梯度只剩 {g_jpeg:.3e} (无攻击 {g_clean:.3e}), "
        "STE 没把梯度绕过量化")
    print(f"[ok] JPEG 梯度直通: 无攻击 {g_clean:.3e}, q75 {g_jpeg:.3e}")


def test_combo_keeps_explicit_attacks():
    """显式点名的攻击不能被 combo 的随机采样覆盖 (旧 bug)。"""
    x = torch.rand(1, 3, 64, 64)
    for _ in range(10):
        _, picked = apply_attacks(x, ["jpeg_approx", "combo"],
                                  np.random.default_rng(7))
        assert "jpeg_approx" in picked, f"combo 覆盖了显式攻击: {picked}"
    print("[ok] combo 保留显式点名的 jpeg_approx")


if __name__ == "__main__":
    test_jpeg_approx_not_black_and_monotonic()
    test_jpeg_approx_keeps_decoder_gradient()
    test_combo_keeps_explicit_attacks()
    print("ALL TRAIN-ATTACK TESTS PASSED")
