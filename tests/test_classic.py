"""传统 (非学习) 算法测试: 往返正确性 / 抗 JPEG / 通道顺序 / 评测接入。

python tests/test_classic.py 即可跑 (只需 numpy + opencv)。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wmflow import classic
from wmflow.nodes_core import BUILTIN_LAYERS, LAYER_DOC, all_layer_names


def _cover(size=128, seed=0):
    """合成"类自然"载体: 低频渐变 + 几何块 + 少量噪声。"""
    import cv2
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = np.stack([
        0.5 + 0.30 * np.sin(3 * xx + 2 * yy),
        0.5 + 0.30 * np.sin(2 * yy + 0.5),
        0.5 + 0.30 * np.cos(3 * (xx + yy)),
    ], axis=-1)
    img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1).astype(np.float32)
    img = np.ascontiguousarray(img)
    cv2.circle(img, (size // 3, size // 2), size // 5, (0.8, 0.25, 0.2), -1)
    cv2.rectangle(img, (size // 2, size // 5), (size * 5 // 6, size * 4 // 5),
                  (0.2, 0.35, 0.8), -1)
    return np.clip(img, 0, 1).astype(np.float32)


def _jpeg(img, q):
    import cv2
    ok, buf = cv2.imencode(".jpg", (np.clip(img, 0, 1) * 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, q])
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)
                                .astype(np.float32) / 255.0)


def test_roundtrip_all():
    """所有传统算法: 干净往返 BER = 0, 且 PSNR 在合理区间。"""
    c = _cover()
    bits = np.random.default_rng(7).integers(0, 2, 64).astype(np.uint8)
    for name in classic.ALGOS:
        m = classic.make(name, msg_len=64, size=128)
        stego = m.encode(c, bits, 1.0)
        assert stego.shape == c.shape, name
        assert stego.dtype == np.float32, name
        ber = float(np.mean(m.decode(stego) != bits))
        psnr = float(10 * np.log10(1.0 / np.mean((stego - c) ** 2)))
        assert ber == 0.0, f"{name} 干净往返 BER={ber}"
        assert 25.0 < psnr < 65.0, f"{name} PSNR 异常: {psnr:.1f}"
        print(f"[ok] {name:13s} BER=0 PSNR={psnr:.1f}dB")


def test_jpeg_robustness_profile():
    """鲁棒性档位符合各自定位: QIM/SVD/SS 抗 JPEG75, LSB 不抗; DFT 居中。"""
    c = _cover()
    bits = np.random.default_rng(11).integers(0, 2, 64).astype(np.uint8)
    ber = {}
    for name in ("lsb", "dct_qim", "dct_ss", "dwt_dct_svd", "dft_template"):
        m = classic.make(name, msg_len=64)
        stego = m.encode(c, bits, 1.0)
        ber[name] = float(np.mean(m.decode(_jpeg(stego, 75)) != bits))
    assert ber["lsb"] > 0.3, f"LSB 本应不抗 JPEG75, 实得 {ber['lsb']:.2f}"
    assert ber["dct_qim"] <= 0.02, f"QIM 抗 JPEG75 失效: {ber['dct_qim']:.2f}"
    assert ber["dct_ss"] <= 0.05, f"DCT-SS 抗 JPEG75 失效: {ber['dct_ss']:.2f}"
    assert ber["dwt_dct_svd"] <= 0.05, f"DWT-SVD 抗 JPEG75 失效: {ber['dwt_dct_svd']:.2f}"
    assert ber["dft_template"] <= 0.10, f"DFT 抗 JPEG75 退化: {ber['dft_template']:.2f}"
    print("[ok] JPEG75 BER: " + ", ".join(f"{k}={v:.2f}" for k, v in ber.items()))


def test_strength_scales_distortion():
    """strength 越小失真越小 (残差混合口径), BER 允许变差但不得崩成随机以上。"""
    c = _cover()
    bits = np.random.default_rng(3).integers(0, 2, 64).astype(np.uint8)
    m = classic.make("dct_qim", msg_len=64)
    lo = m.encode(c, bits, 0.25)
    hi = m.encode(c, bits, 1.0)
    d_lo = float(np.mean((lo - c) ** 2))
    d_hi = float(np.mean((hi - c) ** 2))
    assert d_lo < d_hi, f"strength 未减小失真: {d_lo:.2e} vs {d_hi:.2e}"
    print(f"[ok] strength 0.25 失真 {d_lo:.2e} < 1.0 失真 {d_hi:.2e}")


def test_jpeg_layer_keeps_channels():
    """回归: JPEG 攻击层曾把 R/B 写反 (负 stride 视图顺手翻了通道)。

    判据用**通道均值**: 翻转会让 R/B 均值互换, 而 PSNR/BER 类指标完全看不出来。
    """
    c = _cover()
    c[:, :, 0] = np.clip(c[:, :, 0] * 0.55, 0, 1)      # 明确偏红的图
    out, params = BUILTIN_LAYERS["jpeg95"](c, np.random.default_rng(0))
    d = np.abs(out.mean(axis=(0, 1)) - c.mean(axis=(0, 1)))
    assert float(d.max()) < 0.03, f"通道错位: 前后均值差 {d}"
    assert params["jpeg_q"] == 95
    print(f"[ok] JPEG 攻击保持通道顺序 (均值差 {float(d.max()):.4f})")


def test_all_layers_sane():
    """所有攻击层: 形状/连续/dtype 与文档齐全 (新增层别漏 LAYER_DOC)。"""
    c = _cover(96)
    names = all_layer_names()
    for n in names:
        out, p = BUILTIN_LAYERS[n](c, np.random.default_rng(1))
        assert out.shape == c.shape, f"{n} 形状变了: {out.shape}"
        assert out.dtype == np.float32, f"{n} dtype={out.dtype}"
        assert out.flags["C_CONTIGUOUS"], f"{n} 非连续"
        assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0, f"{n} 越界"
    missing = [n for n in names if n not in LAYER_DOC]
    assert not missing, f"缺说明: {missing}"
    print(f"[ok] {len(names)} 个攻击层形状/范围/说明齐全")


def test_meta_and_errors():
    meta = classic.meta_list()
    assert len(meta) == len(classic.ALGOS)
    for m in meta:
        assert m["paper"] and m["fidelity"], m["name"]
        assert m["framework"] == f"algo:{m['name']}"
    try:
        classic.make("nope")
    except ValueError as e:
        assert "未知传统算法" in str(e)
    else:
        raise AssertionError("未知算法应报错")
    try:
        classic.make("dft_template", size=64)
    except ValueError as e:
        assert "size>=96" in str(e)
    else:
        raise AssertionError("dft_template 小尺寸应报错")
    print(f"[ok] 算法清单 {len(meta)} 条, 出处/保真说明齐全, 非法输入报错")


if __name__ == "__main__":
    test_roundtrip_all()
    test_jpeg_robustness_profile()
    test_strength_scales_distortion()
    test_jpeg_layer_keeps_channels()
    test_all_layers_sane()
    test_meta_and_errors()
    print("\nALL CLASSIC TESTS PASSED")
