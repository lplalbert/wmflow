"""图像小工具: PNG base64 / 合成载体集 (流水线与评测共用)。"""
from __future__ import annotations

import base64

import numpy as np


def png_b64(arr) -> str:
    """float [0,1] HWC(1|3 通道) 或灰度 HW → PNG base64 (前端 img src 直接用)。"""
    import cv2
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    u8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", u8)          # 通道顺序对 PNG 无所谓 (自洽即可)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def synthetic_covers(n: int, size: int, seed: int = 0):
    """没有数据集时的合成载体集: 平滑纹理 + 几何块 + 噪声, 便于看差异。"""
    import cv2
    out = []
    for i in range(int(n)):
        rng = np.random.default_rng(seed + i)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        f1, f2, f3 = (rng.uniform(2, 9, 3))
        img = np.stack([
            0.5 + 0.35 * np.sin(f1 * xx + 2 * yy + rng.uniform(0, 3)),
            0.5 + 0.35 * np.sin(f2 * yy + np.cos(2 * xx) + rng.uniform(0, 3)),
            0.5 + 0.35 * np.cos(f3 * (xx + yy) + rng.uniform(0, 3)),
        ], axis=-1)
        img = np.clip(img + rng.normal(0, 0.03, img.shape), 0, 1).astype(np.float32)
        img = np.ascontiguousarray(img)
        # 低频色块 (真实图里常见的平坦区 + 边缘)
        cv2.circle(img, (int(size * rng.uniform(.2, .4)), int(size * rng.uniform(.3, .7))),
                   size // 6, (0.8, 0.25, 0.2), -1)
        cv2.rectangle(img, (int(size * .55), int(size * .2)),
                      (int(size * .9), int(size * .55)), (0.2, 0.35, 0.85), -1)
        out.append(np.clip(img, 0, 1).astype(np.float32))
    return np.stack(out)
