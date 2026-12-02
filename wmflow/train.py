"""wmflow 训练器: 可微攻击 + 服务器数据集 + 训练环 (webui 后台线程调用)。

与推理图同构: encoder/decoder 来自 NetSpec (recipes), 训练环在两者之间插
**可微攻击层** (梯度可回传, 与评测 LAYERS 同名思想):
  none / gaussian_noise / blur / jpeg_approx (DCT+STE) / crop_resize /
  dropout / combo (随机组合)

损失: w_img * MSE(emb, cover) + w_msg * BCE(logits, bits)
emb = (1-strength)*cover + strength*enc(cover, bits)   (与 run_demo 同口径)

数据集: 服务器目录扫图 (jpg/png/bmp/webp), 预载内存, 数量可限。
ckpt 落 runs/ (enc+dec state_dict + spec + config), run_demo 可加载。
"""
from __future__ import annotations

import glob
import os
import threading
import time
from typing import Any, Dict, List

import numpy as np

RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "runs")

ATTACKS = ["none", "gaussian_noise", "blur", "jpeg_approx",
           "crop_resize", "dropout", "resize", "brightness",
           "moire", "screen_shoot", "combo"]


# ---------------------------------------------------------------- 可微攻击
def _ste_round(x):
    import torch

    class _F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            return t.round()

        @staticmethod
        def backward(ctx, g):
            return g

    return _F.apply(x)


_DCT_CACHE: Dict[int, Any] = {}


def _dct_mat(n=8, device="cpu"):
    import torch
    key = n
    if key not in _DCT_CACHE:
        k = torch.arange(n, dtype=torch.float32)
        m = torch.cos((2 * k[None] + 1) * k[:, None] * np.pi / (2 * n))
        m[0] *= 1 / np.sqrt(2)
        _DCT_CACHE[key] = m * np.sqrt(2 / n)
    return _DCT_CACHE[key].to(device)


def atk_jpeg_approx(x, rng, quality=None):
    """8x8 DCT + STE 量化近似 JPEG (可微)。"""
    import torch
    q = quality or int(rng.integers(45, 90))
    B, C, H, W = x.shape
    D = _dct_mat(8, x.device)
    # 标准 JPEG 亮度量化表 (缩放到 q)
    base = torch.tensor([
        [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99],
    ], dtype=torch.float32, device=x.device)
    scale = (100 - q) / 50.0 + 0.5
    qtab = (base * scale).clamp(min=1)

    def blocks(t):
        return (t.reshape(B * C, H // 8, 8, W // 8, 8)
                .permute(0, 1, 3, 2, 4).reshape(-1, 8, 8))

    def unblocks(t):
        return (t.reshape(B * C, H // 8, W // 8, 8, 8)
                .permute(0, 1, 3, 2, 4).reshape(B, C, H, W))

    # 标准 JPEG 量化表的量纲是 0..255 像素域的 DCT 系数。本框架图像是 0..1
    # 浮点, 必须先 *255 再 DCT/量化, 最后 /255 回来。否则 DC 系数只有 ~4,
    # 除以 qtab[0,0]=16 后 round 成 0 → 整幅图被量化成全黑 (实测全 0),
    # 带 JPEG 训练时解码器收到的全是黑图, 梯度≈0, BER 永远 0.5 (踩过)。
    xb = blocks(x) * 255.0
    coef = D @ xb @ D.T
    coef = _ste_round(coef / qtab) * qtab
    out_q = (D.T @ coef @ D) / 255.0            # forward 要的: 真量化后的图
    # 关键: STE 只让 forward 走量化值, backward 必须"绕过"量化本身。
    # out_q + (out_f - out_f.detach()): forward = out_q ✓,
    #   backward = d(out_q)≈0 + d(out_f) = 完整可微梯度 ✓
    out_f = (D.T @ (D @ xb @ D.T) @ D) / 255.0  # 未量化, 可微
    out = out_q + (out_f - out_f.detach())
    return unblocks(out).clamp(0, 1)


def atk_gaussian_noise(x, rng):
    import torch
    sigma = float(rng.uniform(0.01, 0.05))
    return (x + torch.randn_like(x) * sigma).clamp(0, 1)


def atk_blur(x, rng):
    import torch
    import torch.nn.functional as F
    k = int(rng.choice([3, 5]))
    sig = float(rng.uniform(0.6, 1.6))
    g = torch.arange(k, dtype=torch.float32, device=x.device) - k // 2
    ker = torch.exp(-(g ** 2) / (2 * sig ** 2))
    ker = (ker / ker.sum())
    k2 = ker[None, :] * ker[:, None]
    k2 = k2.expand(x.shape[1], 1, k, k)
    return F.conv2d(x, k2, padding=k // 2, groups=x.shape[1]).clamp(0, 1)


def atk_crop_resize(x, rng):
    import torch.nn.functional as F
    _, _, H, W = x.shape
    frac = float(rng.uniform(0.85, 0.99))
    h, w = int(H * frac), int(W * frac)
    top = int(rng.integers(0, H - h + 1))
    left = int(rng.integers(0, W - w + 1))
    crop = x[:, :, top:top + h, left:left + w]
    return F.interpolate(crop, size=(H, W), mode="bilinear",
                         align_corners=False)


def atk_dropout(x, rng):
    import torch
    out = x.clone()
    _, _, H, W = x.shape
    for _ in range(int(rng.integers(1, 4))):
        h = int(rng.integers(H // 16, max(H // 4, H // 16 + 1)))
        w = int(rng.integers(W // 16, max(W // 4, W // 16 + 1)))
        t = int(rng.integers(0, H - h + 1))
        l = int(rng.integers(0, W - w + 1))
        out[:, :, t:t + h, l:l + w] = 0
    return out


def atk_resize(x, rng):
    """缩小再放大 (重采样损耗, 对应"网络传输缩放")。"""
    import torch.nn.functional as F
    _, _, H, W = x.shape
    s = float(rng.uniform(0.5, 0.85))
    small = F.interpolate(x, size=(max(8, int(H * s)), max(8, int(W * s))),
                          mode="bilinear", align_corners=False)
    return F.interpolate(small, size=(H, W), mode="bilinear",
                         align_corners=False).clamp(0, 1)


def atk_brightness(x, rng):
    """亮度/对比度扰动 (可微)。"""
    g = float(rng.uniform(0.85, 1.15))
    b = float(rng.uniform(-0.08, 0.08))
    return (x * g + b).clamp(0, 1)


def atk_moire(x, rng):
    """摩尔纹 (可微): 叠加斜向正弦栅格, 模拟屏摄/拍摄的干涉条纹。"""
    import torch
    _, _, H, W = x.shape
    amp = float(rng.uniform(0.008, 0.03))
    freq = float(rng.uniform(0.25, 0.9))
    th = float(rng.uniform(0, 3.1416))
    yy = torch.arange(H, dtype=torch.float32, device=x.device)[:, None]
    xx = torch.arange(W, dtype=torch.float32, device=x.device)[None, :]
    pat = torch.sin(2 * 3.1415926 * freq *
                    (np.cos(th) * xx + np.sin(th) * yy))
    return (x + amp * pat[None, None]).clamp(0, 1)


def atk_screen_shoot(x, rng):
    """屏摄近似 (可微): 摩尔纹 → 模糊 → 伽马 → 噪声 (透视属不可微采样, 训练侧略去)。"""
    import torch
    x = atk_moire(x, rng)
    x = atk_blur(x, rng)
    g = float(rng.uniform(0.9, 1.15))
    x = x.clamp(0, 1) ** g
    return atk_gaussian_noise(x, rng)


_ATOMIC = {"none": lambda x, r: x, "gaussian_noise": atk_gaussian_noise,
           "blur": atk_blur, "jpeg_approx": atk_jpeg_approx,
           "crop_resize": atk_crop_resize, "dropout": atk_dropout,
           "resize": atk_resize, "brightness": atk_brightness,
           "moire": atk_moire, "screen_shoot": atk_screen_shoot}


def apply_attacks(x, attacks: List[str], rng: np.random.Generator):
    import random as _r
    # 显式点名的攻击 (none 只是占位, 不进列表)
    fixed = [a for a in attacks if a in _ATOMIC and a != "none"]
    picked = list(fixed)
    if "combo" in attacks:
        # combo = 在"温和"攻击里再随机挑 1~2 种。
        # 不要把 dropout / crop_resize 这种重扰动塞进 combo: 它们的 STE 梯度
        # 会把编码器推向"放大残差"的方向, 实测 lr=2e-3 时 loss_img 冲到 0.27
        # (PSNR 5.7dB) 而 BER 仍 0.5, 训崩。想用这两种就显式点名。
        pool = ["gaussian_noise", "blur", "resize", "brightness",
                "moire", "jpeg_approx"]
        n_pick = min(int(rng.integers(1, 3)), len(pool))
        picked += _r.sample(pool, k=n_pick)
    if not picked:
        picked = ["none"]
    for name in picked:
        x = _ATOMIC[name](x, rng)
    return x, picked


# ---------------------------------------------------------------- 数据集
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _count_images(path: str, cap: int = 20000) -> int:
    """递归图片数，到 cap 就提前停（只用于展示量级，不需精确）。"""
    n = 0
    for _root, _dirs, files in os.walk(path):
        n += sum(1 for f in files
                 if os.path.splitext(f)[1].lower() in IMG_EXTS)
        if n >= cap:
            break
    return n


def _quick_count(path: str, cap: int = 2000) -> int:
    """目录浏览用的快速图片数：只扫顶层 + 一层子目录，最多看 cap 个文件。
    完整 os.walk 在大目录（几十万文件/网络盘）上要十几秒，用户会以为「扫描点不动」。
    训练真正读取走 load_dataset，那里才做完整递归；这里只给量级提示。"""
    n = 0
    try:
        with os.scandir(path) as it:
            entries = list(it)
    except OSError:
        return 0
    for e in entries:
        if n >= cap:
            break
        try:
            if e.is_file() and os.path.splitext(e.name)[1].lower() in IMG_EXTS:
                n += 1
            elif e.is_dir():
                with os.scandir(e.path) as sub:
                    n += sum(1 for f in sub
                             if f.is_file()
                             and os.path.splitext(f.name)[1].lower() in IMG_EXTS)
        except OSError:
            continue
    return min(n, cap)


def scan_dataset(path: str, quick: bool = True):
    """目录里的图片数与子目录（一层）。

    quick=True（目录浏览器默认）：每个子目录只做浅层统计，秒级返回；
    返回 n_images_capped=True 表示数字是量级不是精确值。
    quick=False（训练前校验）：完整递归，精确但有 cap 保护。
    """
    out = {"path": path, "dirs": []}
    try:
        with os.scandir(path) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError as e:
        return {"error": str(e)}
    counter = _quick_count if quick else _count_images
    n_here = 0
    for e in entries:
        try:
            if e.is_dir():
                out["dirs"].append({"name": e.name, "path": e.path,
                                    "n_images": counter(e.path)})
            elif os.path.splitext(e.name)[1].lower() in IMG_EXTS:
                n_here += 1
        except OSError:
            continue
    out["n_images"] = n_here or counter(path)
    if quick:
        out["n_images_capped"] = True
    return out


def load_dataset(path: str, n: int, size: int, seed: int, progress=None,
                 selection: str = "random"):
    import cv2
    say = progress or (lambda _m: None)
    files = sorted(f for f in glob.glob(os.path.join(path, "*"))
                   if os.path.splitext(f)[1].lower() in IMG_EXTS)
    if not files:
        # 递归回退 (如 DIV2K/DIV2K_train/*.png 两级结构)
        for _root, _dirs, fs in os.walk(path):
            files.extend(os.path.join(_root, f) for f in fs
                         if os.path.splitext(f)[1].lower() in IMG_EXTS)
        files = sorted(files)
    if not files:
        raise ValueError(f"目录无图片 (含子目录): {path}")
    rng = np.random.default_rng(seed)
    if n and n < len(files):
        if str(selection).lower() in ("first", "head", "顺序"):
            files = files[:n]                 # 按文件名排序取前 n 张, 可复现且便于对比
        else:
            idx = rng.choice(len(files), n, replace=False)
            files = sorted(files[i] for i in idx)
    # 大图/慢盘上这一步可能要几分钟 (DIV2K 单张 ~5MB), 不报进度会像卡死
    say(f"读取数据集: {len(files)} 张 ({selection}) → {size}² (目录 {path})")
    imgs = []
    kept = []
    step = max(1, len(files) // 10)
    for i, f in enumerate(files):
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.resize(img, (size, size))
        imgs.append(img[:, :, ::-1].astype(np.float32) / 255.0)
        kept.append(f)
        if (i + 1) % step == 0:
            say(f"  已读取 {i + 1}/{len(files)}")
    if not imgs:
        raise ValueError("没有可解码的图片")
    return np.stack(imgs), kept


# ---------------------------------------------------------------- 训练状态
class TrainState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stop_flag = False
        self.config: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []
        self.log: List[str] = []
        self.progress = {"epoch": 0, "step": 0, "total_steps": 0}
        self.previews: Dict[str, str] = {}
        self.ckpts: List[str] = []
        self.error = None
        self.started_at = None

    def say(self, msg):
        with self.lock:
            self.log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            self.log = self.log[-200:]

    def snapshot(self):
        with self.lock:
            return {
                "running": self.running,
                "error": self.error,
                "config": self.config,
                "history": list(self.history),
                "log": list(self.log[-60:]),
                "progress": dict(self.progress),
                "previews": dict(self.previews),
                "ckpts": list(self.ckpts[-5:]),
                "elapsed": (time.time() - self.started_at) if self.started_at else 0,
            }


STATE = TrainState()


def save_run_history(run_dir: str, meta: Dict[str, Any]):
    """训练元信息 + 逐 epoch 指标原子写入 run_dir/history.json (跨 run 对比用)。"""
    import json
    tmp = os.path.join(run_dir, "history.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(run_dir, "history.json"))


# ---------------------------------------------------------------- 训练环
def train(config: Dict[str, Any]):
    import cv2
    import torch
    import torch.nn.functional as F
    from .netspec import NetSpec
    from .recipes import RECIPES

    st = STATE
    fw = str(config["framework"])
    if fw.startswith("custom:"):
        from . import custom_recipes as crec
        name = fw.split(":", 1)[1]
        st.say(f"构建模型: 自定义配方 {name}")
        enc_spec, dec_spec, meta = crec.pair(name)
        size_eff = int(enc_spec.inputs["image"][1])
        if int(config.get("size") or size_eff) != size_eff:
            st.say(f"注意: 配方固定 {size_eff}², 已忽略表单尺寸 {config.get('size')}")
        config = dict(config)
        config["size"] = size_eff          # 配方尺寸优先, 下游一律用 config["size"]
        st.say(f"配方结构: {size_eff}² · {enc_spec.inputs['message'][0]}bit · "
               f"{meta.get('title', name)}")
    elif config.get("enc_spec") and config.get("dec_spec"):
        # 组装台当前结构直接开训: 不落盘配方也能训, 尺寸/消息长由结构决定
        from .custom_recipes import align_decoder
        enc_spec = NetSpec(config["enc_spec"])
        dec_dict, _aligned = align_decoder(config["enc_spec"], config["dec_spec"])
        dec_spec = NetSpec(dec_dict)
        size_eff = int(enc_spec.inputs["image"][1])
        config = dict(config)
        config["size"] = size_eff
        meta = {"title": "组装台当前结构"}
        st.say(f"构建模型: 组装台结构 {size_eff}² · "
               f"{enc_spec.inputs['message'][0]}bit")
    else:
        st.say(f"构建模型: {fw}")
        if config.get("msg_len"):
            enc_spec, dec_spec, meta = RECIPES[fw](
                msg_len=int(config["msg_len"]), size=config["size"])
        else:
            enc_spec, dec_spec, meta = RECIPES[fw](size=config["size"])
    enc_b, dec_b = enc_spec.build(), dec_spec.build()
    enc, dec = enc_b.as_module(), dec_b.as_module()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc.to(device).train()
    dec.to(device).train()
    st.say(f"设备: {device}" + (f" ({torch.cuda.get_device_name(0)})"
                               if device == "cuda" else ""))

    # 训练前梯度自检 (Codex 计划要求): 一次前向+反向, 确认两侧参数都参与优化且梯度有限。
    # 跨框架混搭/自定义配方最怕某侧参数没接上, 训练白跑几十轮才发现。
    msg_len_chk = int(enc_spec.inputs["message"][0])
    sz_chk = int(config["size"])
    x = torch.rand(2, 3, sz_chk, sz_chk, device=device)
    b = (torch.rand(2, msg_len_chk, device=device) > 0.5).float()
    emb = (1 - float(config.get("strength", 1.0))) * x + \
          float(config.get("strength", 1.0)) * enc({"image": x, "message": b})
    chk = F.mse_loss(emb, x) + F.binary_cross_entropy_with_logits(
        dec({"image": emb}), b)
    chk.backward()
    bad = []
    for nm, mod in (("encoder", enc), ("decoder", dec)):
        gs = [p.grad for p in mod.parameters() if p.requires_grad]
        if not gs or all(g is None for g in gs):
            bad.append(f"{nm} 全部参数没有梯度")
        elif any(g is not None and not torch.isfinite(g).all() for g in gs):
            bad.append(f"{nm} 梯度含 inf/nan")
        elif all(g is not None and float(g.abs().sum()) == 0.0 for g in gs
                 if g is not None):
            # 全零梯度 = 该侧不进优化 (典型: strength=0 时 encoder 输出被完全丢弃)
            bad.append(f"{nm} 梯度全为 0 (该侧不会更新: 检查 strength 与连接)")
    enc.zero_grad(set_to_none=True)
    dec.zero_grad(set_to_none=True)
    if bad:
        raise ValueError("训练前梯度自检失败: " + "; ".join(bad) +
                         " (该结构这一侧可能是死分支, 训不动)")
    st.say("梯度自检通过: encoder/decoder 两侧均有有限梯度")

    data, files = load_dataset(config["dataset_path"], int(config.get("n_images", 200)),
                               int(config["size"]), int(config.get("seed", 0)),
                               selection=config.get("dataset_selection", "random"),
                               progress=st.say)
    st.say(f"数据集: {len(files)} 张 (目录 {config['dataset_path']})")
    n = data.shape[0]
    data_t = torch.from_numpy(data).permute(0, 3, 1, 2).to(device)

    # 验证集划分: 默认 10%, 太小 (n<10) 或 val_ratio=0 时退回「全量(训练集)评估」,
    # 此时指标记 train_ber 而不是 val_ber, 避免把训练集指标误当验证指标来选模。
    val_ratio = float(config.get("val_ratio", 0.1))
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio 须在 [0,1) 区间, 当前 {val_ratio}")
    n_val = max(1, int(n * val_ratio)) if val_ratio > 0 and n >= 10 else 0
    if n_val:
        split_rng = np.random.default_rng(int(config.get("seed", 0)) + 1)
        perm_all = split_rng.permutation(n)
        val_idx = torch.from_numpy(perm_all[:n_val]).to(device)
        train_idx = torch.from_numpy(perm_all[n_val:]).to(device)
        val_t = data_t[val_idx]
        data_t = data_t[train_idx]          # 训练只看训练子集
        n = train_idx.numel()
        st.say(f"验证集: {n_val} 张 ({val_ratio:.0%}), 训练 {n} 张")
    else:
        val_t = data_t
        st.say("验证集: 未划分 (样本过少或 val_ratio=0), epoch 末按训练集全量评估 (记 train_ber)")

    msg_len = enc_spec.inputs["message"][0]
    # 固定验证消息与验证攻击随机流 (每 epoch 相同), 让 val_ber 跨 epoch 可比;
    # 验证前切 eval() 关掉 BatchNorm 训练态, 评完再切回 train()。
    val_seed = int(config.get("seed", 0)) + 999
    _vg = torch.Generator(device=device)
    _vg.manual_seed(val_seed)
    val_bits = (torch.rand(val_t.shape[0], msg_len, device=device,
                           generator=_vg) > 0.5).float()
    opt = torch.optim.Adam(
        list(enc.parameters()) + list(dec.parameters()),
        lr=float(config.get("lr", 1e-3)))
    bs = int(config.get("batch_size", 16))
    epochs = int(config.get("epochs", 5))
    strength = float(config.get("strength", 1.0))
    w_img = float(config.get("w_img", 1.0))
    w_msg = float(config.get("w_msg", 1.0))
    attacks = list(config.get("attacks", ["combo"])) or ["none"]
    steps_per = (n + bs - 1) // bs

    os.makedirs(RUNS_DIR, exist_ok=True)
    run_name = f"{fw.replace(':', '-')}_{time.strftime('%m%d_%H%M%S')}"
    run_dir = os.path.join(RUNS_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    def _write_hist(finished: bool):
        save_run_history(run_dir, {
            "framework": fw, "recipe": fw, "size": int(config["size"]),
            "msg_len": int(msg_len),
            "dataset_path": str(config.get("dataset_path", "")),
            "n_images": int(config.get("n_images", 0)),
            "attacks": attacks, "epochs": epochs,
            "batch_size": bs, "lr": float(config.get("lr", 1e-3)),
            "strength": strength, "w_img": w_img, "w_msg": w_msg,
            "val_ratio": val_ratio, "seed": int(config.get("seed", 0)),
            "started_at": st.started_at or time.time(),
            "updated_at": time.time(), "finished": bool(finished),
            "history": list(st.history),
        })

    rng = np.random.default_rng(int(config.get("seed", 0)))
    st.say(f"开训: {epochs} epoch × {steps_per} step, bs={bs}, "
           f"lr={config.get('lr', 1e-3)}, 攻击={attacks}")

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        ep_loss = ep_img = ep_msg = 0.0
        for si in range(0, n, bs):
            if st.stop_flag:
                st.say("收到停止信号, 中断")
                break
            idx = perm[si:si + bs]
            cover = data_t[idx]
            bits = (torch.rand(cover.shape[0], msg_len, device=device) > 0.5).float()
            emb_raw = enc({"image": cover, "message": bits})
            emb = (1 - strength) * cover + strength * emb_raw
            attacked, picked = apply_attacks(emb, attacks, rng)
            logits = dec({"image": attacked})
            loss_msg = F.binary_cross_entropy_with_logits(logits, bits)
            loss_img = F.mse_loss(emb, cover)
            loss = w_img * loss_img + w_msg * loss_msg
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach())
            ep_img += float(loss_img.detach())
            ep_msg += float(loss_msg.detach())
            st.progress.update({"epoch": ep, "step": si // bs + 1,
                                "total_steps": steps_per})
        if st.stop_flag:
            break
        # epoch 末 BER (攻击后): 切 eval() + 固定验证消息/攻击随机流, 结果跨 epoch 可比。
        enc.eval()
        dec.eval()
        with torch.no_grad():
            n_val_eval = val_t.shape[0]
            # 分块前向: 验证集整批过网络会把显存打爆 (128² 全分辨率注意力 +
            # 60 张一批 = 十几 GB, 踩过); 按训练 batch 大小切, 显存与训练同量级。
            # 攻击随机流按块号派生, 与"整批抽取"一样可复现。
            err_sum = 0.0
            for vi in range(0, n_val_eval, bs):
                vb = val_bits[vi:vi + bs]
                vs = val_t[vi:vi + bs]
                emb_v = (1 - strength) * vs + strength * enc(
                    {"image": vs, "message": vb})
                atk_v, _ = apply_attacks(
                    emb_v, attacks, np.random.default_rng(val_seed + vi))
                logit_v = dec({"image": atk_v})
                # bit_head 出 logits, BCEWithLogits 的判决边界是 0 (不是 0.5)
                err_sum += float(((logit_v > 0).float() != vb).float().sum())
            ber = err_sum / max(n_val_eval * msg_len, 1)
        enc.train()
        dec.train()
        rec = {"epoch": ep, "loss": round(ep_loss / steps_per, 5),
               "loss_img": round(ep_img / steps_per, 5),
               "loss_msg": round(ep_msg / steps_per, 5),
               "ber": round(ber, 4), "val_n": n_val_eval, "train_n": n}
        _bk = "val_ber" if n_val else "train_ber"
        rec[_bk] = round(ber, 4)
        st.history.append(rec)
        st.say(f"epoch {ep}: loss={rec['loss']} img={rec['loss_img']} "
               f"msg={rec['loss_msg']} {_bk}={rec[_bk]}"
               + ("" if n_val else " (训练集)"))
        _write_hist(False)
        # 预览图 (首样本)
        with torch.no_grad():
            one = data_t[:1]
            b1 = (torch.rand(1, msg_len, device=device) > 0.5).float()
            e1 = (1 - strength) * one + strength * enc({"image": one, "message": b1})
            a1, _ = apply_attacks(e1, attacks, rng)

            def png(t):
                u8 = (t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
                      ).astype(np.uint8)
                ok, buf = cv2.imencode(".png", u8[:, :, ::-1])
                import base64
                return base64.b64encode(buf.tobytes()).decode("ascii")

            st.previews = {"cover": png(one), "watermarked": png(e1),
                           "attacked": png(a1)}
        # ckpt
        ckpt = os.path.join(run_dir, f"ckpt_ep{ep}.pt")
        torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(),
                    "framework": fw, "recipe": fw, "msg_len": msg_len,
                    "size": config["size"], "spec_enc": enc_spec.spec,
                    "spec_dec": dec_spec.spec, "epoch": ep,
                    "config": config}, ckpt)
        st.ckpts.append(ckpt)

    _write_hist(True)
    st.say("训练结束" + (", 已提前停止" if st.stop_flag else ""))
    return run_dir


def start_training(config: Dict[str, Any]) -> str:
    if STATE.running:
        raise RuntimeError("已有训练在跑, 先停止")
    for k in ("dataset_path", "framework"):
        if not config.get(k):
            raise ValueError(f"缺参数 {k}")
    if not os.path.isdir(config["dataset_path"]):
        raise ValueError(f"数据集目录不存在: {config['dataset_path']}")
    STATE.__init__()
    STATE.config = dict(config)
    STATE.running = True
    STATE.started_at = time.time()

    def _run():
        try:
            train(config)
        except Exception as e:
            msg = str(e)
            if "out of memory" in msg.lower():
                # OOM 消息本身很长, 补一句能直接照做的建议 (用户通常不知道 bs 才是元凶)
                msg += ("\n建议: 把 batch 调小 (显存 ≈ batch 线性), 或换更大显存的卡; "
                        "全分辨率注意力的配方 (如 rivagan) 尤其吃显存。")
            STATE.error = msg
            STATE.say(f"出错: {msg}")
        finally:
            STATE.running = False

    threading.Thread(target=_run, daemon=True).start()
    return "started"
