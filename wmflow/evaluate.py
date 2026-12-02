"""批量评测: 模型 × 数据集 × 攻击套件 → BER / PSNR / SSIM。

与训练同构的"评测环", 但走的是推理 (no_grad) 且**固定消息 + 固定攻击随机流**,
所以同一配置重复跑结果一致, 不同模型之间也严格可比。

用法 (WebUI 背后调用):
    start_eval({"framework": "hidden", "ckpt_path": "...", "dataset_path": "...",
                "n_images": 32, "layers": ["none", "jpeg75", "screen_shoot"]})
    snapshot() → {"running":.., "progress":.., "result":..}

结果结构:
    {"ok": True, "model": {...}, "rows": [
        {"layer","doc","ber_mean","ber_std","psnr_embed","psnr_attacked",
         "ssim","ms_per_image","n"}...],
     "samples": {layer: {"cover","embedded","attacked"}},   # 首图缩略图 (base64)
     "per_image": [{layer, file, ber}...]}

注意: 载体图按模型尺寸缩放 (resize), 不改模型结构; BER 按短边比较 (跨框架
混搭时头长可能不齐)。
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List

import numpy as np

from .imgutil import png_b64, synthetic_covers
from .model_zoo import resolve
from .nodes_core import LAYER_DOC, all_layer_names, run_layer

DEFAULT_LAYERS = ["none", "jpeg95", "jpeg75", "jpeg50", "blur", "noise"]
MAX_IMAGES = 256


# ------------------------------------------------------------------ 指标
def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    """灰度 SSIM (11×11 高斯窗, 标准常数), 不依赖 skimage。"""
    import cv2
    ga = np.asarray(a, np.float32).mean(axis=2) if a.ndim == 3 else np.asarray(a, np.float32)
    gb = np.asarray(b, np.float32).mean(axis=2) if b.ndim == 3 else np.asarray(b, np.float32)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    k = (11, 11)
    mu_a = cv2.GaussianBlur(ga, k, 1.5)
    mu_b = cv2.GaussianBlur(gb, k, 1.5)
    va = cv2.GaussianBlur(ga * ga, k, 1.5) - mu_a ** 2
    vb = cv2.GaussianBlur(gb * gb, k, 1.5) - mu_b ** 2
    cab = cv2.GaussianBlur(ga * gb, k, 1.5) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / \
        ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


# ------------------------------------------------------------------ 状态
class EvalState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stop_flag = False
        self.cfg: Dict[str, Any] = {}
        self.progress = {"done": 0, "total": 0, "stage": ""}
        self.result: Dict[str, Any] = {}
        self.error = None
        self.log: List[str] = []
        self.started_at = None

    def say(self, msg: str):
        with self.lock:
            self.log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            self.log = self.log[-80:]

    def snapshot(self):
        with self.lock:
            return {"running": self.running, "error": self.error,
                    "config": dict(self.cfg), "progress": dict(self.progress),
                    "result": self.result, "log": list(self.log[-40:]),
                    "elapsed": (time.time() - self.started_at) if self.started_at else 0}


STATE = EvalState()


def stop_eval() -> str:
    STATE.stop_flag = True
    return "stop requested"


# ------------------------------------------------------------------ 评测
def _load_covers(cfg) -> (np.ndarray, List[str]):
    size = int(cfg["size"])
    n = int(cfg.get("n_images") or 16)
    seed = int(cfg.get("seed", 0))
    dp = (cfg.get("dataset_path") or "").strip()
    if dp:
        import cv2
        from .train import load_dataset
        data, files = load_dataset(dp, n, size, seed,
                                   selection=cfg.get("dataset_selection", "random"))
        return data.astype(np.float32), files
    return synthetic_covers(min(n, MAX_IMAGES), size, seed), \
        [f"synthetic_{i:03d}" for i in range(min(n, MAX_IMAGES))]


def _run(cfg: Dict[str, Any]):
    st = STATE
    try:
        model = resolve(cfg)
        size = int(model["size"])
        msg_len = int(model["msg_len"])
        cfg = dict(cfg, size=size, msg_len=msg_len)
        st.cfg = cfg
        st.say(f"模型: {cfg.get('framework')} · {size}²/{msg_len}bit · "
               f"状态={model['status']}" + (f" · {model['note']}" if model.get("note") else ""))

        covers, files = _load_covers(cfg)
        n = covers.shape[0]
        st.progress = {"done": 0, "total": n * (1 + len(cfg["layers"])), "stage": "嵌入"}
        st.say(f"数据集: {n} 张 " + (str(cfg.get("dataset_path")) if cfg.get("dataset_path")
                                     else "(合成载体)"))

        strength = float(cfg.get("strength", 1.0))
        seed = int(cfg.get("seed", 0))
        # 消息按图固定 (seed+i), 所有攻击层用同一组比特 → 层间可比
        bits_list = [np.random.default_rng(seed + i).integers(0, 2, msg_len).astype(np.uint8)
                     for i in range(n)]

        embedded, psnr_e = [], []
        t0 = time.time()
        for i in range(n):
            if st.stop_flag:
                st.say("收到停止信号, 中断")
                return
            c = covers[i]
            e = model["encode"](c, bits_list[i], strength)
            embedded.append(np.asarray(e, np.float32))
            psnr_e.append(_psnr(e, c))
            st.progress.update(done=i + 1, stage=f"嵌入 {i+1}/{n}")
        st.say(f"嵌入完成: PSNR {np.mean(psnr_e):.2f} dB, {time.time()-t0:.1f}s")

        rows, per_image, samples = [], [], {}
        layers = [l for l in cfg["layers"] if l in all_layer_names()]
        base = st.progress["done"]
        for li, layer in enumerate(layers):
            bers, psnr_a, ssim_a = [], [], []
            t1 = time.time()
            for i in range(n):
                if st.stop_flag:
                    st.say("收到停止信号, 中断")
                    return
                rng = np.random.default_rng(seed + 1000 + i)   # 每图固定随机流
                att, _p = run_layer(layer, embedded[i].copy(), rng)
                att = np.ascontiguousarray(np.clip(att, 0, 1).astype(np.float32))
                dec = np.asarray(model["decode"](att)).reshape(-1)
                ref = bits_list[i]
                L = min(dec.size, ref.size)                    # 头长不齐按短边比
                ber = float(np.mean(dec[:L] != ref[:L])) if L else 1.0
                bers.append(ber)
                psnr_a.append(_psnr(att, covers[i]))
                ssim_a.append(_ssim(att, covers[i]))
                per_image.append({"layer": layer, "file": files[i], "ber": round(ber, 5)})
                if i == 0:
                    samples[layer] = {"cover": png_b64(covers[0]),
                                      "embedded": png_b64(embedded[0]),
                                      "attacked": png_b64(att)}
                st.progress.update(done=base + li * n + i + 1,
                                   stage=f"{layer} {i+1}/{n}")
            dt = (time.time() - t1) / max(n, 1) * 1000
            rows.append({"layer": layer, "doc": LAYER_DOC.get(layer, layer),
                         "ber_mean": round(float(np.mean(bers)), 5),
                         "ber_std": round(float(np.std(bers)), 5),
                         "psnr_embed": round(float(np.mean(psnr_e)), 2),
                         "psnr_attacked": round(float(np.mean(psnr_a)), 2),
                         "ssim": round(float(np.mean(ssim_a)), 4),
                         "ms_per_image": round(dt, 1), "n": n})
            st.say(f"{layer:14s} BER={rows[-1]['ber_mean']:.4f} "
                   f"PSNR={rows[-1]['psnr_attacked']:.1f}dB SSIM={rows[-1]['ssim']:.3f}")

        with st.lock:
            st.result = {
                "ok": True, "model": {"framework": cfg.get("framework"),
                                      "status": model["status"],
                                      "note": model.get("note"),
                                      "msg_len": msg_len, "size": size},
                "n_images": n, "layers": layers,
                "dataset": cfg.get("dataset_path") or "(合成载体)",
                "strength": strength, "seed": seed,
                "rows": rows, "samples": samples, "per_image": per_image,
                "input_psnr": round(float(np.mean(psnr_e)), 2),
                "finished": True,
            }
        st.say("评测结束")
    except Exception as e:
        st.error = str(e)
        st.say(f"出错: {e}")
    finally:
        st.running = False
        st.progress["stage"] = "结束"


def start_eval(cfg: Dict[str, Any]) -> str:
    if STATE.running:
        raise RuntimeError("已有评测在跑, 先停止或刷新")
    layers = [l for l in (cfg.get("layers") or DEFAULT_LAYERS) if l in all_layer_names()]
    if not layers:
        raise ValueError(f"没有有效攻击层; 可用: {all_layer_names()}")
    cfg = dict(cfg)
    cfg["layers"] = layers
    cfg["n_images"] = max(1, min(int(cfg.get("n_images") or 16), MAX_IMAGES))
    STATE.__init__()
    STATE.cfg = dict(cfg)
    STATE.running = True
    STATE.started_at = time.time()
    threading.Thread(target=_run, args=(cfg,), daemon=True).start()
    return "started"


def result_csv(res: Dict[str, Any]) -> str:
    """评测结果 → CSV 文本 (前端直接下载)。"""
    rows = res.get("rows") or []
    head = ["layer", "doc", "ber_mean", "ber_std", "psnr_embed",
            "psnr_attacked", "ssim", "ms_per_image", "n"]
    lines = [",".join(head)]
    for r in rows:
        lines.append(",".join(
            '"' + str(r.get(k, "")).replace('"', "'") + '"' for k in head))
    return "\n".join(lines) + "\n"
