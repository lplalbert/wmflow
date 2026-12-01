"""经典 (非学习) 水印算法层 —— 与 NetSpec 可训练配方并列的"算法模型"。

为什么要单独一层:
  HiDDeN / StegaStamp 这一类是"训练出来的结构"; 水印领域还有一大票纯信号处理
  经典算法 (LSB / DCT-QIM / 扩频 / DWT-DCT-SVD / DFT 频域)。它们不能搭积木、也
  不能训练, 但做对照实验时是不可缺的基线 (而且快)。统一成与深度学习配方相同的
  encode/decode 接口后, 流水线 / 批量评测 / 报告都同一口径。

接口:
    algo = make("dct_qim", msg_len=64)
    stego = algo.encode(cover, bits, strength)   # (H,W,3) f32 [0,1] → 同形
    bits2 = algo.decode(stego)                   # (H,W,3) → (msg_len,) uint8

口径:
  - 全部是**盲提取** (decode 不拿原图), 与深度配方同条件比较;
  - strength 统一为残差混合系数: out = (1-s)*cover + s*stego, s=1 为标准强度;
  - 各算法 paper/fidelity 字段写清出处与简化, 不冒充官方复现。
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["ALGOS", "ClassicModel", "make", "meta_list", "is_algo"]

# ---------------------------------------------------------------------------
# 共用工具: 亮度平面 / 8x8 分块 / 正交 DCT-II
# ---------------------------------------------------------------------------
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _y_plane(img: np.ndarray) -> np.ndarray:
    """RGB [0,1] → 亮度平面 [0,255] (在 8bit 尺度上做变换, 数值更稳)。"""
    return (np.asarray(img, dtype=np.float32) @ _LUMA) * 255.0


def _with_y(img: np.ndarray, y_new: np.ndarray) -> np.ndarray:
    """把新的亮度平面写回彩色图: 三通道同时加同一亮度差, 色度基本不变。"""
    d = (np.asarray(y_new, dtype=np.float32) - _y_plane(img)) / 255.0
    return np.clip(np.asarray(img, dtype=np.float32) + d[..., None], 0.0, 1.0)


def _blocks(a: np.ndarray, bs: int = 8) -> np.ndarray:
    h, w = a.shape
    return (a.reshape(h // bs, bs, w // bs, bs)
            .swapaxes(1, 2).reshape(-1, bs, bs))


def _unblocks(b: np.ndarray, h: int, w: int, bs: int = 8) -> np.ndarray:
    n = h // bs
    return b.reshape(n, n, bs, bs).swapaxes(1, 2).reshape(h, w)


_DCT_CACHE: Dict[int, np.ndarray] = {}


def _dct_mat(n: int = 8) -> np.ndarray:
    if n not in _DCT_CACHE:
        k = np.arange(n, dtype=np.float64)
        c = np.cos((2 * k[None, :] + 1) * k[:, None] * np.pi / (2 * n))
        c = c * np.sqrt(2.0 / n)
        c[0, :] = np.sqrt(1.0 / n)
        _DCT_CACHE[n] = c.astype(np.float32)
    return _DCT_CACHE[n]


def _dct2(x: np.ndarray) -> np.ndarray:
    """批量 8x8 正交 DCT-II: (n,8,8) → (n,8,8)。"""
    c = _dct_mat(x.shape[-1])
    return c @ x @ c.T


def _idct2(x: np.ndarray) -> np.ndarray:
    c = _dct_mat(x.shape[-1])
    return c.T @ x @ c


def _repeat_vote(bits: np.ndarray, idx: np.ndarray, msg_len: int,
                 n_slots: int) -> np.ndarray:
    """把 n_slots 个 (位置, 比特) 观测按 idx%msg_len 投票 → (msg_len,)。"""
    votes = np.zeros((msg_len, 2), dtype=np.int32)
    np.add.at(votes, (idx % msg_len, bits.astype(np.int32)), 1)
    return (votes[:, 1] >= votes[:, 0]).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. LSB (基线; van Schyndel et al., ICIP 1994 一类的空间域最低位)
# ---------------------------------------------------------------------------
class LSBAlgo:
    name = "lsb"
    title = "LSB 最低有效位"
    paper = "van Schyndel et al., A digital watermark, ICIP 1994 (空间域 LSB 基线)"
    fidelity = "通道 0 最低位替换 + 整幅重复投票; 无鲁棒性, 只作对照基线"
    trainable = False
    default_msg_len = 64

    def __init__(self, msg_len: int = 64, **_):
        self.msg_len = int(msg_len)

    def encode(self, cover, bits, strength=1.0):
        h, w = cover.shape[:2]
        n = h * w
        b = np.asarray(bits, dtype=np.uint8).reshape(-1)
        plane = np.tile(b, int(np.ceil(n / b.size)))[:n].reshape(h, w)
        ch0 = np.rint(np.asarray(cover, np.float32)[:, :, 0] * 255.0)
        ch0 = (ch0 // 2) * 2 + plane          # 写最低位
        stego = np.array(cover, dtype=np.float32, copy=True)
        stego[:, :, 0] = ch0 / 255.0
        s = float(np.clip(strength, 0.0, 1.0))
        return np.clip((1 - s) * cover + s * stego, 0, 1).astype(np.float32)

    def decode(self, img):
        q = np.rint(np.asarray(img, np.float32)[:, :, 0] * 255.0).astype(np.int64)
        flat = (q & 1).reshape(-1)
        reps = flat.size // self.msg_len
        if reps < 1:
            return np.zeros(self.msg_len, dtype=np.uint8)
        # 编码是按 tile 铺的: 第 j 个像素承载 bit (j % msg_len),
        # 所以按行长 msg_len 重排后沿重复维投票 (别按列切, 会整体错位)
        view = flat[: self.msg_len * reps].reshape(reps, self.msg_len)
        return (view.mean(axis=0) > 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. DCT-QIM 量化索引调制 (Chen & Wornell, 1997/2001)
# ---------------------------------------------------------------------------
_QIM_POS = ((3, 2), (2, 3), (4, 1), (1, 4), (4, 3), (3, 4))


class DCTQIMAlgo:
    name = "dct_qim"
    title = "DCT 分块 QIM"
    paper = ("Chen & Wornell, Quantization Index Modulation, IEEE TIT 2001 "
             "(8×8 DCT 中频系数奇偶量化)")
    fidelity = ("每 8×8 块 6 个中频位置做奇偶量化, 比特整幅重复后多数投票; "
                "步长 20 (8bit 亮度尺度), 对 JPEG 中等质量有鲁棒性")
    trainable = False
    default_msg_len = 64
    delta = 20.0

    def __init__(self, msg_len: int = 64, delta: float = 20.0, **_):
        self.msg_len = int(msg_len)
        self.delta = float(delta)

    def _coef(self, y: np.ndarray):
        return _dct2(_blocks(y))

    def encode(self, cover, bits, strength=1.0):
        y = _y_plane(cover)
        coef = self._coef(y)
        b = np.asarray(bits, dtype=np.uint8).reshape(-1)
        nb = coef.shape[0]
        idx = np.arange(nb)[:, None] * len(_QIM_POS) + np.arange(len(_QIM_POS))[None, :]
        target = b[idx.reshape(-1) % b.size].reshape(nb, len(_QIM_POS))
        for i, (u, v) in enumerate(_QIM_POS):
            c = coef[:, u, v]
            q = np.rint(c / self.delta)
            need = (np.mod(q, 2).astype(np.int64) != target[:, i])
            step = np.where(c - q * self.delta >= 0, 1.0, -1.0)
            q = np.where(need, q + step, q)
            coef[:, u, v] = q * self.delta
        y_new = _unblocks(_idct2(coef), *y.shape)
        stego = _with_y(cover, y_new)
        s = float(np.clip(strength, 0.0, 1.0))
        return np.clip((1 - s) * cover + s * stego, 0, 1).astype(np.float32)

    def decode(self, img):
        y = _y_plane(img)
        coef = self._coef(y)
        nb = coef.shape[0]
        idx = (np.arange(nb)[:, None] * len(_QIM_POS)
               + np.arange(len(_QIM_POS))[None, :]).reshape(-1)
        obs = np.empty((nb, len(_QIM_POS)), dtype=np.uint8)
        for i, (u, v) in enumerate(_QIM_POS):
            q = np.rint(coef[:, u, v] / self.delta).astype(np.int64)
            obs[:, i] = np.mod(q, 2).astype(np.uint8)
        return _repeat_vote(obs.reshape(-1), idx, self.msg_len, idx.size)


# ---------------------------------------------------------------------------
# 3. DCT 差分扩频 (Cox et al. 1997 扩频思想的盲化差分变体)
# ---------------------------------------------------------------------------
class DCTSpreadAlgo:
    name = "dct_ss"
    title = "DCT 差分扩频 (Cox 变体)"
    paper = ("Cox et al., Secure Spread Spectrum Watermarking for Multimedia, "
             "IEEE TIP 1997")
    fidelity = ("经典 Cox 是非盲 (检测需原图) 的加性扩频; 这里改为**盲**差分: "
                "同块内两个中低频系数的差强制符号, 位置由密钥确定, 多块重复投票")
    trainable = False
    default_msg_len = 64
    delta = 18.0
    key = 20261123

    def __init__(self, msg_len: int = 64, delta: float = 18.0, key: int = 20261123,
                 **_):
        self.msg_len = int(msg_len)
        self.delta = float(delta)
        self.key = int(key)
        self._pairs: Dict[Tuple[int, int], np.ndarray] = {}

    def _pair_map(self, h: int, w: int) -> np.ndarray:
        """每块一对频点 (a,b), 由密钥随机选, 全图各块共享同一对。"""
        if (h, w) not in self._pairs:
            rng = np.random.default_rng(self.key)
            cand = [(u, v) for u in range(1, 6) for v in range(1, 6)]
            a, b = rng.choice(len(cand), 2, replace=False)
            self._pairs[(h, w)] = np.array([cand[a], cand[b]], dtype=np.int64)
        return self._pairs[(h, w)]

    def encode(self, cover, bits, strength=1.0):
        y = _y_plane(cover)
        coef = _dct2(_blocks(y))
        nb = coef.shape[0]
        (u1, v1), (u2, v2) = self._pair_map(*y.shape)
        b = np.asarray(bits, dtype=np.uint8).reshape(-1)
        tgt = b[np.arange(nb) % b.size] * 2.0 - 1.0          # ±1
        c1, c2 = coef[:, u1, v1], coef[:, u2, v2]
        diff = c1 - c2
        corr = (tgt * self.delta - diff) / 2.0
        coef[:, u1, v1] = c1 + corr
        coef[:, u2, v2] = c2 - corr
        y_new = _unblocks(_idct2(coef), *y.shape)
        stego = _with_y(cover, y_new)
        s = float(np.clip(strength, 0.0, 1.0))
        return np.clip((1 - s) * cover + s * stego, 0, 1).astype(np.float32)

    def decode(self, img):
        y = _y_plane(img)
        coef = _dct2(_blocks(y))
        nb = coef.shape[0]
        (u1, v1), (u2, v2) = self._pair_map(*y.shape)
        obs = (coef[:, u1, v1] - coef[:, u2, v2] > 0).astype(np.uint8)
        return _repeat_vote(obs, np.arange(nb), self.msg_len, nb)


# ---------------------------------------------------------------------------
# 4. DWT-DCT-SVD (经典盲鲁棒组合; 见 2018 IEEE Access 一类工程做法)
# ---------------------------------------------------------------------------
def _dwt2(x: np.ndarray):
    h, w = x.shape
    q = x.reshape(h // 2, 2, w // 2, 2)
    a, b = q[:, 0, :, 0], q[:, 0, :, 1]
    c, d = q[:, 1, :, 0], q[:, 1, :, 1]
    ll, lh = (a + b + c + d) / 2.0, (a - b + c - d) / 2.0
    hl, hh = (a + b - c - d) / 2.0, (a - b - c + d) / 2.0
    return ll, (lh, hl, hh)


def _idwt2(ll: np.ndarray, rest) -> np.ndarray:
    lh, hl, hh = rest
    a = (ll + lh + hl + hh) / 2.0
    b = (ll - lh + hl - hh) / 2.0
    c = (ll + lh - hl - hh) / 2.0
    d = (ll - lh - hl + hh) / 2.0
    h2, w2 = ll.shape
    out = np.empty((h2 * 2, w2 * 2), dtype=np.float32)
    out[0::2, 0::2], out[0::2, 1::2] = a, b
    out[1::2, 0::2], out[1::2, 1::2] = c, d
    return out


class DWTDCTSVDAlgo:
    name = "dwt_dct_svd"
    title = "DWT-DCT-SVD"
    paper = ("DWT + 分块 DCT + SVD 奇异值量化 —— 经典盲鲁棒组合 "
             "(如 Liu & Tan, IEEE Access 2018 一类; 各家实现细节不同)")
    fidelity = ("1 级 Haar → LL 分 8×8 → DCT → 最大奇异值奇偶量化; "
                "取 LL 是为了抗 JPEG (能量集中), 尺寸须为 16 的倍数")
    trainable = False
    default_msg_len = 64
    delta = 70.0

    def __init__(self, msg_len: int = 64, delta: float = 70.0, **_):
        self.msg_len = int(msg_len)
        self.delta = float(delta)

    def _svd_of(self, coef: np.ndarray):
        """批量 8x8 SVD → (U, S, Vt) 列表 (numpy 无批量 svd, 逐块即可)。"""
        us, ss, vs = [], [], []
        for m in coef:
            u, s, vt = np.linalg.svd(m)
            us.append(u)
            ss.append(s)
            vs.append(vt)
        return us, np.stack(ss), vs

    def encode(self, cover, bits, strength=1.0):
        y = _y_plane(cover)
        h, w = y.shape
        ll, rest = _dwt2(y)
        coef = _dct2(_blocks(ll))
        us, ss, vs = self._svd_of(coef)
        nb = ss.shape[0]
        b = np.asarray(bits, dtype=np.uint8).reshape(-1)
        target = b[np.arange(nb) % b.size]
        s0 = ss[:, 0]
        q = np.rint(s0 / self.delta)
        need = (np.mod(q, 2).astype(np.int64) != target)
        step = np.where(s0 - q * self.delta >= 0, 1.0, -1.0)
        q = np.where(need, q + step, q)
        ss[:, 0] = q * self.delta
        blocks = np.stack([us[i] @ np.diag(ss[i]) @ vs[i] for i in range(nb)])
        ll_new = _unblocks(_idct2(blocks), *ll.shape)
        y_new = _idwt2(ll_new, rest)
        stego = _with_y(cover, y_new)
        s = float(np.clip(strength, 0.0, 1.0))
        return np.clip((1 - s) * cover + s * stego, 0, 1).astype(np.float32)

    def decode(self, img):
        y = _y_plane(img)
        ll, _ = _dwt2(y)
        coef = _dct2(_blocks(ll))
        nb = coef.shape[0]
        s0 = np.empty(nb, dtype=np.float32)
        for i, m in enumerate(coef):
            s0[i] = np.linalg.svd(m, compute_uv=False)[0]
        obs = np.mod(np.rint(s0 / self.delta).astype(np.int64), 2).astype(np.uint8)
        return _repeat_vote(obs, np.arange(nb), self.msg_len, nb)


# ---------------------------------------------------------------------------
# 5. DFT 频域: 周期模板 + 密钥化扩频 (Pereira & Pun 2000 模板思想)
# ---------------------------------------------------------------------------
class DFTTemplateAlgo:
    name = "dft_template"
    title = "DFT 模板 + 频域扩频"
    paper = ("Pereira & Pun, Fast Robust Template Matching for Affine "
             "Resistant Image Watermarks, 2000 (模板同步思想)")
    fidelity = ("在 FFT 幅度谱中环带内用密钥选频点对, 强制幅度差符号编码比特 "
                "(共轭对称保实图); 模板峰未实现, 只保留频域扩频本体")
    trainable = False
    default_msg_len = 64
    delta = 0.8
    key = 4242

    def __init__(self, msg_len: int = 64, delta: float = 0.8, key: int = 4242,
                 rep: int = 4, **_):
        self.msg_len = int(msg_len)
        self.delta = float(delta)
        self.key = int(key)
        self.rep = int(rep)
        self._pairs: Dict[Tuple[int, int], List[Tuple[Tuple[int, int],
                                                      Tuple[int, int]]]] = {}

    def _pairs_for(self, h: int, w: int):
        if (h, w) in self._pairs:
            return self._pairs[(h, w)]
        rng = np.random.default_rng(self.key)
        cy, cx = h // 2, w // 2
        rmin = max(2, int(0.10 * min(h, w)))
        rmax = max(rmin + 1, int(0.22 * min(h, w)))
        need = self.msg_len * self.rep
        used, pairs = set(), []
        for _ in range(need * 40):
            if len(pairs) >= need:
                break
            r = int(rng.integers(rmin, rmax + 1))
            th = float(rng.uniform(0, 2 * np.pi))
            p = (int(round(cy + r * np.sin(th))), int(round(cx + r * np.cos(th))))
            th2 = th + np.pi / 2
            q = (int(round(cy + r * np.sin(th2))), int(round(cx + r * np.cos(th2))))
            for pt in (p, q):
                if not (0 <= pt[0] < h and 0 <= pt[1] < w):
                    break
                if pt[0] < cy or (pt[0] == cy and pt[1] <= cx):
                    break
            else:
                if p == q or p in used or q in used:
                    continue
                used.update((p, q))
                pairs.append((p, q))
        if len(pairs) < need:
            raise ValueError(f"DFT 频点不够: 需要 {need}, 只找到 {len(pairs)} "
                             f"(图太小? 至少 96²)")
        self._pairs[(h, w)] = pairs
        return pairs

    def encode(self, cover, bits, strength=1.0):
        y = _y_plane(cover)
        h, w = y.shape
        f = np.fft.fft2(y) / (h * w)
        b = np.asarray(bits, dtype=np.uint8).reshape(-1)
        pairs = self._pairs_for(h, w)
        for j, (p, q) in enumerate(pairs):
            tgt = self.delta * (1.0 if b[j % b.size] else -1.0)
            mp, mq = abs(f[p]), abs(f[q])
            corr = (tgt - (mp - mq)) / 2.0
            mp2, mq2 = max(mp + corr, 0.0), max(mq - corr, 0.0)
            if mp > 1e-12:
                f[p] = f[p] * (mp2 / mp)
            if mq > 1e-12:
                f[q] = f[q] * (mq2 / mq)
            f[(h - p[0]) % h, (w - p[1]) % w] = np.conj(f[p])
            f[(h - q[0]) % h, (w - q[1]) % w] = np.conj(f[q])
        y_new = np.real(np.fft.ifft2(f * (h * w)))
        stego = _with_y(cover, y_new)
        s = float(np.clip(strength, 0.0, 1.0))
        return np.clip((1 - s) * cover + s * stego, 0, 1).astype(np.float32)

    def decode(self, img):
        y = _y_plane(img)
        h, w = y.shape
        f = np.fft.fft2(y) / (h * w)
        pairs = self._pairs_for(h, w)
        obs = np.array([1 if abs(f[p]) - abs(f[q]) > 0 else 0
                        for p, q in pairs], dtype=np.uint8)
        idx = np.arange(obs.size) % self.msg_len
        return _repeat_vote(obs, idx, self.msg_len, obs.size)


# ---------------------------------------------------------------------------
# 注册表 / 统一包装
# ---------------------------------------------------------------------------
ALGOS = {c.name: c for c in (LSBAlgo, DCTQIMAlgo, DCTSpreadAlgo,
                             DWTDCTSVDAlgo, DFTTemplateAlgo)}


def is_algo(name: str) -> bool:
    return name in ALGOS


class ClassicModel:
    """把算法对象包装成与 WMModel 相同的 encode/decode 形状 (f32 图像入出)。"""

    def __init__(self, algo):
        self.algo = algo
        self.msg_len = int(algo.msg_len)
        self.framework = f"algo:{algo.name}"
        self.title = algo.title

    def encode(self, cover, bits, strength: float = 1.0) -> np.ndarray:
        return self.algo.encode(np.asarray(cover, np.float32),
                                np.asarray(bits, np.uint8), float(strength))

    def decode(self, img) -> np.ndarray:
        return np.asarray(self.algo.decode(np.asarray(img, np.float32)),
                          dtype=np.uint8).reshape(-1)


def make(name: str, msg_len: int = None, size: int = None, **kw) -> ClassicModel:
    """按名字造一个算法模型; msg_len 缺省用该算法默认值。"""
    if name not in ALGOS:
        raise ValueError(f"未知传统算法 '{name}', 可选: {sorted(ALGOS)}")
    cls = ALGOS[name]
    ml = int(msg_len or cls.default_msg_len)
    if name == "dft_template" and size and size < 96:
        raise ValueError(f"dft_template 需要 size>=96 (当前 {size})")
    return ClassicModel(cls(msg_len=ml, **kw))


def meta_list() -> List[Dict[str, Any]]:
    """给 WebUI 的算法清单 (含默认消息长/出处/保真说明)。"""
    out = []
    for name, cls in ALGOS.items():
        out.append({"name": name, "framework": f"algo:{name}",
                    "title": cls.title, "paper": cls.paper,
                    "fidelity": cls.fidelity, "msg_len": cls.default_msg_len,
                    "trainable": False})
    return out
