"""经典水印框架的积木配方 (模块级忠实, 层级简化)。

每个配方 = encoder/decoder 两张 NetSpec + 元信息 (论文/攻击套件/保真口径)。
保真口径 (对齐既往裁决纪律): 称"模块级结构对照复现", 不称官方等价复现;
层宽/层深按 128² 输入合理化, 差异在此逐条注明。

已收录 (按时间序):
  LSB / DCT-QIM / DCT-SS / DWT-DCT-SVD / DFT 模板 —— 非学习经典算法在 classic.py
  HiDDeN (Zhu et al. ECCV 2018; jirenz/HiDDeN, ando-khachatryan/HiDDeN):
    encoder = msg_map → concat → conv×2(下采样) → res×4 → up×2 → conv3 → +cover
    decoder = conv×3(下采样) → res×4 → GAP → bit_head
    训练期 Denoiser (crop/dropout/blur/noise/JPEG) 在编解码之间 —— 属训练侧。
  RivaGAN (Zhang et al., 2019; bytedance/RivaGAN): 双流 (空域/频域) + 注意力,
    encoder = msg→通道铺图 → concat → conv → res×2 → 注意力 → up → +cover
    decoder = conv×3 → res×2 → 注意力 → bit_head
  CIN (Xiang et al., AAAI 2020): 可逆网络, 整网**不上/下采样** (信息无损),
    这里用全分辨率 conv+res 主干表达"无池化"这一结构约束, 逆变换本身不建模。
  StegaStamp (Tancik et al. CVPR 2020; tancik/StegaStamp): 100bit, 残差×7。
  UDH (Zhang et al., ICCV 2021): 可逆密集块堆叠, 用 dense_block 表达增长式耦合。
  MBRS (Jia et al. ACM MM 2021; jzyustc/MBRS): 骨干同 HiDDeN 形; 贡献在训练侧
    (mini-batch 真实+模拟 JPEG)——配方记 train_note。
  PIMoG (Fang et al., ACM MM 2022): 屏摄鲁棒, 深层解码 + SE 注意力, 训练侧带
    屏摄仿真 (moire/blur/color shift)。
  SepMark (Wu et al., 2023): 鲁棒水印 + 脆弱水印双解码分支, 这里取鲁棒分支。
  VideoSeal (Facebook Research, 2024; 含 PixelSeal/ChunkySeal): 图像模型侧 256bit。
  TrustMark (Bui et al., 2024): 分辨率无关, 轻量编码 + 全局池化解码。
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from .netspec import NetSpec


def _enc(name: str, msg_len: int, size: int, n_res: int,
         mid_ch: int = 64) -> Dict[str, Any]:
    """通用 encoder 骨架: msg_map→concat→down×2→res×n→up×2→conv3→+cover。"""
    mods = [
        {"id": "mm", "type": "msg_map", "params": {"out_ch": 1}, "from": ["message"]},
        {"id": "cat", "type": "concat", "from": ["image", "mm"]},
        {"id": "d1", "type": "conv_block", "params": {"out_ch": 32, "stride": 2}},
        {"id": "d2", "type": "conv_block", "params": {"out_ch": mid_ch, "stride": 2}},
    ]
    prev = "d2"
    for i in range(n_res):
        mods.append({"id": f"r{i+1}", "type": "res_block"})
        prev = f"r{i+1}"
    mods += [
        {"id": "u1", "type": "up_block", "params": {"out_ch": 32}},
        {"id": "u2", "type": "up_block", "params": {"out_ch": 16}},
        {"id": "c3", "type": "residual_out"},
        {"id": "out", "type": "residual_add", "from": ["c3", "image"]},
    ]
    return {"name": name,
            "input": {"image": [3, size, size], "message": [msg_len]},
            "modules": mods, "output": "out"}


def _dec(name: str, msg_len: int, size: int, n_res: int,
         mid_ch: int = 64) -> Dict[str, Any]:
    mods = [
        {"id": "d1", "type": "conv_block", "params": {"out_ch": 32, "stride": 2}},
        {"id": "d2", "type": "conv_block", "params": {"out_ch": mid_ch, "stride": 2}},
        {"id": "d3", "type": "conv_block", "params": {"out_ch": mid_ch, "stride": 2}},
    ]
    for i in range(n_res):
        mods.append({"id": f"r{i+1}", "type": "res_block"})
    mods.append({"id": "out", "type": "bit_head", "params": {"msg_len": msg_len}})
    return {"name": name,
            "input": {"image": [3, size, size]},
            "modules": mods, "output": "out"}


# ---------------------------------------------------------------------------
# HiDDeN
# ---------------------------------------------------------------------------
HIDDEN = {
    "framework": "hidden",
    "paper": "HiDDeN: Hiding Data with Deep Networks (Zhu et al., ECCV 2018)",
    "msg_len": 30, "size": 128,
    "fidelity": "模块级结构对照 (msg预处理→concat→下采样→残差→上采样→+cover); "
                "层宽统一到 32/64, 原实现 hidden_size=64 一致; "
                "训练期 Denoiser 5 层属训练侧不进推理积木",
    "train_note": "encoder→Denoiser(crop/dropout/gauss-blur/noise/JPEG近似)→decoder 联训",
    "attacks_train": ["crop", "dropout", "gaussian_blur", "gaussian_noise", "jpeg_approx"],
}


def hidden(msg_len: int = 30, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = NetSpec(_enc("hidden_encoder", msg_len, size, n_res=4))
    dec = NetSpec(_dec("hidden_decoder", msg_len, size, n_res=4))
    return enc, dec, HIDDEN


# ---------------------------------------------------------------------------
# StegaStamp
# ---------------------------------------------------------------------------
STEGASTAMP = {
    "framework": "stegastamp",
    "paper": "StegaStamp: Invisible Hyperlinks in Physical Photographs "
             "(Tancik et al., CVPR 2020)",
    "msg_len": 100, "size": 128,
    "fidelity": "模块级 (残差更深 7 块, 对应原 encoder 7×residual); "
                "decoder 两段下采样; 原实现输入 400², 此处 128² 归一化",
    "train_note": "可微扰动层 (blur/noise/DCT-JPEG/spatial transformer) 插编解码间联训",
    "attacks_train": ["blur", "noise", "dct_jpeg", "spatial_affine"],
}


def stegastamp(msg_len: int = 100, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = NetSpec(_enc("stegastamp_encoder", msg_len, size, n_res=7, mid_ch=64))
    dec = NetSpec(_dec("stegastamp_decoder", msg_len, size, n_res=4))
    return enc, dec, STEGASTAMP


# ---------------------------------------------------------------------------
# MBRS
# ---------------------------------------------------------------------------
MBRS = {
    "framework": "mbrs",
    "paper": "MBRS: Enhancing Robustness of DNN-based Watermarking by "
             "Mini-Batch of Real and Simulated JPEG Compression (Jia et al., ACM MM 2021)",
    "msg_len": 30, "size": 128,
    "fidelity": "骨干与 HiDDeN 同构 (论文即以多骨干做容器); "
                "贡献在训练侧 mini-batch 真实 JPEG 插桩, 用 train_note 表达",
    "train_note": "mini-batch 内真实 JPEG 压缩与模拟 JPEG 混合 (真 JPEG 插桩), "
                  "两阶段: 预训 100ep + 微调 50ep (lr 1e-3→1e-4)",
    "attacks_train": ["jpeg_real", "jpeg_sim", "crop", "dropout", "gaussian_blur", "gaussian_noise"],
}


def mbrs(msg_len: int = 30, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = NetSpec(_enc("mbrs_encoder", msg_len, size, n_res=4))
    dec = NetSpec(_dec("mbrs_decoder", msg_len, size, n_res=4))
    return enc, dec, MBRS


# ---------------------------------------------------------------------------
# VideoSeal (图像模型侧)
# ---------------------------------------------------------------------------
VIDEOSEAL = {
    "framework": "videoseal",
    "paper": "VideoSeal: Open and efficient video and image watermarking "
             "(Facebook Research, 2024; 含 PixelSeal/ChunkySeal 后续)",
    "msg_len": 256, "size": 128,
    "fidelity": "模块级结构对照 (图像模型侧: 低频嵌入思想 → msg_map 平滑铺图 + "
                "较深解码主干对应鲁棒检测+提取双任务); 时域一致性是视频侧逻辑不在此",
    "train_note": "以可微模糊为主的攻击训练 (blurring), 对物理拍摄/再编码鲁棒; "
                  "检测头=bit logits 阈值 (detect), 提取=同 logits>0",
    "attacks_train": ["blur", "noise", "jpeg_sim", "resize"],
}


def videoseal(msg_len: int = 256, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = NetSpec(_enc("videoseal_encoder", msg_len, size, n_res=3, mid_ch=64))
    dec = NetSpec(_dec("videoseal_decoder", msg_len, size, n_res=5, mid_ch=64))
    return enc, dec, VIDEOSEAL


# ---------------------------------------------------------------------------
# RivaGAN (双流 + 注意力)
# ---------------------------------------------------------------------------
RIVAGAN = {
    "framework": "rivagan",
    "paper": "RivaGAN: Robust and Invisible Video Watermarking with Attention "
             "(Zhang et al., 2019; bytedance/RivaGAN)",
    "venue": "arXiv 2019",
    "code": "https://github.com/bytedance/RivaGAN",
    "msg_len": 32, "size": 128,
    "fidelity": "模块级结构对照: 消息通道铺图 + 时空注意力 (用 trans_block 表达) + "
                "残差主干; 原实现双流 (空域/频域) 在视频上并联, 这里合并成单流, "
                "只保留结构要点 (注意力在主干中部, 100% residual)",
    "train_note": "对抗训练 (判别器) + 视频压缩/噪声扰动; 判别器属训练侧不进推理积木",
    "attacks_train": ["combo", "blur", "noise", "jpeg_approx"],
}


def rivagan(msg_len: int = 32, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = {"name": "rivagan_encoder",
           "input": {"image": [3, size, size], "message": [msg_len]},
           "modules": [
               {"id": "mm", "type": "msg_map", "params": {"out_ch": 32},
                "from": ["message"]},
               {"id": "cat", "type": "concat", "from": ["image", "mm"]},
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 64, "stride": 2}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "t1", "type": "trans_block", "params": {"heads": 4}},
               {"id": "u1", "type": "up_block", "params": {"out_ch": 16}},
               {"id": "c3", "type": "residual_out"},
               {"id": "out", "type": "residual_add", "from": ["c3", "image"]},
           ], "output": "out"}
    dec = {"name": "rivagan_decoder",
           "input": {"image": [3, size, size]},
           "modules": [
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 32, "stride": 2}},
               {"id": "d2", "type": "conv_block",
                "params": {"out_ch": 64, "stride": 2}},
               {"id": "d3", "type": "conv_block",
                "params": {"out_ch": 64, "stride": 2}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "t1", "type": "trans_block", "params": {"heads": 4}},
               {"id": "out", "type": "bit_head", "params": {"msg_len": msg_len}},
           ], "output": "out"}
    return NetSpec(enc), NetSpec(dec), RIVAGAN


# ---------------------------------------------------------------------------
# CIN (可逆, 全分辨率)
# ---------------------------------------------------------------------------
CIN = {
    "framework": "cin",
    "paper": "Robust Image Hiding by Invertible Network (Xiang et al., AAAI 2020)",
    "venue": "AAAI 2020",
    "code": "https://github.com/TomTomTommi/UDH (同期可逆水印代表)",
    "msg_len": 64, "size": 128,
    "fidelity": "结构要点是**可逆/无信息损失**: 整网不上采样/下采样、不做残差裁剪, "
                "这里用全分辨率 conv+res 主干表达该约束; 可逆耦合层本身不建模 "
                "(提取端是独立 decoder, 不是严格逆变换)",
    "train_note": "可逆约束下直接优化 enc→dec 往返; 攻击用 combo",
    "attacks_train": ["combo", "noise", "blur"],
}


def cin(msg_len: int = 64, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = {"name": "cin_encoder",
           "input": {"image": [3, size, size], "message": [msg_len]},
           "modules": [
               {"id": "mm", "type": "msg_map", "params": {"out_ch": 2},
                "from": ["message"]},
               {"id": "cat", "type": "concat", "from": ["image", "mm"]},
               {"id": "c1", "type": "conv_block", "params": {"out_ch": 24}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "r3", "type": "res_block"},
               {"id": "c3", "type": "residual_out"},
               {"id": "out", "type": "residual_add", "from": ["c3", "image"]},
           ], "output": "out"}
    dec = {"name": "cin_decoder",
           "input": {"image": [3, size, size]},
           "modules": [
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 32, "stride": 2}},
               {"id": "d2", "type": "conv_block",
                "params": {"out_ch": 64, "stride": 2}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "r3", "type": "res_block"},
               {"id": "c1", "type": "conv_block", "params": {"out_ch": 64}},
               {"id": "out", "type": "bit_head", "params": {"msg_len": msg_len}},
           ], "output": "out"}
    return NetSpec(enc), NetSpec(dec), CIN


# ---------------------------------------------------------------------------
# UDH (可逆 + 密集耦合)
# ---------------------------------------------------------------------------
UDH = {
    "framework": "udh",
    "paper": "User-Oriented Deep Hiding: A Novel Universal Deep Hiding Framework "
             "(Zhang et al., ICCV 2021)",
    "venue": "ICCV 2021",
    "code": "https://github.com/TomTomTommi/UDH",
    "msg_len": 64, "size": 128,
    "fidelity": "把可逆网络的**耦合堆叠**表达为 dense_block 增长 (逐层拼通道), "
                "再回到固定宽度残差主干; 逆变换用独立 decoder 表达, "
                "层数/增长宽度按 128² 合理化",
    "train_note": "可逆堆叠 + 往返损失; 论文的 INN 子网不进积木 (属层内实现)",
    "attacks_train": ["combo", "blur", "noise"],
}


def udh(msg_len: int = 64, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = {"name": "udh_encoder",
           "input": {"image": [3, size, size], "message": [msg_len]},
           "modules": [
               {"id": "mm", "type": "msg_map", "params": {"out_ch": 8},
                "from": ["message"]},
               {"id": "cat", "type": "concat", "from": ["image", "mm"]},
               {"id": "c1", "type": "conv_block", "params": {"out_ch": 32}},
               {"id": "dn", "type": "dense_block",
                "params": {"growth": 8, "n_layers": 3}},
               {"id": "c2", "type": "conv_block", "params": {"out_ch": 32}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "c3", "type": "residual_out"},
               {"id": "out", "type": "residual_add", "from": ["c3", "image"]},
           ], "output": "out"}
    dec = {"name": "udh_decoder",
           "input": {"image": [3, size, size]},
           "modules": [
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 32, "stride": 2}},
               {"id": "dn", "type": "dense_block",
                "params": {"growth": 12, "n_layers": 3}},
               {"id": "c1", "type": "conv_block", "params": {"out_ch": 64}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "out", "type": "bit_head", "params": {"msg_len": msg_len}},
           ], "output": "out"}
    return NetSpec(enc), NetSpec(dec), UDH


# ---------------------------------------------------------------------------
# PIMoG (屏摄鲁棒)
# ---------------------------------------------------------------------------
PIMOG = {
    "framework": "pimog",
    "paper": "PIMoG: An Effective Screen-shooting Noise-Layer Simulation for "
             "Deep-learning-based Watermarking Network (Fang et al., ACM MM 2022)",
    "venue": "ACM MM 2022",
    "code": "https://github.com/FangHanN/PIMoG_pytorch",
    "msg_len": 64, "size": 128,
    "fidelity": "解码侧更深 (下采样×3) + SE 注意力, 对应论文对屏摄失真的强建模; "
                "屏摄噪声层 (moiré/模糊/色偏/透视) 属训练侧, 用 train_note 表达",
    "train_note": "训练时插屏摄噪声层仿真 (摩尔纹/高斯模糊/亮度对比度/色偏/JPEG), "
                  "推理图只留编解码",
    "attacks_train": ["screen_shoot", "moire", "blur", "jpeg_approx", "brightness"],
}


def pimog(msg_len: int = 64, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = NetSpec(_enc("pimog_encoder", msg_len, size, n_res=3, mid_ch=64))
    dec = NetSpec({"name": "pimog_decoder",
                   "input": {"image": [3, size, size]},
                   "modules": [
                       {"id": "d1", "type": "conv_block",
                        "params": {"out_ch": 32, "stride": 2}},
                       {"id": "d2", "type": "conv_block",
                        "params": {"out_ch": 64, "stride": 2}},
                       {"id": "d3", "type": "conv_block",
                        "params": {"out_ch": 64, "stride": 2}},
                       {"id": "r1", "type": "res_block"},
                       {"id": "r2", "type": "res_block"},
                       {"id": "r3", "type": "res_block"},
                       {"id": "r4", "type": "res_block"},
                       {"id": "se", "type": "se_block"},
                       {"id": "out", "type": "bit_head",
                        "params": {"msg_len": msg_len}},
                   ], "output": "out"})
    return enc, dec, PIMOG


# ---------------------------------------------------------------------------
# TrustMark (分辨率无关)
# ---------------------------------------------------------------------------
TRUSTMARK = {
    "framework": "trustmark",
    "paper": "TrustMark: Universal Watermarking for Arbitrary Resolution "
             "Images (Bui et al., 2024)",
    "venue": "arXiv / Google Research 2024",
    "code": "https://github.com/adobe/trustmark",
    "msg_len": 40, "size": 128,
    "fidelity": "结构要点: 编码端轻量 (先 1×1 融合再下采样/上采样), 解码端**全局池化**"
                "后接 MLP → 与分辨率解耦; 论文的 TCM 编码属消息侧, 不进积木",
    "train_note": "分辨率无关训练 (随机缩放每批), 攻击以模糊/压缩为主",
    "attacks_train": ["resize", "blur", "jpeg_approx", "noise"],
}


def trustmark(msg_len: int = 40, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = {"name": "trustmark_encoder",
           "input": {"image": [3, size, size], "message": [msg_len]},
           "modules": [
               {"id": "mm", "type": "msg_map", "params": {"out_ch": 1},
                "from": ["message"]},
               {"id": "cat", "type": "concat", "from": ["image", "mm"]},
               {"id": "c1", "type": "conv_block", "params": {"out_ch": 16}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 32, "stride": 2}},
               {"id": "r3", "type": "res_block"},
               {"id": "r4", "type": "res_block"},
               {"id": "u1", "type": "up_block", "params": {"out_ch": 16}},
               {"id": "c3", "type": "residual_out"},
               {"id": "out", "type": "residual_add", "from": ["c3", "image"]},
           ], "output": "out"}
    dec = {"name": "trustmark_decoder",
           "input": {"image": [3, size, size]},
           "modules": [
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 32, "stride": 2}},
               {"id": "d2", "type": "conv_block",
                "params": {"out_ch": 64, "stride": 2}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "se", "type": "se_block"},
               {"id": "out", "type": "bit_head", "params": {"msg_len": msg_len}},
           ], "output": "out"}
    return NetSpec(enc), NetSpec(dec), TRUSTMARK


# ---------------------------------------------------------------------------
# SepMark (鲁棒 + 脆弱双分支; 这里取鲁棒分支)
# ---------------------------------------------------------------------------
SEPMARK = {
    "framework": "sepmark",
    "paper": "SepMark: Deep Separable Watermarking for Unified Source Tracing "
             "and Tampering Localization (Wu et al., 2023)",
    "venue": "ACM MM 2023",
    "code": "https://github.com/shuren-wu/SepMark",
    "msg_len": 64, "size": 128,
    "fidelity": "论文是**一个编码器 + 两个解码器** (鲁棒分支/脆弱分支); 本配方只建"
                "鲁棒分支, 脆弱分支(篡改定位)未建, 故称结构对照而非完整复现",
    "train_note": "两分支联合训练, 脆弱分支要吃篡改注入; 本仓库只训鲁棒分支",
    "attacks_train": ["combo", "jpeg_approx", "crop_resize", "dropout"],
}


def sepmark(msg_len: int = 64, size: int = 128) -> Tuple[NetSpec, NetSpec, dict]:
    enc = {"name": "sepmark_encoder",
           "input": {"image": [3, size, size], "message": [msg_len]},
           "modules": [
               {"id": "mm", "type": "msg_map", "params": {"out_ch": 2},
                "from": ["message"]},
               {"id": "cat", "type": "concat", "from": ["image", "mm"]},
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 32, "stride": 2}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "r3", "type": "res_block"},
               {"id": "r4", "type": "res_block"},
               {"id": "r5", "type": "res_block"},
               {"id": "u1", "type": "up_block", "params": {"out_ch": 16}},
               {"id": "c3", "type": "residual_out"},
               {"id": "out", "type": "residual_add", "from": ["c3", "image"]},
           ], "output": "out"}
    dec = {"name": "sepmark_decoder",
           "input": {"image": [3, size, size]},
           "modules": [
               {"id": "d1", "type": "conv_block",
                "params": {"out_ch": 32, "stride": 2}},
               {"id": "d2", "type": "conv_block",
                "params": {"out_ch": 64, "stride": 2}},
               {"id": "r1", "type": "res_block"},
               {"id": "r2", "type": "res_block"},
               {"id": "r3", "type": "res_block"},
               {"id": "se", "type": "se_block"},
               {"id": "out", "type": "bit_head", "params": {"msg_len": msg_len}},
           ], "output": "out"}
    return NetSpec(enc), NetSpec(dec), SEPMARK


RECIPES = {
    "hidden": hidden,
    "stegastamp": stegastamp,
    "mbrs": mbrs,
    "videoseal": videoseal,
    "rivagan": rivagan,
    "udh": udh,
    "cin": cin,
    "pimog": pimog,
    "trustmark": trustmark,
    "sepmark": sepmark,
}


def list_recipes() -> Dict[str, Dict[str, Any]]:
    """框架清单 (给 WebUI 下拉/文档): 名字 → 元信息 (不含具体积木)。"""
    out = {}
    for name, fn in RECIPES.items():
        try:
            _e, _d, meta = fn()
            out[name] = {k: meta.get(k) for k in
                         ("framework", "paper", "msg_len", "size", "fidelity",
                          "train_note", "attacks_train", "venue", "code")}
            out[name]["trainable"] = True
        except Exception as e:                      # 单个配方坏了不拖垮整个清单
            out[name] = {"framework": name, "error": str(e), "trainable": True}
    return out


def describe_framework(framework: str, msg_len=None, size=None) -> str:
    """整个框架的系统化 prompt (encoder+decoder+元信息), 给大模型 API 用。"""
    fn = RECIPES[framework]
    kw = {}
    if msg_len:
        kw["msg_len"] = msg_len
    if size:
        kw["size"] = size
    enc, dec, meta = fn(**kw)
    parts = [
        f"# 水印框架系统化描述: {meta['framework']}",
        f"- 论文: {meta['paper']}",
        f"- 消息长: {enc.inputs['message'][0]}, 输入 {enc.inputs['image']}",
        f"- 保真口径: {meta['fidelity']}",
        f"- 训练侧: {meta.get('train_note', '')}",
        f"- 训练期攻击: {meta.get('attacks_train', [])}",
        "",
        enc.render_prompt("## 以下为 encoder"),
        "",
        dec.render_prompt("## 以下为 decoder"),
    ]
    return "\n".join(parts)
