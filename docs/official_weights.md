# 经典水印框架：官方权重清单

> 口径说明：本表只列**原作者/官方实现**发布的权重。`wmflow` 里的 10 个配方是
> 「模块级结构对照」，网络结构与官方实现不同，**不能直接加载下表权重**。
> 若要用官方权重做对照实验，请在官方仓库里跑；`wmflow` 的权重由自己的
> `训练` 页签产生（存于 `runs/`）。

核对日期：2026-12-02

| 框架 | 官方代码 | 官方权重 | 协议 | 备注 |
|---|---|---|---|---|
| **HiDDeN** | [ando-khachatryan/HiDDeN](https://github.com/ando-khachatryan/HiDDeN)（原作者 Lua 版 [jirenz/HiDDeN](https://github.com/jirenz/HiDDeN)） | 仓库 `./experiments/` 内含各噪声实验的 checkpoint（crop / jpeg / dropout / combined 等） | 未标注 | 非原作者复现，作者明确说「尚未完全复现论文结果」；原作者仓库无权重 |
| **StegaStamp** | [tancik/StegaStamp](https://github.com/tancik/StegaStamp) | `wget http://people.eecs.berkeley.edu/~tancik/stegastamp/saved_models.tar.xz`<br>检测器：`detector_models.tar.xz` | 未标注 | 官方 TensorFlow 1.13 模型；100bit → ECC 后 56bit。社区 PyTorch 版 [tuo-chen/StegaStamp-pytorch](https://github.com/tuo-chen/StegaStamp-pytorch) 带 `asset/best.pth`（ImageNet-1k 训练） |
| **MBRS** | [jzyustc/MBRS](https://github.com/jzyustc/MBRS) | README 中的 Google Drive 链接（连同 `results/xxx/models/` 目录结构） | 未标注 | 128²/30bit，需 PyTorch 1.5 + kornia 0.3；仓库 README 有训练细节 |
| **VideoSeal** | [facebookresearch/videoseal](https://github.com/facebookresearch/videoseal) | `wget https://dl.fbaipublicfiles.com/videoseal/checkpoint.pth`<br>或 `videoseal.load("videoseal")` 首次自动从 Hugging Face 下载 | **MIT** | v1.0 为 256bit；另有 PixelSeal(256bit)、ChunkySeal(1024bit)，见仓库 Model Zoo。仓库还含 MBRS/CIN/TrustMark/WAM 的适配基线 |
| **RivaGAN** | [DAI-Lab/RivaGAN](https://github.com/DAI-Lab/RivaGAN) | 官方仓库**未发布**预训练权重，只有训练代码（`model.fit(...); model.save()`） | MIT | 常用可用权重在 [invisible-watermark](https://github.com/ShieldMnt/invisible-watermark) 包内：`rivagan_encoder.onnx` / `rivagan_decoder.onnx`（32bit，社区导出，非原作者） |
| **UDH** | [ChaoningZhang/Universal-Deep-Hiding](https://github.com/ChaoningZhang/Universal-Deep-Hiding) | [训练权重（Nextcloud）](https://cloud.frameau.xyz/index.php/s/dFGagRWystSss7D) → 下载 `training/` 放项目根；[2021 补充权重](https://cloud.frameau.xyz/index.php/s/YDowXx5L8LqTaoM) | **仅非商业学术用途** | PyTorch 0.4.1 时代代码；水印是「隐藏整张秘密图」而非 30bit 短消息 |
| **CIN** | [rmpku/CIN](https://github.com/rmpku/CIN) | [Google Drive](https://drive.google.com/file/d/1wqnqhPv92mHwkEI4nMh-sI5aDgh-usr7/view?usp=share_link) | 未标注 | ACM MM'22，可逆+非可逆结合；训练用 DIV2K |
| **PIMoG** | [FangHanNUS/PIMoG-...](https://github.com/FangHanNUS/PIMoG-An-Effective-Screen-shooting-Noise-Layer-Simulation-for-Deep-Learning-Based-Watermarking-Netw) | 仓库内置（`main.py --embedding_epoch 99`，即 `models/` 下的 epoch99 权重） | 未标注 | 屏摄噪声层（透视/光照/摩尔纹 + 高斯）；无单独下载链接，需 clone |
| **TrustMark** | [adobe/trustmark](https://github.com/adobe/trustmark) | 首次使用自动下载（2026-04 起从 Netlify 改为 S3）：<br>`https://cai-watermark.adobe.net/watermarking/trustmark-models/encoder_Q.ckpt`<br>`.../decoder_Q.ckpt`（P 变体同理） | **MIT**（代码与权重） | 100bit payload + BCH ECC；onnx 镜像见 [huggingface/jean-is/trustmark-onnx](https://huggingface.co/jean-is/trustmark-onnx)；MD5 在 `python/trustmark/trustmark.py` 的 `MODEL_CHECKSUMS` |
| **SepMark** | [sh1newu/SepMark](https://github.com/sh1newu/SepMark) | README 中 "here" 链接（SimSwap / GANimation / StarGAN-Male 三种训练模型） | **仅非商业学术用途** | 双解码器：Tracer 鲁棒溯源 + Detector 半脆弱检测；依赖 Deepfake 模型复现 |

## 直接可下载的权重（脚本）

`bash scripts/fetch_official_weights.sh [目标目录]` 会下载有直链的部分
（VideoSeal / TrustMark / StegaStamp / UDH），Google Drive 那一批需要浏览器或
`gdown`，脚本只打印提示不自动下载。

## 与 wmflow 的关系

这些权重**不能直接拖进 wmflow 的 `权重` 下拉框**——那个下拉只列 `runs/` 下
由本项目的 `训练` 页签产生的 ckpt，且结构快照要与当前配方一致。要做官方
权重对照，建议：

1. 在官方仓库里跑推理，把结果（嵌入图/提取比特）导出成图片；
2. 在 wmflow 的「评测」页签用同样的数据集和攻击套件跑自己的模型；
3. 两边按 BER / PSNR 口径对比（注意消息长度和 ECC 口径不同）。
