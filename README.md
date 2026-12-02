# wmflow

水印嵌入 / 攻击 / 提取 / 评测的**节点图工作流引擎**。工作流 = 一份 JSON，实验可复现、可组合、可缓存重放。

> 设计取自 ComfyUI 的工作流模式（类型化节点契约 + 可序列化 DAG + 惰性执行缓存），
> **clean-room 自研实现，未使用 ComfyUI 任何代码**（其为 GPL-3.0；本仓不受传染）。
> 调研与设计文档见论文调研仓 `ComfyUI工作流模式调研_水印节点化设计_20261123.md`。

## 核心概念

- **节点** = 声明式端口契约的 Python 类（`INPUT_TYPES` / `RETURN_TYPES` / 执行方法 + 可选 `VALIDATE_INPUTS` 预检 / `fingerprint_inputs` 缓存指纹）。
- **工作流** = API 格式 JSON：`{节点id: {class_type, inputs}}`，inputs 里 `[节点id, 槽]` 是连线，其余是字面量。
- **引擎**：拓扑执行 + 环检测 + **类型检查**（错线直接拒） + **输入签名缓存**（未变子图不重算） + 种子记账 + report.json 落盘。

## 类型系统

`IMAGE` (H,W,3 f32 RGB[0,1]) / `MESSAGE` (bits L 或 B×L) / `WM_MODEL` (框架句柄) / `PARAMS` / `METRICS` / `REPORT` + 标量 INT/FLOAT/STRING。

## 节点（12 核心节点）

| 节点 | 类别 | 作用 |
|---|---|---|
| CoverLoader | wm/io | 载体加载（fingerprint=文件 mtime，文件变了才重跑） |
| MessageGen | wm/io | 显式 seed 的消息比特 |
| SaveReport | wm/io | METRICS 聚合落盘 |
| WMModelLoader | wm/model | 框架适配：`lsb_toy`（冒烟）/ `s2r`（权重加载） |
| Embed | wm/model | model+cover+message+strength → 水印图 |
| Decode | wm/model | model+image → message |
| NoiseLayer | wm/attack | 可组合退化层（内置 5 层；scw 在 PYTHONPATH 时自动扩到 LAYERS 全表） |
| TranscodeChain | wm/attack | 转码链预设 none/jpeg/420/resize/wechat_lite |
| BERCompare | wm/metrics | BER/bit_errors |
| ImageProfile | wm/metrics | PSNR/对比度（scw 在位时追加 moiré/glare 族） |
| Rectify | wm/post | （P0 占位，P1 接 scw 双轨） |
| PhysicsChannel | wm/attack | （P0 占位，P1 接 scw 可微物理信道） |

框架适配路线：`lsb_toy` ✅ → `s2r` ✅(接口) → `stegastamp` / `hidden` / `mbrs` / `videoseal`（P1，适配器接口已留好，服务器上各框架仓在 `/home/lpl2025/lpl/`）。

## 网络积木 (NetSpec) —— 模块粒度约定

三层粒度（需求：显示模块、不显示单层、像搭积木一样换）：

| 粒度 | 可见性 | 例子 |
|---|---|---|
| 层 (Conv/BN/ReLU) | ❌ 不外露，只在模块的"层组成"描述串里显示 | `Conv3x3→BN→ReLU` |
| **模块 (积木)** | ✅ 主粒度：显示/可换/自动适配 | conv_block, res_block, se_block, msg_map, bit_head... |
| 网络 | 模块串成 encoder/decoder (NetSpec JSON) | hidden_encoder |

- **搭积木**：NetSpec = JSON 积木清单，`{"id","type","params","from"}` 逐块声明，隐式串联。
- **随意换模块**：改 `type` 或 `apply_patch([{"id":"r4","replace_type":"se_block"}])`。
- **自动适配参数**：`in_ch` 不填自动继承上游；通道不符**自动插 1×1 adapter**（记录在 `auto_adapters`）；`msg_map` 目标尺寸、`bit_head` 消息长自动注入；补丁套用后自动重算适配。
- **保真口径**：经典框架为"模块级结构对照"（层宽/深度合理化，差异在 `recipes.py` 逐条注明），不称官方等价复现。

已配配方（`wmflow/recipes.py`，全部可 build + 前向 + 反传）：

| 框架 | 论文 | bit | 结构要点 |
|---|---|---|---|
| `hidden` | HiDDeN, ECCV'18 | 30 | msg→concat→down×2→res×4→up×2→+cover |
| `rivagan` | RivaGAN, 2019 | 32 | 双流思想，主干中部插注意力（trans_block） |
| `cin` | CIN, AAAI'20 | 64 | **可逆/全分辨率**（不上/下采样） |
| `stegastamp` | StegaStamp, CVPR'20 | 100 | 残差×7 深编码 |
| `udh` | UDH, ICCV'21 | 64 | 可逆耦合→dense_block 增长堆叠 |
| `mbrs` | MBRS, ACM MM'21 | 30 | 骨干同 HiDDeN，贡献在训练侧真 JPEG mini-batch |
| `pimog` | PIMoG, ACM MM'22 | 64 | 屏摄鲁棒：解码下采样×3 + SE |
| `sepmark` | SepMark, ACM MM'23 | 64 | 鲁棒 + 脆弱双分支（本仓只建鲁棒分支） |
| `videoseal` | VideoSeal, 2024 | 256 | 图像模型侧，深层解码 |
| `trustmark` | TrustMark, 2024 | 40 | 分辨率无关：全局池化解码 + 轻量编码 |

保真口径：**模块级结构对照**，层宽/深度按 128² 合理化，差异逐条写在 `meta.fidelity`；训练侧攻击（Denoiser / 可微扰动 / 真 JPEG / 屏摄噪声层）记在 `meta.train_note`，不进推理积木。

### 传统（非学习）算法基线（`wmflow/classic.py`）

同一套 `encode/decode` 接口，可直接进流水线、批量评测与报告，做深度方法的对照基线：

| 算法 | 出处 | 说明 |
|---|---|---|
| `lsb` | van Schyndel, ICIP'94 | 空间域最低位，无鲁棒性（下界基线） |
| `dct_qim` | Chen & Wornell, IEEE TIT'01 | 8×8 DCT 中频奇偶量化，实测 ~37dB / 抗 JPEG50 |
| `dct_ss` | Cox, IEEE TIP'97 | 扩频思想的**盲**差分变体（密钥选频点对），~43dB / 抗 JPEG75 |
| `dwt_dct_svd` | DWT+DCT+SVD 经典组合 | LL 分块 DCT 最大奇异值量化，~40dB / 抗 JPEG50 |
| `dft_template` | Pereira & Pun, 2000 | FFT 环带密钥频点幅度差 + 共轭对称，~29dB / 抗 JPEG75 |

全部盲提取（decode 不拿原图），`strength` 统一为残差混合系数。

## 自定义配方（组装/混搭存盘 → 导出/导入）

组装台搭出来的网络可以存成**自定义配方**，此后与内置四配方同权：流水线框架下拉里直接选、`NetSpecModel` 用 `custom:<名字>` 引用、导出 JSON 给别人导入。

- 存盘前自动把 decoder 的 `bit_head.msg_len` 对齐 encoder 的消息长（混搭 30↔256bit 那个坑），并 build 校验两侧；校验不过不落盘。
- 落盘在 `<repo>/custom_recipes/<名字>.json`（`WMFLOW_CUSTOM_RECIPES` 可覆盖目录；已进 `.gitignore`，属运行时资产不随仓走）。
- 组装台「💾 存为配方」：**两侧来源可各选**（组装台当前 / 内置框架整段 / 已存配方），所以"混搭 enc + 内置 dec"这种半新半旧的组合也能一条指令落库。
- 组件库「我的配方」货架：载入 enc/dec（会拆回积木段继续拣）、▶ 流水线直跑、导出 `.json`、删除；「导入 JSON」接受完整记录 / `{encoder,decoder}` / `{recipe:{...}}` 三种写法。
- API：`/api/recipe_save | recipe_list | recipe_get | recipe_delete | recipe_export | recipe_import`。
- 口径不变：存的是**结构**，权重仍是随机/训练产出。

## 自定义配方进训练（结构快照 + 权重回放）

训练面板「框架」下拉可直接选 `custom:<名>`：配方决定结构与尺寸/消息长（表单里冲突的尺寸被忽略并记日志），**训练仍从零随机初始化权重**——配方只定结构。

- **开训前梯度自检**：跑一次 `enc→dec` 前向+反向，确认两侧参数都有有限且非全零的梯度（`strength=0` 这类死分支会被直接拦下，不白跑几十轮）。
- **ckpt 绑定结构快照**：`ckpt_epN.pt` 存 `spec_enc/spec_dec` + 权重 + `recipe` 名；回放以快照为准，配方**被删或被改写成别的结构**时旧 ckpt 仍按原结构运行并给出提示。
- **权重回放修正**：此前 `eb.as_module().load_state_dict()` 与随后 `as_module().eval()` 是两个不同实例，权重从未生效却标 `trained`；现在模块只建一次、权重载入同一实例，回归测试用**逐元素比对嵌入图**（不是只比 BER）钉住。
- **口径**：`bit_head` 直出 logits、训练用 `BCEWithLogits`，判决/BER 阈值是 `logit>0`（旧代码误用 `>0.5`，已统一修正，旧 BER 记录不可直接对比）。`lsb_toy` 标 `algorithmic`（确定性算法嵌入），不冒充训练权重。
- API：`/api/train_start` 传 `framework='custom:<名>'`；`/api/run_demo` 传 `ckpt_path`（须在 `runs/` 下）。
## 可视化闭环：改模型 → 训练 → 评测

**打开先选水印框架**（15 个卡片，可按名称/论文检索），选完直接进入该框架的流水线；
想换框架点右上角「⇄ 换框架」。不必从零搭建。之后四个页签是一条闭环，
全部在服务器 GPU 上真跑：

```
启动页选框架 → 流水线              改结构 (积木链)                 训练                    评测
────────────────────────────────────────────────────────────────────────────────────────────────
点卡片即跑一遍        组件库三级目录: 水印名称 → 编码器/解码器/噪声层 → 功能模块   → 训练     → 批量评测
(嵌入/攻击/提取)      「整段载入」自动同步 msg_len/size/模式                  梯度自检    BER/PSNR/SSIM
                      📌 暂存 enc/dec (两侧齐备可直接训练/评测)                ckpt+曲线   + CSV
```

组件库支持按水印名称、论文名、模块名检索；噪声层点「用」会直接设为流水线退化层并跑一遍。
侧边栏只保留「组件库 / 节点编辑」，LLM Prompt、自定义积木、Agent、运行日志收在「更多 ▾」。
**运行日志**记录用户操作、API 参数摘要、服务端异常堆栈和前端 JS 报错，可导出 JSONL，
落盘在服务器的 `~/.wmflow_ui_log.jsonl`。


- **改模型**：节点卡片点开即改（换积木/改参数/插入/删除），通道不符自动插 1×1 adapter；
  结构可随时「💾 存为配方」复用，也可只暂存内存里直接训练（不必先落盘）。
- **训练**：框架下拉现在由后端下发（10 个论文配方 + 我的配方 + 当前暂存结构）；
  开训前做梯度自检，ckpt 里存结构快照，训练中实时看 loss/BER 曲线与逐 epoch 预览图。
- **评测**：`评测` 页签选模型来源（内置/传统算法/我的配方/训练权重/暂存结构）→
  选数据集目录（可逐级浏览，留空用内置合成载体）→ 勾攻击套件（16 个层，含屏摄近似）→
  得到逐层 BER(±std)/PSNR/SSIM/耗时表 + 柱状图 + 首图样本，可导出 CSV。
  评测固定消息与攻击随机流，**同一配置复跑结果一致**，不同模型之间严格可比。
- **数据集**：训练和评测的数据集路径默认填 `/mnt/xsj2023/Datasets`（服务器上不存在时
  自动回退到白名单根目录）；两个页签都提供「图片数量 N」和「取图方式」（随机 N 张 /
  顺序前 N 张）。顺序取图按文件名排序取前 N 张，便于跨实验固定样本对比。
- **官方权重**：各论文的官方 checkpoint 清单见 [`docs/official_weights.md`](docs/official_weights.md)，
  直链部分可用 `bash scripts/fetch_official_weights.sh` 下载。**这些权重与 wmflow
  结构不兼容**，只能做对照实验，不能直接拖进本项目的权重下拉框。

对应 API：`/api/layers`、`/api/defaults`、`/api/ui_log`、`/api/eval_start|eval_status|eval_stop|eval_csv`；
训练接受 `enc_spec/dec_spec`（组装台结构）与 `framework`（内置/`custom:<名>`）两种来源。

## 命令行（服务器批量 / 多机跑）

```bash
python -m wmflow.cli list                       # 框架 / 传统算法 / 攻击层清单
python -m wmflow.cli train --framework stegastamp --dataset /path/DIV2K     --epochs 10 --n 900 --batch 16 --attacks combo,jpeg_approx --gpu 0
python -m wmflow.cli eval  --ckpt runs/stegastamp_1124_101010/ckpt_ep10.pt     --dataset /path/DIV2K --n 32 --layers none,jpeg75,screen_shoot
python -m wmflow.cli eval  --framework algo:dwt_dct_svd --n 16
```

两台训练机（`222.20.98.60` 5×3090 / `222.20.97.93` 4×3090）各起一条即可并行跑
不同配方；WebUI 分别在 `:7860` / `:7861`，本地用 SSH 隧道访问。

## LLM 专用 prompt（找 bug / 调参 / 自动适配闭环）

每个 NetSpec 自带**系统化描述 prompt**：任务+模块目录（含层组成）+积木清单+形状解析表+约束，可直接贴任意大模型 API：

```bash
python prompt_tool.py describe hidden            # 框架系统化描述
python prompt_tool.py debug hidden --problem "BER=0.5 不降" --tb err.txt
python prompt_tool.py tune hidden --metrics '{"ber":0.21,"psnr":28.5}' --goal "BER<0.05 且 PSNR>30"
python prompt_tool.py apply hidden --from-reply reply.txt   # 模型回复→补丁→自动重适配→新 NetSpec JSON
```

- 模型回复格式约定：JSON `{"analysis":..., "patch":[{"id":..., "params":{...}} | {"id":..., "replace_type":...}], "risk":...}`。
- `apply` 闭环：解析→逐项套用→**通道/尺寸自动重适配**→build 兜底校验，非法积木/形状直接拒。
- `prompt_tool.py ask` 可直连 API（OpenAI 兼容），凭据只走 `WMFLOW_LLM_BASE_URL / API_KEY / MODEL` 环境变量，不落代码。
- 节点形态：`NetSpecPrompt` 节点（describe/debug/tune 三模式）可在图上出 prompt。

## 快速开始

```bash
# 1) 依赖：核心只需 numpy/opencv；训练与积木网络另装 torch
python -m pip install -e .              # 或 pip install numpy opencv-python
python -m pip install -e ".[torch]"     # 需要训练 / NetSpec 网络时

# 2) 冒烟：机制 + 干净往返 BER=0（不依赖 demo 图）
python tests/test_smoke.py

# 3) 生成示例载体图（demo/ 是运行时资产、不进仓；幂等，已存在则跳过）
python scripts/make_demo_cover.py

# 4) 跑完整流水线 + 扫参
python run.py workflows/smoke_ablation.json --out out/smoke
python run.py workflows/smoke_ablation.json --set 5.layer=noise --set 6.preset=jpeg75
python run.py workflows/smoke_ablation.json --validate-only

# 5) 一键跑全部 8 套测试（与 CI 同一入口）
bash scripts/test_all.sh

# 6) 可选：WebUI 端到端点测（35 项，需 Playwright + chromium）
python -m pip install playwright && playwright install chromium
python tests/e2e_webui.py
# 特殊环境（缺 libatomic / 自带 chromium）：
#   WMFLOW_CHROME=/path/to/chrome WMFLOW_PW_LIB=/path/to/libdir python tests/e2e_webui.py
# 验证鉴权： WMFLOW_E2E_TOKEN=secret python tests/e2e_webui.py
```

### WebUI 启动与访问控制

```bash
python webui.py --host 0.0.0.0 --port 7860              # 默认不鉴权，仅限本地/SSH 隧道
python webui.py --port 7860 --token <令牌>               # 或设 WMFLOW_WEBUI_TOKEN=<令牌>
# 浏览器打开 http://<服务器IP>:7860/?token=<令牌>
```
- 开启令牌后，`/api/*` 必须带 `X-Wmflow-Token` 头或 `?token=`，否则返回 401（未鉴权时首页只给提示，不加载数据）。
- 训练面板可浏览的根目录用 `WMFLOW_FS_ROOTS` 配置（`:` 分隔，默认 `/home/lpl2025:/data:/mnt:/root`）。

扫参 = 外层 driver 用 `--set` 批量改写节点输入；图本身只描述单次执行（与冻结协议对齐：每张图一份 report.json，含全部种子与逐节点缓存键）。

## 与 scw_research 的关系

`wmflow` 是工程组织层；`scw_research/scw` 的噪声层/物理信道/度量/校正通过 **PYTHONPATH 适配**（import，不复制代码）：
`PYTHONPATH=/path/to/scw_research python run.py ...`。
论文实验口径仍以 scw_research 的冻结协议（E2 预注册）为准。

## 验证状态

- [x] **真实收敛验证（GPU）**：`hidden` × DIV2K 600 张 × 150 epoch，val_ber 从
      0.48 → **0.0028**；批量评测（32 张）干净 BER 0.0031 / PSNR 30.6dB，
      加噪 BER 0.0031。修复点：`residual_out` 小随机初始化替代 ReLU 输出层、
      `trans_block` 走 SDPA、验证集分块前向（详见 HANDOFF 坑 #39–#43）
- [x] **抗攻击训练验证（GPU）**：同样 600 张 × 120 epoch，攻击
      `jpeg_approx+gaussian_noise+blur`，val_ber 0.52 → **0.01**；批量评测
      JPEG95/75/50 = 0.0125/0.0125/0.0156，模糊 0.0115，屏摄 0.0198，
      crop 0.194（未训该攻击）。对照「无攻击训练」的同源权重：JPEG95 BER 0.47。
      修复点：训练侧 JPEG STE 的量纲（0–1 图要 ×255 才能套 0–255 量化表）与
      梯度绕道；`combo` 不再覆盖显式点名的攻击（`tests/test_train_attacks.py`）
- [x] 双服务器部署验证：222.20.98.60（7860）与 222.20.97.93（7861）各起
      WebUI，10 配方 / 5 传统算法 / 16 攻击层接口正常；两台 `test_all.sh` 11/11 通过
- [x] 环境自愈 `scripts/env_numpy1.sh`：torch 2.0.1（NumPy 1.x ABI）撞上
      NumPy 2.x 导致 `torch.from_numpy` 全挂时的隔离修复（不动 conda 环境）
- [x] 14 节点注册与 schema 自省
- [x] 干净往返 BER=0（LSB 玩具模型）
- [x] 输入签名缓存（重跑全命中 / 换 seed 失效）
- [x] 类型检查拦截错线
- [x] 全链路冒烟（嵌入→combo攻击→wechat_lite→提取→BER→报告落盘）
- [x] 积木系统：13 模块目录 / 三配方 enc→dec 前向 128² / 自动插 adapter / 换积木 / LLM 补丁闭环 / debug prompt（tests/test_netspec.py 8 项）
- [x] 自定义配方：组装/混搭存盘 → 消息长自动对齐 → 导出/导入 → 流水线直跑（tests/test_custom_recipes.py 6 组）
- [x] 自定义配方进训练：`custom:<名>` + 梯度自检 + ckpt 结构快照回放 + `logit>0` 口径（tests/test_train_custom.py 8 组）
- [x] 工程化：MIT LICENSE / pyproject 元数据（可选 `torch` extra、CLI 入口、pytest）/ `scripts/test_all.sh` + CI / demo 封面生成脚本
- [x] WebUI 端到端：34 项点测（5 框架 / 攻击层 / 转码 / 组件库 / 逐积木追踪 / 节点编辑 / 存配方 / 自定义直跑 / LLM 三模式 / 训练面板），`tests/e2e_webui.py`（可选，需 Playwright）
- [x] 访问控制与工程：`--token` / `WMFLOW_WEBUI_TOKEN` 的 `/api/*` 鉴权、`WMFLOW_FS_ROOTS` 可配、CI e2e 合并门禁（带 token 鉴权路径）
- [x] 工程收口补漏：ckpt 加载 `weights_only=True`（信任边界）、`webui_index.html` 移入包内（Wheel 安装后首页可用）
- [x] 多 run 对比：训练指标落盘 `runs/<run>/history.json`、`/api/runs_list` 跨 run 汇总（旧 run 自动降级）、训练页叠加 loss/BER 曲线 + 指标对比表
- [x] 配方库扩到 10 个经典论文（hidden / rivagan / cin / stegastamp / udh / mbrs / pimog / sepmark / videoseal / trustmark），逐个 build + 前向 + 反传 + 梯度非零（`tests/test_recipes_zoo.py`）
- [x] 传统算法基线 5 个（LSB / DCT-QIM / DCT-SS / DWT-DCT-SVD / DFT 模板），干净往返 BER=0，抗 JPEG 档位与定位相符（`tests/test_classic.py`）
- [x] 批量评测引擎：模型×数据集×16 个攻击层 → 逐层 BER/PSNR/SSIM，后台任务 + 进度 + CSV，同配置可复现（`tests/test_evaluate.py`）
- [x] 组装台结构直接训练（`enc_spec/dec_spec` → ckpt 结构快照 → 评测回放），不必先存配方
- [x] 修 JPEG 攻击层通道错位（原先 `[:, :, ::-1]` 把 R/B 写反，PSNR/BER 类指标看不出来；已加通道均值回归断言）
