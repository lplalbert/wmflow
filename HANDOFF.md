# wmflow 交接简报（2026-11-23，供新会话接手）

> 一句话定位：**水印嵌入/攻击/提取/评测的节点图工作流引擎**——ComfyUI 工作流模式的
> clean-room 化（借模式不抄码，避 GPL-3.0），支持搭积木式网络组装、服务器训练、LLM 辅助调参。
> 设计依据：论文调研仓 `ComfyUI工作流模式调研_水印节点化设计_20261123.md`。

## 1. 资产地图

| 东西 | 位置 |
|---|---|
| 代码仓（远端） | `github.com/lplalbert/wmflow`（Public，main） |
| 服务器 A（8-GPU 机, 5×3090 可见） | `ssh lpl2025@222.20.98.60`，副本 `/home/lpl2025/lpl/wmflow`，python `/data/miniconda_dir/envs/lpl/bin/python` |
| 服务器 B（4-GPU 机, 4×3090） | `ssh lpl2025@222.20.97.93`，副本 `/home/lpl2025/lpl/wmflow`，python `~/miniconda3/envs/wm/bin/python`（`wmar` 环境 torch 2.4 也可用） |
| 本地镜像 | `c:/Users/24976/Desktop/code/wmflow` |
| webui 服务 | A: `http://222.20.98.60:7860`；B: `http://222.20.97.93:7861`（均无鉴权，**勿映射公网**） |
| 训练产出 | 仓库下 `runs/<框架>_<时间戳>/ckpt_epN.pt` |
| 服务器数据集 | `/home/lpl2025/lpl/Datasets/`（DIV2K 900 图、document_ds 30000 图） |
| 流水账 | 论文调研仓 `handoff/status.md`（wmflow 各条目，最新在下） |

## 2. 架构速览（文件地图）

```
wmflow/
  engine.py        # clean-room 执行器: API 格式 JSON 图/拓扑+环检测/类型检查/
                   # 输入签名缓存(张量走 bytes 摘要)/种子记账/report.json
  node.py          # 节点契约 (INPUT_TYPES/RETURN_TYPES + VALIDATE_INPUTS/fingerprint)
  registry.py      # NODE_CLASS_MAPPINGS + /object_info 式自省
  types.py         # IMAGE/MESSAGE/WM_MODEL/TENSOR/METRICS... + Message/WMModel
  modules.py       # 13 个模块级积木 (conv/res/se/dense/down/up/msg_map/concat/
                   # residual_add/bit_head/adapter1x1...)——层不外露只显示层组成串
  netspec.py       # NetSpec: 搭积木 JSON/自动适配(通道继承/插 adapter/参数注入)/
                   # LLM prompt 渲染/apply_patch 补丁闭环/forward_trace 逐块追踪
  components.py    # 自动切段器(积木段=组件) + 组装器(悬空引用回落上一块)
  custom_recipes.py # 自定义配方库: 组装/混搭结果存 JSON (dec msg_len 自动对齐 + build
                   # 校验 + 原子写) / 列表 / 导出导入 / pair() 给流水线·训练用
  recipes.py       # hidden/stegastamp/mbrs/videoseal 四配方 (模块级结构对照口径,
                   # 训练侧攻击记 train_note 不进推理积木)
  llm.py           # debug/tune prompt + 模型回复 JSON 补丁解析 + 可选 API 钩子
                   # (凭据只走 WMFLOW_LLM_BASE_URL/API_KEY/MODEL 环境变量)
  train.py         # 训练环: 支持 framework='custom:<名>' (尺寸由配方锁定) + 训练前梯度自检;
                   # 可微攻击(gaussian_noise/blur/jpeg_approx(DCT+STE)/
                   # crop_resize/dropout/combo) + BCE/MSE 加权 + epoch BER + ckpt
  nodes_core.py / nodes_models.py / nodes_netspec.py   # 14 个图节点
  webui.py         # 零依赖 http.server 的 web 服务 (21 个 /api/*, 可选 token 鉴权)
wmflow/webui_index.html  # 单页前端 (在包内, Wheel 安装也随包走): 节点图画布
                   # (SVG 贝塞尔连线/类型彩色端口/节点内嵌图像·比特格·热图·指标
                   # 预览) 四视图: 流水线/积木链(组件库+组装台+我的配方)/训练 +
                   # 通用对话框(存配方/导出/导入)
prompt_tool.py     # LLM prompt CLI (describe/debug/tune/apply/ask)
scripts/webui.sh   # 服务管理 (pidfile /tmp/wmflow_webui.pid, 避 pkill 自匹配)
scripts/make_demo_cover.py  # 生成 demo/cover.png (demo/ 不进仓, 让快速开始开箱即跑)
scripts/test_all.sh         # 8 套测试一键跑 (与 CI 同一入口)
tests/             # test_smoke(6)/test_netspec(9)/test_components(6)/
                   # test_custom_recipes(12)/test_train_custom(8)/
                   # test_train_val(2)/test_webui_auth(1)/test_runs_list(1) 八套
                   # e2e_webui.py: WebUI 端到端 35 项 (可选, 需 Playwright)
workflows/         # 示例图 JSON
custom_recipes/    # 运行时资产: 自定义配方 JSON (gitignore, 不随仓走)
```

## 3. 已完成（按时间序）

1. **ComfyUI 调研** → 设计文档（工作区根，含 15 条可借鉴清单、GPL 红线、
   "层→模块→网络"粒度约定、LLM prompt 设计、训练不进图裁决）。
2. **P0 引擎**：14 节点 + 执行器 + 双端冒烟全过。
3. **P1-1 积木系统**：13 积木 + NetSpec（自动适配）+ 四经典框架配方 + LLM prompt
   三模式 + 补丁闭环。
4. **webui v1→v2**：网页工作台，ComfyUI 式节点图，输入输出直视（图像 PNG/比特格
   错位标红/特征图热图/指标 KV），上传载体图，服务器 GPU 真跑。
5. **训练能力**：训练面板（服务器路径浏览含递归计数/图片数量/尺寸/噪声多选/
   epochs·batch·lr·strength·损失权重），后台训练+进度+loss/BER 表+逐 epoch 预览+
   ckpt 一键回灌流水线。**服务器 GPU 实测通过**（DIV2K×stegastamp×RTX 3090）。
6. **组件库+组装台**：按框架分组的积木段货架（每框架 enc 7 段/dec 3 段 +
   13 自由单积木），拣段→排序→构建校验→追踪→作 enc/dec 跑流水线；跨框架混段
   实测通过（hidden.fusion + videoseal.res + hidden.out）。
7. **自定义配方**：组装/混搭结果存盘 → 流水线/节点按名直用 → 导出/导入 JSON。
   存盘前 dec bit_head msg_len 自动对齐 enc 并 build 校验（不过不落盘），原子写
   `custom_recipes/<名>.json`（gitignore）；两侧来源可各选（组装台当前 / 内置整段 /
   已存配方），故"混搭 enc + 内置 dec"也能一条指令落库。组件库「我的配方」货架可
   载入 enc/dec（拆回积木段续改）/ ▶流水线 / 导出 / 删除 / 导入 JSON。
8. **自定义配方进训练**（最新）：训练面板框架下拉可选 `custom:<名>`，配方的 size/msg_len
   锁定（表单冲突尺寸被忽略并记日志）；开训前跑一次 enc→dec 前向+反向做**梯度自检**
   （含"全零梯度"判定）；ckpt 存结构快照 + `recipe` 字段。流水线选 ckpt 后按快照渲染，
   配方被删/被覆盖仍可回放（有提示）；顺带修了"权重从未真正载入却标 trained"的老 bug，
   以及 BER 判决阈值 `logit>0.5` 的错误口径（应为 `logit>0`）。
9. **工程化收口**（本轮）：补齐 MIT LICENSE、pyproject 元数据（可选 `torch` extra /
   CLI 入口 / pytest 配置）、`scripts/make_demo_cover.py`（demo/ 不进仓，一键生成示例
   封面让快速开始可跑）、`scripts/test_all.sh` + GitHub Actions CI。同时修了一批缺陷：
   冒烟测试把 LSB 强攻击下的 BER 错卡在 `<=0.5`、NetSpec 节点漏 `videoseal`、
   ckpt 路径裸前缀校验可被 `/runs_evil` 绕过、`modules.py` 的 `if False` 残留。
10. **WebUI 端到端点测**（本轮）：`tests/e2e_webui.py` 用 Playwright 真开页面点测 34 项
   （5 框架 / 攻击层 / 转码 / 组件库 / 逐积木追踪 / 节点编辑 / 存配方 / 自定义直跑 /
   LLM 三模式 / 训练面板），并修了 4 个前端 bug：组件库 `for...of` 逗号表达式导致整块
   空白、清空组装台后 `drawBlocks` 读 null、节点编辑非法 JSON 未捕获、无结构时 genPrompt
   发 null 给后端 500；顺手补了 `/favicon.ico` 204。
11. **访问控制与工程收口（P0，本轮）**：`webui.py` 新增 `--token` / `WMFLOW_WEBUI_TOKEN`，
   `/api/*` 校验 `X-Wmflow-Token` 或 `?token=`（空=不鉴权），首页在未授权时只给提示不加载
   数据；`FS_ROOTS` 改由 `WMFLOW_FS_ROOTS` 配置；前端 `api()` 自动带 token，并修了
   `fsScan` 在无可用根目录时把 `undefined` 再喂给自身的递归问题。CI 增加可选 `e2e` job
   （`continue-on-error`），e2e 支持 `WMFLOW_E2E_TOKEN` 并断言无 token 返回 401。
12. **验证集划分 + 训练曲线（本轮）**：训练前按 `val_ratio`（默认 0.1，`n<10` 或 `0`
   时不划分、epoch 末按全量评估并注明）做确定性划分（seed+1 派生，可复现）；epoch 末
   BER 改在验证集上算（判决口径仍是 `logit>0`），history 新增 `val_ber`/`val_n`（`ber`
   字段保留兼容、同值）。训练面板加 `val_ratio` 输入；loss/BER 卡上方加 SVG 双轴曲线
   （loss 按 max 归一、BER 右轴 0..1，旧记录 `??ber` 回落），随轮询增量重绘。
13. **P0 修复（本轮，三端统一后 Codex 评审暴露）**：① `/?token=...` 首页 404 修复
    （`do_GET` 先剥 query 再匹配路径）；② 验证前 `enc.eval()/dec.eval()`（含 BatchNorm
    的网络验证前向不得更新 running stats），验证用**固定消息 + 固定攻击随机流**
    （seed+999 派生，跨 epoch 可比），评完切回 `train()`；③ 无独立验证集（`n<10` 或
    `val_ratio=0`）时指标记 `train_ber` 而非 `val_ber`（避免拿训练集指标选模），
    history 补 `train_n`/`val_n`；④ `FS_ROOTS` 白名单同样约束「启动训练」的
    `dataset_path`（此前只挡目录浏览，可绕过读任意目录）；`val_ratio` 限定 `[0,1)`；
    ⑤ `load_dataset` 跳过坏图后同步过滤 `files`，保证图与文件名一一对应。
    新增回归测试 `tests/test_webui_auth.py`、`tests/test_train_val.py`。
14. **工程收口补漏（本轮）**：① ckpt 加载统一 `torch.load(..., weights_only=True)`
    （webui 回放与测试同口径），ckpt 只含基本类型+张量，防恶意 pickle 注入
    （信任边界收敛）；② `webui_index.html` 移入 `wmflow/` 包内并声明
    package-data，`webui.py` 用包内路径 + `importlib.resources` 兜底解析，
    Wheel 安装后首页不再丢资源；③ CI e2e 去掉 `continue-on-error` 改为合并
    门禁，并设 `WMFLOW_E2E_TOKEN` 让 token 鉴权路径（`/?token=` 首页、401）
    进 CI，token 首页 404 这类回归不再被掩盖。
15. **多 run 对比（本轮）**：① 训练每个 epoch 末把元信息 + 逐 epoch 指标原子写入
    `run_dir/history.json`（tmp+replace，finished 标记），结束再写一次定稿；
    ② 新增 `/api/runs_list`：扫描 `runs/` 汇总各 run（新 run 带完整曲线数组；
    旧 run 无 history.json 时从最新 ckpt 抠框架/尺寸/epoch 摘要，weights_only +
    按 (路径,mtime) 进程内缓存，只出摘要不出曲线）；③ 训练页新增「run 对比」卡片：
    多选 run → 叠加 loss/BER 曲线（颜色区分，loss 细线按全局最大归一、BER 粗线右轴
    0..1）+ 指标对比表（final_ber 标注 val/train），旧 run 灰置；训练从运行→结束
    瞬间自动刷新列表。新测试 `tests/test_runs_list.py`，e2e 增 1 项（35 项）。

16. **配方库扩到 10 个 + 传统算法基线（本轮）**：`recipes.py` 新增 rivagan / cin / udh /
    pimog / sepmark / trustmark（连同 hidden/stegastamp/mbrs/videoseal 共 10 个），
    每个都能 build + 前向 + 反传且两侧梯度非零；新增 `classic.py` 五个非学习算法
    （lsb / dct_qim / dct_ss / dwt_dct_svd / dft_template），统一盲提取 encode/decode，
    走同一套流水线/评测。新增 `model_zoo.py` 统一"模型来源解析"（ckpt 快照 > 混搭 spec >
    配方 > 传统算法），webui 与评测共用一份优先级。
17. **评测闭环（本轮）**：`evaluate.py` 批量评测引擎（模型 × 数据集 × 16 个攻击层 →
    逐层 BER/±std/PSNR/SSIM/耗时 + 首图样本 + CSV），后台线程 + 进度 + 固定消息/固定
    攻击随机流（同配置可复现）；`nodes_core` 攻击层从 5 个扩到 16 个（jpeg50/75/95、
    crop、resize、rotate、brightness、gamma、median、moire、screen_shoot 屏摄近似）；
    `train.py` 可微攻击同步增加 resize/brightness/moire/screen_shoot。
18. **UI 闭环 + 结构直训（本轮）**：前端新增「评测」页签（模型来源/数据集浏览/攻击套件
    预设/结果表+柱状图+CSV）；框架下拉改为后端下发（10 配方 + 5 传统算法 + 我的配方）；
    积木链页新增「📌 暂存 enc/dec」→「用暂存结构训练 / 评测」，训练与评测都可直接用
    内存里的结构（不必先存配方），ckpt 照旧存结构快照。新增 `wmflow/cli.py`
    （`python -m wmflow.cli list|train|eval`）供两台服务器各起一条并行跑。

## 4. 操作手册

```bash
# 服务 (服务器上)
cd /home/lpl2025/lpl/wmflow
bash scripts/webui.sh start|stop|restart|status 7860
# 解释器自动挑 (WMFLOW_PY 优先 → /data/miniconda_dir/envs/lpl/bin/python → 系统
# python3); 系统 python3 没 numpy, 显式 WMFLOW_PY 仍可强制
# token 自动沿用 ~/.wmflow_webui_token (没有就生成一个), 重启不换 → 书签一直有效;
# 启动日志会打出带 token 的完整链接。

# 环境自愈 (torch 编译于 NumPy 1.x 而环境是 NumPy 2.x → "Numpy is not available")
bash scripts/env_numpy1.sh --check   # 只检测
bash scripts/env_numpy1.sh           # 检测 + 装隔离 numpy<2 到 ~/.wmflow_numpy1
# test_all.sh / webui.sh 已自动 source 它, 一般不用手动跑。
# 某台机器要放别处: WMFLOW_NUMPY1_DIR=/mnt/lpl/.wmdeps

# WebUI 鉴权 (可选): 开启后 /api/* 需 ?token= 或 X-Wmflow-Token
WMFLOW_WEBUI_TOKEN=secret bash scripts/webui.sh start 7860
# 浏览器: http://<IP>:7860/?token=secret
# 训练数据集可浏览根目录 (冒号分隔): WMFLOW_FS_ROOTS=/data:/mnt:/root

# 部署流 (改完代码)
# 本地: git add -A && git commit && git push origin main
# 服务器: git fetch origin && git merge --ff-only origin/main
#         bash scripts/webui.sh restart 7860   # fetch 与 merge 分开跑!
# 或直推工作树 (服务器网络不好时): bash scripts/sync_two_servers.sh [test|webui]

# 测试
python tests/test_smoke.py && python tests/test_netspec.py && python tests/test_components.py && python tests/test_custom_recipes.py && python tests/test_train_custom.py && python tests/test_train_val.py && python tests/test_webui_auth.py
# 或直接: bash scripts/test_all.sh
```

- 自定义配方用法：组装台搭好 →「💾 存为配方」（两侧来源可各选）→ 流水线「框架」下拉
  的「我的配方」组里直接选 → ▶ 运行；组件库「我的配方」可导出 `.json` / 导入。
  节点内引用写 `framework="custom:<配方名>"`。配方目录 `custom_recipes/` 不进 git。

- **服务器 git 已配 HTTPS fetch + SSH push**（deploy key
  `~/.ssh/id_ed25519_github_wmflow`）——SSH fetch 会挂起，勿改回。
- 训练用法：webui「训练」页签选数据集目录（可逐级浏览）→ 勾噪声层 → 参数 →
  开始训练；ckpt 自动落 runs/，训练完点「在流水线中使用」。
- LLM 闭环：右栏生成 prompt → 贴给任意大模型 → 回复贴回「贴回复·套补丁」。

## 5. 已知坑（合集，改代码前先看）

1. **NetSpec 补丁回显双源**：`__init__` 里 modules 与 spec 必须同源（deepcopy 后取），
   否则补丁改了不回显——已有回归断言守着。
2. **`type("M",(),{...})()` 类字典挂函数 = 绑定方法吃 self**——临时对象传 callable
   用实例属性。
3. **pkill/pgrep 自匹配**会杀掉 ssh 会话/自己——用 pidfile（scripts/webui.sh）或
   `pgrep -x` 精确名。
4. **git fetch 与 merge 同条 ssh 命令竞态**（merge 先报"已最新"）——分开跑。
5. **DIV2K 类两级目录**要递归扫图（load/scan 已做递归回退）。
6. **跨框架混搭消息长不齐**（30↔256bit）：dec bit_head 自动对齐 enc + BER 短边
   防御比较，缺一 numpy 广播就炸。
7. **residual_add 形状**取 cover 形（x+cover 广播）；切段后其跨段 from 悬空 →
   组装器"回落上一块"语义。
8. **中文文件写入**一律 Write 工具或 Python `open(encoding='utf-8')` + 事后数 `?`
   核验，勿走 shell 管道（GBK 坑）。
9. Windows GBK 控制台打不出 `²` 等字符会炸 print——测试文案用 ASCII。
10. webui **无鉴权**，别把 7860 映射公网；要公网先加 token。
11. **POST 体编码**：浏览器发 UTF-8，但 Windows 下 curl/PowerShell 手搓请求可能是 GBK
    ——`do_POST` 先 UTF-8 解、失败再按 gb18030 兜一次，否则中文配方名/备注直接 400。
    自己写压测脚本时也别用 `ConvertTo-Json` 默认编码直接当 body，要转 UTF-8 字节。
12. **自定义配方是运行时资产**：`custom_recipes/` 已 gitignore，服务器上攒的配方不会
    随 push 走；要跨端搬用「导出 JSON」，别指望 git。
13. **噪声层输出必须 C 连续**：通道翻转 `arr[:, :, ::-1]` 是负 stride 视图，直接
    `torch.from_numpy` 必报 "At least one stride ... is negative"。`_jpg` 已
    ascontiguousarray 修掉（单独 layer=jpeg 曾必崩，combo 因 np.clip 落了新数组才没
    暴露）；webui/nodes_netspec 入口也统一兜底，新增层（含 scw 物理层）照此办理。
    test_smoke 里有 5 层连续性断言守着。
14. **服务器 git fetch 偶发 `GnuTLS recv error (-110)`**（HTTPS，网络抖动）：重试即通；
    但重试失败时 `merge` 会误报"已经是最新的"——先 `git rev-parse origin/main` 核对 sha
    再 merge。
15. **`encodeURIComponent` 不编码单引号**：`onclick="f('${encodeURIComponent(p)}')"` 仍能被
    文件名 `x');alert(1);//` 逃逸；凡把**外部字符串**（目录名/路径/用户标题）塞进
    innerHTML 或内联事件，一律用 `textContent` + `addEventListener` 闭包，别拼串。
    配方名因为过了 slugify（只剩 `\w` 与中文）才幸免。
16. **前端异步竞态会写回旧 spec**：构建/补丁请求在途时改台子，旧响应回来会覆盖缓存，
    接着被存成配方。做法：台子状态计数器 `benchVer` + 缓存标记 `benchSideVer`，
    响应后比对版本/段快照/参数三元组，丢弃过期结果；存盘前再核对一次版本。
17. **BER 判决边界是 logit>0，不是 >0.5**：`bit_head` 是 `Linear` 直出 logits，训练用
    `BCEWithLogits`，所以判决阈值是 0。曾一律用 `>0.5`（等价于把 logit 当概率），
    导致 BER 系统性偏高/失真。已统一改 `logit > 0`（train/webui/nodes_netspec），
    改动后 BER 数值与旧记录不可直接对比。`nodes_models` 里 `sigmoid>0.5` 等价写法保留。
18. **ckpt 必须绑结构快照，且回放要用同一实例**：训练出的 ckpt 存 `spec_enc/spec_dec`
    （结构快照）+ 权重，回放时**以快照为准**，配方被删/被覆盖也能按原结构跑（并提示）。
    另一个坑：`eb.as_module().load_state_dict(...)` 后再 `eb.as_module().eval()` 是
    **两个不同实例**，权重从未生效却标 trained=True——模块只建一次、权重载入同一实例。
    现在 `_resolve_demo_model()` 统一做这件事，测试用**逐元素比对嵌入图**抓这类回归
    （只比 BER 抓不住）。
19. **训练前必须做梯度自检**：自定义/混搭结构可能出现某侧是死分支（如 `strength=0`
    时 encoder 输出被完全丢弃 → 梯度全 0）。只查 `None`/`inf` 会漏，必须查"全零梯度"，
    否则白训数十轮才发现。
20. **ckpt 路径校验要带分隔符**：裸 `real.startswith(runs_root)` 会把 `/runs_evil`
    当成 `/runs` 的子路径。正确写法 `real == root or real.startswith(root + os.sep)`。
21. **demo/ 不进仓**：示例封面靠 `python scripts/make_demo_cover.py` 生成（幂等）；
    README「快速开始」里先跑它再 `run.py`，否则 `smoke_ablation.json` 找不到封面。
22. **`for...of` 别用逗号表达式**：`for (const part of ('encoder','decoder'))` 实际是字符串
    `'decoder'` 逐字符遍历 → `g['d']` undefined → 组件库整体渲染抛错，整块空白。
    必须写数组 `['encoder','decoder']`（e2e 抓到的首个阻断 bug）。
23. **drawBlocks 要判空 blocksSpec**：点「清空组装台」会把 blocksSpec 置 null，紧接着
    `drawBlocks({})` 读 `blocksSpec.input` 会 pageerror。入口先判空并清画布。
24. **前端 JSON.parse 一律 try/catch**：节点编辑参数框、LLM 指标框直接 parse 非法输入
    会抛未捕获异常，状态栏不更新。先解析失败就显示可读错误。
25. **genPrompt 的 spec 可能为 null**：`lsb_toy` 没有 NetSpec、自定义配方未载入、组装台
    空时，别把 null 丢给 `/api/prompt`（后端 KeyError→500，前端显示 undefined）。
    先探测并给「请先构建网络/选内置框架」的提示。
26. **token 鉴权默认关闭**：`TOKEN` 为空即不鉴权（保持本地/SSH 隧道体验）；一旦设置
    `WMFLOW_WEBUI_TOKEN`，`/api/*` 必须带 `X-Wmflow-Token` 或 `?token=`，否则 401。
    前端从 `?token=` 读入并存 sessionStorage，`api()` 自动带头——否则刷新页面仍能用。
27. **`FS_ROOTS` 可能为空**：`WMFLOW_FS_ROOTS` 指向的目录都不存在时，`op_fs` 返回空
    `roots: []`。前端必须判 `r.roots.length`，否则会把 `undefined` 当路径递归调用
    `fsScan`（已修）。
28. **`do_GET` 匹配路径前要先剥 `?query`**：`self.path in ("/", ...)` 在访问
    `/?token=xxx` 时 path 是 `/?token=xxx`，会落到 404——token 鉴权下文档/e2e 的
    `/?token=` 入口会打不开。先 `path = self.path.split("?",1)[0]` 再匹配。
29. **验证必须 eval() 且固定随机流**：训练默认 `train()`，含 BatchNorm 的模型若直接在
    训练态跑验证，会更新 running stats；且验证消息/攻击若每轮随机，`val_ber` 跨 epoch
    不可比。做法：验证前 `enc.eval()/dec.eval()` + 固定 `val_bits` + 每次用固定种子
    重建攻击 rng，评完切回 `train()`。无独立验证集时记 `train_ber`，别混作 `val_ber`。
30. **`FS_ROOTS` 要同时挡住「启动训练」**：只在校验目录浏览时用白名单不够，
    `op_train_start` 的 `dataset_path` 也要做同样的 realpath 前缀校验，否则可绕过白名单
    让服务器读任意目录。
31. **ckpt 加载必须 `weights_only=True`**：runs/ 目录可被写时就要把 ckpt 当不可信
    输入，`torch.load` 默认 pickle 反序列化可执行任意代码。ckpt 格式是「基本类型+
    张量」，weights_only=True 够用（`test_train_custom` 即回归断言）。
32. **`webui_index.html` 在 `wmflow/` 包内**：前端单文件已从仓库根移入包内
    （pyproject package-data 声明），`webui.py` 统一经 `read_index_html()` 读取——
    勿在仓库根重建同名文件或把路径硬编码回根目录，否则 Wheel 安装后首页 500。
33. **JPEG 编解码不要再翻通道**：`cv2.imencode` 不认颜色语义，入参数组的通道 0/1/2
    原样编码、`imdecode` 原样返回；曾经在解码后写 `out[:, :, ::-1]` 把 R/B 对调
    （整图偏色，而 PSNR/BER 这类指标完全看不出来）。回归断言用**通道均值**：
    `tests/test_classic.py::test_jpeg_layer_keeps_channels`。新增攻击层照此办理。
34. **模型尺寸以结构为准，不是表单**：`RECIPES[fw]()` 自带固定尺寸（128），表单里的
    `size` 只用于传统算法/无结构场景；`model_zoo.resolve()` 统一用
    `enc.inputs["image"][1]` 覆盖表单值，否则会出现"按 64 造载体、按 128 建网"，
    concat 直接因尺寸不齐崩掉。
35. **评测与训练一样要固定随机流**：消息按 `seed+i`、攻击按 `seed+1000+i` 生成，
    并**禁止**在评测里复用训练的 rng；否则同一模型两次评测 BER 不可比，
    "多模型对比表"就失去意义。
36. **run 指标只随 `history.json` 走，旧 run 自动降级**：训练指标按 run 落盘
    `runs/<run>/history.json`（原子写 tmp+replace，别直接 open('w') 防读方拿到
    半截文件）；`/api/runs_list` 对没有该文件的旧 run 只从最新 ckpt 抠摘要
    （weights_only + 缓存），前端灰置且不出曲线——新增对比类功能时保持这个
    降级约定，别假设所有 run 都有曲线数据。
37. **服务器上 torch 与 NumPy 大版本必须配对**：`222.20.97.93` 的 `wm` 环境是
    `torch 2.0.1+cu118`（编译于 NumPy 1.x）+ `numpy 2.2.6`，于是
    `torch.from_numpy` / `tensor.numpy()` 抛 `RuntimeError: Numpy is not available`。
    症状极有欺骗性：**纯 cv2/numpy 的测试全过**（classic、攻击层），凡是走
    torch↔numpy 的（训练、评测、model_zoo 编解码、custom_recipes 的 run_demo）全挂，
    而 `import torch` / `import numpy` 都正常，光看版本号或 import 成功判断不出来。
    判定要用**真互操作**：`python -c "import numpy as np,torch;torch.from_numpy(np.zeros(2,dtype='float32'))"`。
    修法见 `scripts/env_numpy1.sh`（装隔离 numpy<2 前置 PYTHONPATH，不动别人 conda 环境）；
    `scripts/test_all.sh` 与 `scripts/webui.sh` 已自动 source。
    另注意 cv2 4.13 声明 `numpy>=2`，但实测在 1.26 下 imencode/imdecode/cvtColor/resize 全正常。
38. **服务器上可能残留上一版 webui 占着端口**：`scripts/webui.sh start` 只看
    `$HOME/.wmflow_webui.pid`，pidfile 里没有但端口被 squat 时，新进程会静默启动失败
    （bind 报错进 log）。重启前先 `curl 127.0.0.1:<port>/api/modules` 看是否已有服务，
    再决定是 kill 旧 pid 还是换端口。
39. **编码器输出层绝不能用 `conv_block`（ReLU）收尾** —— 这是"训练怎么都不收敛"的头号元凶。
    `conv_block` = Conv→BN→ReLU，输出恒非负且被 BN 归一化，初始残差均值≈0.5，
    叠到载体上就是**全图 +0.5 提亮并大量 clamp 到 1.0**（实测 PSNR 9.9dB），消息被
    冲干净；ReLU 在零点梯度为 0，残差越小越学不动。症状是 **loss_img 一路降到 0.003
    看着挺美，loss_msg 死钉在 ln2≈0.693、BER 恒等于 0.5**，跑多少轮都一样。
    正确积木是 `residual_out`（Conv3x3，无 BN、无激活、小随机初始化）。
40. **`residual_out` 的 `init_std` 不能设 0**：残差恒为 0 时第 0 步解码器看到的是
    "没水印"的干净图，BCE 会把它推到"输出常数 0.5"，此后 dL_msg/d(残差)≈0，编码器
    收不到消息梯度、只剩 loss_img 把残差往 0 压 → 解码器更没信号，**死锁**，300 步连
    8 张图都过拟合不了。`init_std=0.02`（残差 RMS≈0.02、PSNR≈34dB）开局就有真实
    信号，两侧才能一起往上走。对照实验（8 图 32²，随机消息）：`init_std=0` 1200 步
    BER 仍 0.47；`0.02` 1200 步降到 0.22 且还在降。
41. **验证集必须分块前向**：epoch 末 `enc(val_t)` 整批过网络，128² 全分辨率注意力 +
    60 张一批 = 十几 GB，直接 CUDA OOM（且 OOM 发生在"第 1 个 epoch 结束"，看起来
    像"刚开训就炸"）。已按训练 batch 大小切块，攻击随机流按块号派生保持可复现。
42. **`nn.MultiheadAttention` 在特征图上显存是 O(N²)**：`trans_block` 作用在 64×64
    特征图 = 4096 token，注意力矩阵 4096²×4 头×batch，bs=16 就要 4GB+。已改走
    `F.scaled_dot_product_attention`（torch≥2.0 会选 memory-efficient 后端，不显式
    落地 N×N），**参数仍存在 `self.attn` 里所以 state_dict 键名不变、老 ckpt 照样 load**。
43. **大图数据集读取可能几分钟没有日志**：DIV2K 单张 2K PNG 解码 ~0.22s，600 张就是
    ~2.2 分钟，期间日志一片空白，容易被误判为卡死。`load_dataset` 已加 `progress`
    回调（每 10% 报一次），`/api/train_status` 能看到。
44. **训练侧 `jpeg_approx` 的量纲错误是"抗攻击训练训不动"的真凶**：标准 JPEG 量化表
    是 0–255 像素域的 DCT 系数量级，本框架图像是 0–1 浮点。直接 `coef/qtab` 后
    `round`，DC 系数(~4)/16 → 0，**整幅图被量化成全黑**（实测输出 std=0），
    解码器梯度从 5.5e-2 掉到 5.0e-3，BER 永远 0.5。必须 `xb*255 → DCT → 量化 →
    IDCT → /255`；STE 的 backward 要绕开量化 (`out_q + (out_f - out_f.detach())`)。
    实测修复后：120 epoch 带攻击训练 val_ber 0.52→0.01，真实 JPEG50 BER 0.0156。
    回归断言在 `tests/test_train_attacks.py`（输出非全黑、失真随质量单调、梯度比例）。
45. **`combo` 不能覆盖显式点名的攻击**：旧代码 `if "combo": picked = random.sample(...)`
    直接把 `attacks=["jpeg_approx","combo"]` 里的 jpeg_approx 丢掉了。现在固定攻击
    先入列，combo 再从**温和攻击池**补 1–2 种；`dropout/crop_resize` 的重 STE 梯度
    会把编码器推向放大残差（实测 img loss 冲到 0.28 / PSNR 5.7dB 而 BER 仍 0.5），
    要用就显式点名。
46. **「整段载入」必须同步组装台的模式/消息长/尺寸**：组件段自带固定 msg_len 与 size，
    若沿用表单里的旧值（例如先把 mode 切成 decoder 再点 encoder 整段载入），
    组装出来的网络会出现维度错配，前端表现为 `permute(sparse_coo): input.dim()=1
    is not equal to len(dims)=3` 一类怪错。`loadWhole()` 现在从 `FRAMEWORKS[fw]`
    取 `msg_len/size` 并强制设置 `benchMode`，已用 Playwright 实测（故意先切错模式
    再点整段载入，构建通过）。
47. **启动页不要等组件库**：`/api/components` 会 build 10 张网，耗时数秒；首屏
    `init()` 只 `await refreshCustom()` 就 `openStart()`，组件库在后台加载完再渲染。
    否则用户打开页面先看到几秒空白。
48. **官方权重与 wmflow 权重是两回事**：10 个框架的官方 checkpoint 清单在
    `docs/official_weights.md`，其中 VideoSeal/TrustMark 是 MIT，UDH/SepMark 仅学术用途；
    RivaGAN/HiDDeN 官方仓库没有直接可用的权重。wmflow 的「权重」下拉只列 `runs/`
    下本项目自己训的 ckpt，结构快照不匹配就拒载，别拿官方权重往里塞。
49. **全景模式必须收起「单侧编辑」控件**：选框架后默认进全景（enc+噪声+dec 一张图），
    组装台本来就是空的；若控制栏仍露出「🔧 构建校验 / 逐积木追踪 / 暂存」等按钮，
    用户点了必报「构建失败: 组装台是空的」，日志里表现为「载入整套→整体链路→
    assemble segments=[]→构建失败」的死循环（非后端故障，后端 error=0）。
    修法：`#ctrl-blocks` 里单侧控件加 `.bench-only`，`showPanorama()` 成功给
    `body` 加 `.pano-mode`（CSS 隐藏 `.bench-only` 与 `#benchStrip`），
    `backToBench()` / 换框架时移除；点全景节点进编辑仍可用。回归见
    `test_panorama.py::test_pano_mode_ui_wiring`，两台服务器 Playwright 实测 PASS。
50. **全景图的扇形乱线**：`NetSpec` 里多数模块的 `from=None` 表示「接上一模块」，
    但 `drawPanorama` 旧代码把它当 `['image']`，于是每个模块都从 cover 拉一条线，
    满屏扇形。修：`from` 缺省改接前驱 `prev.src`；布局改蛇形两行（编码上排/解码下排），
    `crossLane` 折返线走右侧竖直通道，加 `.lane` 泳道分区。回归见 #49 同一测试。
51. **连点重接口像「卡死」**：`run_demo`/`panorama` 每次都建 10 张网，连点 5 次就
    五个请求并发打满 CPU，前端无超时无锁一直转圈。修：`api(path,body,timeoutMs)`
    加 AbortController 超时；`runDemo` 加 `demoBusy` 锁 + 按钮禁用 + 耗时显示；
    `showPanorama` 加 `panoBusy`/`panoPending` 合并连点。
52. **目录浏览器「扫描点不动」有两因**：① A 机根本没有 `/mnt/xsj2023/Datasets`
    （那是 B 机的挂载），写死单路径必然报「不是目录」→ `op_defaults` 改逐台探测
    候选路径；② `scan_dataset` 对每个子目录完整 `os.walk`，几十万文件的网络盘上
    要 11 秒 → 目录浏览改用 `_quick_count`（顶层+一层、cap 2000），训练读取仍走
    `load_dataset` 完整递归。前端目录树改单击选中/双击进入 + 快捷根按钮 + 量级提示。
53. **数据集默认路径软链**：8GPU(222.20.98.60) 上 `/mnt/xsj2023/Datasets` 不存在，
    数据实际在 `/data/xsj/dataset`。已 `sudo ln -s` 建软链让默认路径生效；`op_fs`
    校验走 `realpath` 防越界，但浏览保留用户输入的路径写法（否则子目录会显示
    成 `/data/xsj/dataset/...` 与默认根不一致）。4GPU WebUI 已按用户要求停掉。
54. **拖拽式积木编辑器**：用户嫌组件库点＋太繁。改：① 组件卡片 `draggable`，
    拖到画布 `drop` 即 `addSeg`+`buildBench`；② 节点 `pointerdown` 拖动、
    `nodeLayout[id]` 记位置；③ 输出端口拖到输入端口 → `commitSwap([{op:'rewire',
    id, from}])` 改数据流向（后端自动重适配+build 兜底）；④「✨ 美化布局」
    按依赖深度分层重排；⑤ 节点默认只显 `m.type` + `MODULE_ZH[type]` 中文短释义，
    参数/追踪图收进折叠详情，点节点展开。坑：`commitSwap` 原来假设 `editStatus`
    必在（只在「节点编辑」侧栏有），从节点详情改参会 null 引用 → 抽 `setEditStatus`
    加空值防护。回归 `test_panorama.py::test_drag_editor_ui_wiring` + Playwright 实测
    13 项全过（拖放/拖动/拖线/美化/详情/JS 错误 0）。

## 6. 未完成 / 下一步（按优先级候选）

- 四配方**真训练权重**（现在都是 untrained 结构演示，lsb_toy 才是真嵌入）
- ~~多 run 对比~~（已做：history.json 落盘 + runs_list + 前端叠加曲线/表格，
  见 §3 #15；进阶可做按 run 的 ckpt 一键回灌比较）
- 7860 **访问控制**（无鉴权，见 §5 #10）；建议反向代理单用户认证 + 限公网入口
- scw 物理层（pimog/esmn，numpy 不可微）进训练的 **STE 直通方案**待设计
- 服务守护化（systemd）；段级 trace 缩略图；画布拖拽/缩放
- 自定义配方的**段级复用**（现在整网载入后拆回组装台；还没做到"把别人配方里的
  某一段拣进我的台"）
- ~~LICENSE 选型~~：已放 MIT（`LICENSE` + pyproject `license` 字段）；**旧 fine-grained
  PAT 应吊销**（曾明文出现在对话里，用户已知）

## 7. 口径纪律（论文相关，勿破）

- 四配方 = **模块级结构对照**，不称官方等价复现（层宽/深度差异在 recipes.py 注明）
- 训练侧攻击（HiDDeN Denoiser/MBRS 真 JPEG mini-batch 等）记 train_note 不进推理积木
- 引擎 clean-room，不抄 ComfyUI 代码（GPL-3.0）
- scw_research（论文线代码）经 PYTHONPATH 适配，不复制进本仓；E2 预注册口径以
  论文调研仓为准，wmflow 是工程组织层不动科学路线
