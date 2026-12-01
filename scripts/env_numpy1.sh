#!/usr/bin/env bash
# 环境自愈: 有些机器上 torch 是编译于 NumPy 1.x 的旧版本 (如 2.0.1+cu118),
# 而环境里的 numpy 已是 2.x, 于是 torch.from_numpy / tensor.numpy() 直接抛
#   RuntimeError: Numpy is not available
# 表现为纯 cv2/numpy 的测试全过、凡是走 torch<->numpy 的测试全挂。
#
# 本脚本检测该问题, 若命中则把一个隔离的 numpy<2 目录前置到 PYTHONPATH
# (不改动任何 conda 环境, 不影响机器上别人的项目)。
#
# 用法: source scripts/env_numpy1.sh        # 在 shell 里 source, 会 export PYTHONPATH
#       bash scripts/env_numpy1.sh --check  # 只检测不修复, 打印状态
#
# 可用 WMFLOW_NUMPY1_DIR 指定 numpy<2 的落地目录 (默认 $HOME/.wmflow_numpy1)。
set -u

WMFLOW_NUMPY1_DIR="${WMFLOW_NUMPY1_DIR:-$HOME/.wmflow_numpy1}"
WMFLOW_NUMPY1_VER="${WMFLOW_NUMPY1_VER:-1.26.4}"

_wm_probe() {
  # 真正验证互操作, 而不是只看版本号 (版本号对得上也可能 ABI 不匹配)
  "$1" - <<'PY' >/dev/null 2>&1
import numpy as np
import torch
torch.from_numpy(np.zeros(2, dtype="float32")).sum()
torch.zeros(2).numpy()
PY
}

_pick_py() {
  if [ -n "${WMFLOW_PY:-}" ]; then echo "$WMFLOW_PY"; return; fi
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then echo "$c"; return; fi
  done
}

PY="$(_pick_py)"
if [ -z "$PY" ]; then
  echo "[env] 未找到 python, 跳过检测"
  return 0 2>/dev/null || exit 0
fi

if _wm_probe "$PY"; then
  echo "[env] torch<->numpy 互操作正常 ($($PY -c 'import numpy,torch;print("numpy",numpy.__version__,"torch",torch.__version__)' 2>/dev/null))"
  return 0 2>/dev/null || exit 0
fi

echo "[env] 检测到 torch<->numpy 不兼容 (多半是 torch 编译于 NumPy 1.x 而环境是 NumPy 2.x)"

if [ "${1:-}" = "--check" ]; then
  echo "[env] 可用以下命令修复: bash scripts/env_numpy1.sh"
  return 1 2>/dev/null || exit 1
fi

# 复用已装好的隔离目录
if [ -d "$WMFLOW_NUMPY1_DIR/numpy" ]; then
  export PYTHONPATH="$WMFLOW_NUMPY1_DIR${PYTHONPATH:+:$PYTHONPATH}"
  if _wm_probe "$PY"; then
    echo "[env] 已启用隔离 numpy<2: $WMFLOW_NUMPY1_DIR"
    return 0 2>/dev/null || exit 0
  fi
  echo "[env] 隔离目录存在但互操作仍失败, 重新安装"
fi

echo "[env] 安装 numpy==$WMFLOW_NUMPY1_VER 到 $WMFLOW_NUMPY1_DIR (不动系统环境)"
"$PY" -m pip install --no-cache-dir --target "$WMFLOW_NUMPY1_DIR" "numpy==$WMFLOW_NUMPY1_VER" -q 2>&1 | grep -viE 'dependency resolver|^ERROR: pip' || true

export PYTHONPATH="$WMFLOW_NUMPY1_DIR${PYTHONPATH:+:$PYTHONPATH}"
if _wm_probe "$PY"; then
  echo "[env] 修复成功, 已 export PYTHONPATH=$WMFLOW_NUMPY1_DIR"
  return 0 2>/dev/null || exit 0
fi

echo "[env] 修复失败: 请手动确认 torch 与 numpy 版本匹配" >&2
return 1 2>/dev/null || exit 1
