#!/usr/bin/env bash
# 把当前工作树同步到两台训练机 (不走 git remote, 免去服务器网络/凭据问题)。
#   bash scripts/sync_two_servers.sh            # 只同步代码
#   bash scripts/sync_two_servers.sh test       # 同步 + 两台各跑一遍全量测试
#   bash scripts/sync_two_servers.sh webui      # 同步 + (重)启动两台 webui
#
# 机器来源: 桌面/服务器.txt 前两台
#   A 222.20.98.60  5x RTX3090 (可见)  python: /data/miniconda_dir/envs/lpl/bin/python
#   B 222.20.97.93  4x RTX3090         python: ~/miniconda3/envs/wm/bin/python
# 可用环境变量覆盖: HOST_A DIR_A PY_A PORT_A HOST_B DIR_B PY_B PORT_B
set -eu

HOST_A="${HOST_A:-lpl2025@222.20.98.60}"
DIR_A="${DIR_A:-/home/lpl2025/lpl/wmflow}"
PY_A="${PY_A:-/data/miniconda_dir/envs/lpl/bin/python}"
PORT_A="${PORT_A:-7860}"

HOST_B="${HOST_B:-lpl2025@222.20.97.93}"
DIR_B="${DIR_B:-/home/lpl2025/lpl/wmflow}"
PY_B="${PY_B:-/home/lpl2025/miniconda3/envs/wm/bin/python}"
PORT_B="${PORT_B:-7861}"

MODE="${1:-sync}"
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10"
DIR="$(cd "$(dirname "$0")/.." && pwd)"

sync_one() {   # $1=host  $2=remote dir
  echo "=== sync -> $1:$2 ==="
  ssh $SSH_OPTS "$1" "mkdir -p '$2'"
  tar czf - -C "$DIR" \
      --exclude=.git --exclude='*/__pycache__' --exclude=__pycache__ \
      --exclude=runs --exclude=custom_recipes --exclude=demo --exclude=.pytest_cache \
      . | ssh $SSH_OPTS "$1" "tar xzf - -C '$2'"
  # Windows 上编辑过的文件常带 CRLF, 远端 bash 会报 ": 未找到命令" → 落地后统一转 LF
  ssh $SSH_OPTS "$1" "cd '$2' && find . -name '*.sh' -exec sed -i 's/\r\$//' {} + && chmod +x scripts/*.sh"
  echo "    ok"
}

run_tests() {  # $1=host $2=dir $3=python
  echo "=== tests on $1 ==="
  ssh $SSH_OPTS "$1" "cd '$2' && WMFLOW_PY='$3' bash scripts/test_all.sh" 2>&1 | \
    grep -E "=====|PASSED|FAIL|Traceback|Error|^\[env\]" | tail -40
}

start_webui() {  # $1=host $2=dir $3=python $4=port
  echo "=== webui on $1:$4 ==="
  ssh $SSH_OPTS "$1" "cd '$2' && WMFLOW_PY='$3' bash scripts/webui.sh restart '$4'" || true
}

sync_one "$HOST_A" "$DIR_A"
sync_one "$HOST_B" "$DIR_B"

case "$MODE" in
  test)
    run_tests "$HOST_A" "$DIR_A" "$PY_A"
    run_tests "$HOST_B" "$DIR_B" "$PY_B"
    ;;
  webui)
    start_webui "$HOST_A" "$DIR_A" "$PY_A" "$PORT_A"
    start_webui "$HOST_B" "$DIR_B" "$PY_B" "$PORT_B"
    ;;
  *) : ;;
esac
echo "done ($MODE)"
