#!/usr/bin/env bash
# 一键跑全部测试: 任一失败则整体失败 (CI 与本地共用同一入口)
# 用法: bash scripts/test_all.sh   (可用 WMFLOW_PY 指定解释器)
set -u
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR"
PY="${WMFLOW_PY:-python3}"

# 有些机器 torch 编译于 NumPy 1.x 而环境是 NumPy 2.x, 会全片 torch<->numpy 报错。
# 这里顺手自愈: 命中则把一个隔离的 numpy<2 前置到 PYTHONPATH。
. "$DIR/scripts/env_numpy1.sh" || { echo "环境自愈失败"; exit 1; }

TESTS=(
  tests/test_smoke.py
  tests/test_netspec.py
  tests/test_components.py
  tests/test_classic.py
  tests/test_recipes_zoo.py
  tests/test_custom_recipes.py
  tests/test_train_custom.py
  tests/test_train_val.py
  tests/test_train_attacks.py
  tests/test_evaluate.py
  tests/test_chain_repair.py
  tests/test_panorama.py
  tests/test_webui_auth.py
  tests/test_runs_list.py
)

fail=0
for t in "${TESTS[@]}"; do
  echo "===== $t ====="
  "$PY" "$t" || { echo "FAIL: $t"; fail=1; }
done

if [ "$fail" -ne 0 ]; then
  echo "部分测试失败"
  exit 1
fi
echo "ALL TESTS PASSED"