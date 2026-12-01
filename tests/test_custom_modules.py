"""自定义积木库 + agent 解析测试。
python tests/test_custom_modules.py 即可跑 (需 torch)。
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 在 import 前把落盘目录指到临时目录, 别污染仓库
_TMP = tempfile.TemporaryDirectory()
os.environ["WMFLOW_CUSTOM_MODULES"] = _TMP.name

from wmflow.modules import MODULES
from wmflow import custom_modules as cmod
from wmflow.netspec import NetSpec
from wmflow import llm

_SRC = (
    "def build(in_shapes, **params):\n"
    "    c, h, w = in_shapes[0]\n"
    "    ch = params.get('ch') or c\n"
    "    m = nn.Sequential(nn.Conv2d(c, ch, 3, 1, 1), nn.ReLU())\n"
    "    return m, [(ch, h, w)]\n"
)


def test_add_and_use_in_netspec():
    import torch
    name = "test_convx"
    r = cmod.add(name, layers="Conv3x3→ReLU", category="basic",
                 params={"ch": {"type": "int", "default": None, "auto": True}},
                 smoke_in=[[16, 32, 32]], source=_SRC)
    assert r["name"] == name and name in MODULES
    spec = NetSpec({
        "name": "use_custom", "input": {"image": [3, 32, 32]},
        "modules": [
            {"id": "a", "type": name, "params": {"ch": 12}},
        ], "output": "a"})
    fn = spec.build().as_module()
    with torch.no_grad():
        y = fn({"image": torch.rand(1, 3, 32, 32)})
    assert y.shape == (1, 12, 32, 32), f"got {tuple(y.shape)}"
    print(f"[ok] 新增积木 {name} 注册进 MODULES 且 NetSpec 前向通过")


def test_rejections():
    # 与内置同名
    try:
        cmod.add("conv_block", source=_SRC, smoke_in=[[3, 8, 8]])
        raise AssertionError("应拒绝与内置同名")
    except ValueError:
        pass
    # 源码缺 build
    try:
        cmod.add("nobuild", source="x = 1\n", smoke_in=[[3, 8, 8]])
        raise AssertionError("应拒绝缺 build 的源码")
    except ValueError as e:
        assert "build" in str(e)
    # smoke 输出形状不符
    bad = _SRC.replace("return m, [(ch, h, w)]", "return m, [(ch, h, w+1)]")
    try:
        cmod.add("badshape", source=bad, smoke_in=[[3, 8, 8]])
        raise AssertionError("应拒绝 smoke 形状不符")
    except ValueError as e:
        assert "前向输出" in str(e) or "期望" in str(e)
    print("[ok] 重名/缺 build/形状不符 均被拒绝且不落盘")


def test_delete():
    name = "test_del"
    cmod.add(name, source=_SRC, smoke_in=[[3, 8, 8]])
    assert name in MODULES
    cmod.delete(name)
    assert name not in MODULES
    assert not any(m["name"] == name for m in cmod.list_all())
    print("[ok] delete 生效: 从 MODULES 与落盘目录移除")


def test_parse_agent_response():
    # 围栏 + 多动作
    text = ('好的。\n```json\n{"summary": "加 transformer", "actions": ['
            '{"kind": "module_add", "module": {"name": "t2", "source": "def build..."}}, '
            '{"kind": "patch", "patch": [{"op": "insert_after", "id": "r4", '
            '"type": "t2"}]}]}\n```')
    d = llm.parse_agent_response(text)
    assert d["summary"] == "加 transformer" and len(d["actions"]) == 2
    assert d["actions"][0]["kind"] == "module_add"
    assert d["actions"][1]["patch"][0]["type"] == "t2"

    # 单动作对象 (非列表)
    d2 = llm.parse_agent_response(
        '{"summary": "x", "actions": {"kind": "patch", "patch": []}}')
    assert len(d2["actions"]) == 1
    # 空动作 (纯问答)
    d3 = llm.parse_agent_response('```json\n{"summary": "只是回答", "actions": []}\n```')
    assert d3["actions"] == []
    print("[ok] agent 回复解析: 围栏/多动作/单动作/空动作")


if __name__ == "__main__":
    test_add_and_use_in_netspec()
    test_rejections()
    test_delete()
    test_parse_agent_response()
    print("\nALL CUSTOM MODULE TESTS PASSED")
