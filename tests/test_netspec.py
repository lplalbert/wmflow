"""积木系统测试: NetSpec 搭建/自动适配/换积木/LLM prompt/补丁闭环。
python tests/test_netspec.py 即可跑 (需 torch)。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wmflow.modules import MODULES
from wmflow.netspec import NetSpec, NetSpecError
from wmflow.recipes import RECIPES, describe_framework
from wmflow import llm


def test_module_catalog():
    assert len(MODULES) >= 12, f"积木数 {len(MODULES)}"
    for name in ("conv_block", "res_block", "msg_map", "bit_head",
                 "residual_add", "adapter1x1", "trans_block"):
        assert name in MODULES
        d = MODULES[name].describe()
        assert "层组成" in d  # 显示模块内部层构成, 不外露单层
    print(f"[ok] 积木目录: {len(MODULES)} 个模块")


def test_trans_block_forward():
    """trans_block (transformer): 通道/空间不变, 多头数自动向下降整除。"""
    import torch
    spec = NetSpec({
        "name": "trans_test",
        "input": {"image": [3, 16, 16]},
        "modules": [
            {"id": "c", "type": "conv_block", "params": {"out_ch": 12}},
            {"id": "t", "type": "trans_block", "params": {"heads": 8}},  # 8∤12 → 降到 4→3→2?
        ],
        "output": "t"})
    fn = spec.build().as_module()
    with torch.no_grad():
        y = fn({"image": torch.rand(1, 3, 16, 16)})
    assert y.shape == (1, 12, 16, 16), f"trans 应保通道/空间, got {tuple(y.shape)}"
    print("[ok] trans_block 前向: 形状不变, 多头自动整除")


def test_insert_remove_rewire():
    """结构编辑: insert_after / remove / rewire 均能 build 且前向通过。"""
    import torch
    base = {
        "name": "struct", "input": {"image": [3, 32, 32]},
        "modules": [
            {"id": "a", "type": "conv_block", "params": {"out_ch": 16}},
            {"id": "b", "type": "res_block"},
        ], "output": "b"}
    # 1) 在 b 后插入 (接管输出)
    s1 = NetSpec(base).apply_patch(
        [{"op": "insert_after", "id": "b", "type": "se_block"}])
    assert s1.output != "b" and s1._by_id[s1.output]["type"] == "se_block"
    with torch.no_grad():
        y1 = s1.build().as_module()({"image": torch.rand(1, 3, 32, 32)})
    assert y1.shape == (1, 16, 32, 32)

    # 2) 删除插入的 se_block → 输出回落到 b
    s2 = s1.apply_patch([{"op": "remove", "id": s1.output}])
    assert s2.output == "b"
    with torch.no_grad():
        y2 = s2.build().as_module()({"image": torch.rand(1, 3, 32, 32)})
    assert y2.shape == (1, 16, 32, 32)

    # 3) 换类型 + 改接线 (rewire)
    s3 = NetSpec(base).apply_patch(
        [{"op": "rewire", "id": "b", "from": ["a"]}])
    assert s3._by_id["b"]["from"] == ["a"]
    with torch.no_grad():
        y3 = s3.build().as_module()({"image": torch.rand(1, 3, 32, 32)})
    assert y3.shape == (1, 16, 32, 32)
    print("[ok] insert_after / remove / rewire 结构编辑闭环")


def test_hidden_decoder_insert_transformer():
    """用户场景: hidden 解码器里插一层 transformer (bit_head 前), 前向通过。"""
    import torch
    _, dec, _ = RECIPES["hidden"]()
    ids = [m["id"] for m in dec.modules]
    assert "r4" in ids and "out" in ids and dec._by_id["out"]["type"] == "bit_head"
    # 在最后一个 res 块 (r4) 之后、bit_head 之前插 transformer
    new = dec.apply_patch(
        [{"op": "insert_after", "id": "r4", "type": "trans_block",
          "params": {"heads": 4}}])
    nids = [m["id"] for m in new.modules]
    ti = nids.index("out")  # transformer 应落在 r4 与 out 之间
    assert new.modules[ti - 1]["type"] == "trans_block", \
        f"transformer 应在 bit_head 前, got {[m['type'] for m in new.modules]}"
    with torch.no_grad():
        logit = new.build().as_module()(
            {"image": torch.rand(1, 3, 128, 128)})
    assert logit.shape == (1, 30), f"decoder 应仍出 30 位, got {tuple(logit.shape)}"
    print("[ok] hidden 解码器插入 transformer → 前向通过, 输出 (1,30)")


def test_recipes_build_and_forward():
    import torch
    for fw in ("hidden", "stegastamp", "mbrs", "videoseal"):
        enc, dec, meta = RECIPES[fw]()
        eb, db = enc.build(), dec.build()
        em, dm = eb.as_module(), db.as_module()
        msg_len = enc.inputs["message"][0]
        x = torch.rand(2, 3, 128, 128)
        m = (torch.rand(2, msg_len) > 0.5).float()
        with torch.no_grad():
            y = em({"image": x, "message": m})
            logit = dm({"image": y})
        assert y.shape == (2, 3, 128, 128), f"{fw} encoder out {y.shape}"
        assert logit.shape == (2, msg_len), f"{fw} decoder out {logit.shape}"
        assert 0.0 <= float(y.min()) and float(y.max()) <= 1.0
        print(f"[ok] {fw}: enc->dec forward 128x128, msg_len={msg_len}, "
              f"modules {len(eb.modules)}/{len(db.modules)}")


def test_cross_framework_mix():
    """跨框架混搭: hidden.enc + videoseal.dec (msg_len 对齐后可跑)。"""
    import torch
    from wmflow.netspec import NetSpec
    enc, _, _ = RECIPES["hidden"]()
    _, dec, _ = RECIPES["videoseal"]()
    # videoseal msg_len=256, hidden=30 → 取 hidden 消息长重新生成 dec 侧? 用原样:
    # dec 期待 256 输入则 enc 30 位不合 → 应须 msg_len 一致才能混搭。
    try:
        mix_dec = NetSpec({**dec.spec, "input": {"image": [3, 128, 128]}})
    except Exception as e:
        raise AssertionError(f"混搭 dec 重建失败: {e}")
    em = enc.build().as_module()
    dm = mix_dec.build().as_module()
    x = torch.rand(1, 3, 128, 128)
    m = (torch.rand(1, 30) > 0.5).float()
    with torch.no_grad():
        y = em({"image": x, "message": m})
        logit = dm({"image": y})
    assert logit.shape[1] == 256, f"videoseal dec 应出 256 位, got {logit.shape}"
    print(f"[ok] 跨框架混搭 hidden.enc({m.shape[1]}bit) + videoseal.dec"
          f" → logits {tuple(logit.shape)} (bit 头长度不齐时上游须对齐 msg_len)")


def test_auto_adapt():
    """显式通道与上游不符 → 自动插 adapter1x1。"""
    spec = NetSpec({
        "name": "adapt_test",
        "input": {"image": [3, 32, 32]},
        "modules": [
            {"id": "a", "type": "conv_block", "params": {"out_ch": 16}},
            {"id": "b", "type": "conv_block", "params": {"in_ch": 24, "out_ch": 8}},
        ],
        "output": "b"})
    built = spec.build()
    ids = [bm.id for bm in built.modules]
    assert any(i.endswith("__adapt0") for i in ids), f"未自动插适配: {ids}"
    assert built.auto_adapters, "auto_adapters 未记录"
    import torch
    fn = built.as_module()
    with torch.no_grad():
        y = fn({"image": torch.rand(1, 3, 32, 32)})
    assert y.shape == (1, 8, 32, 32)
    print(f"[ok] 自动适配: 插入 {built.auto_adapters} 后形状 {tuple(y.shape)}")


def test_swap_module():
    """换积木: conv_block→se_block 同样能跑 (通道自动继承)。"""
    base = {
        "name": "swap", "input": {"image": [3, 32, 32]},
        "modules": [
            {"id": "a", "type": "conv_block", "params": {"out_ch": 16}},
            {"id": "b", "type": "res_block"},
            {"id": "c", "type": "bit_head", "params": {"msg_len": 10}},
        ], "output": "c"}
    s1 = NetSpec(base)
    new = s1.apply_patch([{"id": "b", "replace_type": "se_block"}])
    import torch
    with torch.no_grad():
        y = new.build().as_module()({"image": torch.rand(1, 3, 32, 32)})
    assert y.shape == (1, 10)
    print("[ok] 换积木: res_block→se_block 前向通过")


def test_llm_prompt_and_patch_loop():
    """prompt 渲染 + 模拟模型回复 → 解析补丁 → 自动重适配套用。"""
    enc, dec, meta = RECIPES["hidden"]()
    p = enc.render_prompt()
    for sec in ("模块目录", "积木清单", "形状与自动适配解析表", "约定"):
        assert sec in p, f"prompt 缺段: {sec}"
    assert "conv_block" in p and "层组成" in p

    fw_desc = describe_framework("stegastamp")
    assert "StegaStamp" in fw_desc and "encoder" in fw_desc

    fake_reply = ('分析如下...\n```json\n{"analysis": "加深残差", "patch": '
                  '[{"id": "r4", "replace_type": "se_block"}], "risk": "低"}\n```')
    new_spec = llm.apply_response(enc, fake_reply)
    assert new_spec._by_id["r4"]["type"] == "se_block"
    # 回显同源回归: to_json 的 spec 必须反映补丁 (曾因 modules/spec 双源丢失)
    assert json.loads(new_spec.to_json())["modules"][7]["type"] == "se_block"
    import torch
    with torch.no_grad():
        y = new_spec.build().as_module()(
            {"image": torch.rand(1, 3, 128, 128),
             "message": (torch.rand(1, 30) > 0.5).float()})
    assert y.shape == (1, 3, 128, 128)
    tp = llm.tune_prompt(enc, {"ber": 0.2, "psnr": 28}, "ber<0.05")
    assert "输出格式" in tp and "patch" in tp
    print("[ok] LLM prompt 渲染 + 补丁闭环 (替换 r4→se_block 自动重适配)")


def test_debug_prompt():
    enc, _, _ = RECIPES["mbrs"]()
    p = llm.debug_prompt(enc, "训练后 BER=0.5", "RuntimeError: size mismatch")
    assert "RuntimeError" in p and "问题现象" in p
    print("[ok] debug prompt 含现象与 traceback")


if __name__ == "__main__":
    test_module_catalog()
    test_recipes_build_and_forward()
    test_auto_adapt()
    test_swap_module()
    test_llm_prompt_and_patch_loop()
    test_debug_prompt()
    test_trans_block_forward()
    test_insert_remove_rewire()
    test_hidden_decoder_insert_transformer()
    print("\nALL NETSPEC TESTS PASSED")
