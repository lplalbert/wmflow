#!/usr/bin/env python3
"""整体链路 (/api/panorama) 回归测试。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import webui  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_neural_panorama():
    r = webui.op_panorama({"framework": "hidden", "layer": "jpeg75", "seed": 0})
    check(r.get("ok"), "hidden 全景失败: " + str(r.get("error")))
    check(len(r["enc"]["thumbs"]) > 0, "enc 逐块追踪为空")
    check(len(r["dec"]["thumbs"]) > 0, "dec 逐块追踪为空")
    check(r["enc"]["spec"]["input"]["message"], "enc 应有 message 输入")
    check("message" not in r["dec"]["spec"]["input"], "dec 不该有 message 输入")
    for k in ("cover", "message", "embedded", "attacked", "decoded"):
        check(k in r["nodes"], "缺节点 " + k)
    check(0 <= r["metrics"]["ber"] <= 1, "BER 越界")
    check(r["metrics"]["psnr_embed"] > 10, "PSNR 异常低")
    # 指标必须是 Python float, 否则 API 的 json.dumps 会炸 (踩过 np.float64)
    json.dumps(r)
    print("[ok] neural panorama")


def test_classic_panorama():
    r = webui.op_panorama({"framework": "algo:dct_qim", "layer": "none", "seed": 0})
    check(r.get("ok"), "传统算法全景失败: " + str(r.get("error")))
    check(r.get("algorithmic"), "应标记为 algorithmic")
    check(r["enc"]["spec"] is None and r["dec"]["spec"] is None,
          "传统算法不该有积木 spec")
    check(r["metrics"]["ber"] == 0, "DCT-QIM 干净往返 BER 应为 0")
    json.dumps(r)
    print("[ok] classic panorama")


def test_staged_spec_panorama():
    from wmflow.recipes import hidden
    enc, dec, _ = hidden()
    r = webui.op_panorama({
        "framework": "hidden", "enc_spec": enc.spec, "dec_spec": dec.spec,
        "layer": "none", "seed": 7,
    })
    check(r.get("ok"), "暂存结构全景失败: " + str(r.get("error")))
    check(r["note"] == "组装台暂存结构", "未使用暂存结构")
    check(r["msg_len"] == enc.inputs["message"][0], "消息长不对")
    json.dumps(r)
    print("[ok] staged spec panorama")


def test_pano_mode_ui_wiring():
    """全景模式与单侧编辑控件必须互斥，否则全景下误点「构建校验」会报
    「组装台是空的」(用户踩过，见 ~/.wmflow_ui_log.jsonl 的死循环)。"""
    import pathlib
    html = (pathlib.Path(__file__).resolve().parent.parent
            / "wmflow" / "webui_index.html").read_text(encoding="utf-8")
    check("body.pano-mode #ctrl-blocks .bench-only" in html,
          "缺 pano-mode 隐藏单侧控件的 CSS")
    check("class=\"bench-only\" onclick=\"buildBench()\"" in html,
          "构建校验按钮未标 bench-only，全景下会露出")
    check("classList.add('pano-mode')" in html, "showPanorama 未开启 pano-mode")
    # 全景成功路径与回退路径都要能关掉 pano-mode
    check(html.count("classList.remove('pano-mode')") >= 2,
          "关闭 pano-mode 的路径不足（应含换框架 + backToBench）")
    # 全景布局：from 缺省必须接前驱，不能每个模块都连 cover（扇形乱线）
    check("const frm = explicit || (prev ? [prev.src] : [])" in html,
          "链式 from 回退丢失，全景会画扇形乱线")
    check("crossLane: true" in html, "攻击→attacked 折返通道未标记")
    check(".lane-title" in html and "graph.lanes" in html, "泳道分区样式/数据缺失")
    print("[ok] pano-mode ui wiring")


def test_drag_editor_ui_wiring():
    """拖拽式积木编辑器接线: 组件拖放 / 节点拖动 / 端口改数据流 / 美化 / 精简节点。"""
    import pathlib
    html = (pathlib.Path(__file__).resolve().parent.parent
            / "wmflow" / "webui_index.html").read_text(encoding="utf-8")
    check('class="seg-card" draggable="true"' in html or
          'draggable="true" data-seg' in html, "组件卡片未标 draggable")
    check("application/x-wmflow-seg" in html, "拖放 dataTransfer 类型缺失")
    check("function initDragDrop()" in html and "addEventListener('drop'" in html,
          "画布拖放监听未接线")
    check("function attachNodeDrag" in html and "setPointerCapture" in html,
          "节点拖动未接线")
    check("function startWire" in html and "rewireByDrag" in html,
          "端口拖线改数据流未接线")
    check("{op:'rewire', id:conn.to, from:newFrom}" in html,
          "拖线未走 rewire 补丁 (后端自动重适配)")
    check("function autoLayout()" in html and "onclick=\"autoLayout()\"" in html,
          "美化布局按钮/实现缺失")
    check("MODULE_ZH" in html and "n.zh" in html and "detailHtml" in html,
          "精简节点(英文名+中文释义+折叠详情)缺失")
    check("function setEditStatus" in html,
          "节点详情改参时 editStatus 空引用未防护 (曾致 JS 报错)")
    print("[ok] drag editor ui wiring")


if __name__ == "__main__":
    test_neural_panorama()
    test_classic_panorama()
    test_staged_spec_panorama()
    test_pano_mode_ui_wiring()
    test_drag_editor_ui_wiring()
    print("ALL PANORAMA TESTS PASSED")
