"""批量评测 + 「组装台结构直接训练」测试。

覆盖:
- 传统算法 / 未训练配方 / ckpt 三种模型来源都能评测, 结果结构完整
- 同一配置重复跑结果一致 (固定消息 + 固定攻击随机流)
- 「用组装台结构训练」: enc_spec/dec_spec 直接开训, ckpt 带结构快照, 可回放评测
- WebUI op 层: eval_start/status/csv 与 FS_ROOTS 白名单

python tests/test_evaluate.py (需 torch; CPU 可跑)。
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import wmflow.evaluate as ev
import wmflow.train as T
from wmflow import model_zoo
from wmflow.netspec import NetSpec
from wmflow.recipes import RECIPES


def _wait(timeout=240):
    t0 = time.time()
    while ev.STATE.running:
        if time.time() - t0 > timeout:
            raise TimeoutError("eval 超时")
        time.sleep(0.2)
    if ev.STATE.error:
        raise AssertionError(f"eval 出错: {ev.STATE.error}")
    return ev.STATE.result


def _make_dataset(d, n=4, size=48):
    import cv2
    rng = np.random.default_rng(0)
    for i in range(n):
        img = (rng.random((size, size, 3)) * 200 + 30).astype(np.uint8)
        cv2.imwrite(os.path.join(d, f"img{i}.png"), img)
    return d


def test_eval_algorithmic():
    ev.start_eval({"framework": "algo:dct_qim", "n_images": 4, "size": 96,
                   "layers": ["none", "jpeg75", "screen_shoot"], "seed": 1})
    res = _wait()
    assert res["ok"] and res["model"]["status"] == "algorithmic"
    rows = {r["layer"]: r for r in res["rows"]}
    assert set(rows) == {"none", "jpeg75", "screen_shoot"}
    assert rows["none"]["ber_mean"] == 0.0, "干净往返应为 0"
    assert rows["jpeg75"]["ber_mean"] <= 0.02
    assert rows["screen_shoot"]["ber_mean"] > 0.1, "屏摄近似下经典 QIM 应失效"
    assert res["samples"]["none"]["attacked"], "缺样本缩略图"
    assert len(res["per_image"]) == 3 * 4
    print("[ok] 传统算法评测: " + ", ".join(
        f"{k} BER={v['ber_mean']:.3f}" for k, v in rows.items()))


def test_eval_deterministic():
    cfg = {"framework": "algo:dwt_dct_svd", "n_images": 3, "size": 96,
           "layers": ["jpeg50", "blur"], "seed": 5}
    ev.start_eval(cfg)
    a = _wait()
    ev.start_eval(cfg)
    b = _wait()
    for ra, rb in zip(a["rows"], b["rows"]):
        assert ra["ber_mean"] == rb["ber_mean"], (ra, rb)
    print(f"[ok] 同配置复跑一致: BER={[r['ber_mean'] for r in a['rows']]}")


def test_eval_untrained_recipe():
    ev.start_eval({"framework": "rivagan", "n_images": 2, "size": 64,
                   "layers": ["none"], "seed": 0})
    res = _wait()
    assert res["model"]["status"] == "untrained"
    assert res["rows"][0]["ber_mean"] > 0.2, "未训练网络不该恰好解码正确"
    print(f"[ok] 未训练配方评测: BER={res['rows'][0]['ber_mean']:.3f} (结构演示)")


def test_eval_on_dataset_and_webui_ops():
    import webui
    with tempfile.TemporaryDirectory() as td:
        _make_dataset(td, n=4, size=48)
        old = webui.FS_ROOTS
        webui.FS_ROOTS = [td]
        try:
            # 白名单外路径必须被拒
            bad = webui.op_eval_start({"framework": "algo:lsb",
                                       "dataset_path": os.path.dirname(td),
                                       "n_images": 2, "layers": ["none"]})
            assert not bad["ok"] and "须在" in bad["error"], bad
            r = webui.op_eval_start({"framework": "algo:dwt_dct_svd",
                                     "dataset_path": td, "n_images": 4,
                                     "size": 48, "layers": ["none", "jpeg75"]})
            assert r["ok"], r
            res = _wait()
            assert res["n_images"] == 4 and res["dataset"] == os.path.realpath(td)
            st = webui.op_eval_status({})["state"]
            assert st["result"]["rows"], "status 应带上次结果"
            csv = webui.op_eval_csv({})
            assert csv["ok"] and csv["csv"].startswith("layer,"), csv
            assert len(csv["csv"].strip().splitlines()) == 3
        finally:
            webui.FS_ROOTS = old
    print("[ok] 数据集评测 + 白名单拦截 + status/csv 接口")


def test_train_from_bench_spec():
    """直接用组装台结构 (enc_spec/dec_spec) 训练 1 epoch → ckpt 结构快照 → 回放评测。"""
    enc, dec, _meta = RECIPES["hidden"](msg_len=32, size=48)
    with tempfile.TemporaryDirectory() as td:
        _make_dataset(td, n=6, size=48)
        run_dir = T.train({
            "framework": "bench", "dataset_path": td,
            "enc_spec": enc.spec, "dec_spec": dec.spec,
            "epochs": 1, "batch_size": 3, "n_images": 6, "size": 48,
            "lr": 1e-3, "attacks": ["none"], "val_ratio": 0.0,
            "seed": 0, "strength": 1.0, "msg_len": 32})
        cks = sorted(Path(run_dir).glob("ckpt_ep*.pt"))
        assert cks, "没落 ckpt"
        import torch
        ck = torch.load(str(cks[-1]), map_location="cpu", weights_only=True)
        assert ck["spec_enc"]["modules"] == enc.spec["modules"], "ckpt 未带组装台结构快照"
        assert ck["msg_len"] == 32 and ck["size"] == 48
        # 用这个 ckpt 评测: 结构从快照来, 权重已载入
        ev.start_eval({"ckpt_path": str(cks[-1]), "n_images": 2,
                       "layers": ["none"], "seed": 0})
        res = _wait()
        assert res["model"]["status"] == "trained", res["model"]
        assert res["model"]["msg_len"] == 32
    print("[ok] 组装台结构直接训练 → ckpt 快照 → 评测回放")


def test_model_zoo_priority():
    """模型解析优先级: ckpt 快照 > 显式混搭 > 配方; 未知名字给清晰报错。"""
    with tempfile.TemporaryDirectory() as td:
        _make_dataset(td, n=2, size=32)
        enc, dec, _m = RECIPES["hidden"](msg_len=16, size=32)
        import torch
        p = os.path.join(td, "x.pt")
        torch.save({"enc": enc.build().as_module().state_dict(),
                    "dec": dec.build().as_module().state_dict(),
                    "spec_enc": enc.spec, "spec_dec": dec.spec,
                    "size": 32, "msg_len": 16, "framework": "hidden"}, p)
        # 直接给 model_zoo 需要 ckpt 在 runs/ 下: 这里只验拒绝路径
        try:
            model_zoo.resolve({"ckpt_path": p})
        except ValueError as e:
            assert "runs" in str(e)
        else:
            raise AssertionError("runs/ 之外的 ckpt 应被拒")
    try:
        model_zoo.resolve({"framework": "no_such_fw"})
    except ValueError as e:
        assert "未知框架" in str(e)
    else:
        raise AssertionError("未知框架应报错")
    m = model_zoo.resolve({"framework": "algo:lsb", "msg_len": 8})
    assert m["status"] == "algorithmic" and m["msg_len"] == 8
    print("[ok] 模型解析优先级与错误信息")


if __name__ == "__main__":
    test_eval_algorithmic()
    test_eval_deterministic()
    test_eval_untrained_recipe()
    test_eval_on_dataset_and_webui_ops()
    test_train_from_bench_spec()
    test_model_zoo_priority()
    print("\nALL EVALUATE TESTS PASSED")
