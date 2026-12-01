"""配方库测试: 每个经典论文配方都能 build / 前向 / 反传, 元信息齐全。

python tests/test_recipes_zoo.py (需 torch; CPU 上 48² 足够快)。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from wmflow.recipes import RECIPES, list_recipes


def test_every_recipe_trains_one_step():
    """结构可搭 + 前后向通 + 两侧都有非零梯度 (死分支会在这里暴露)。"""
    t0 = time.time()
    for name, fn in RECIPES.items():
        enc, dec, meta = fn(size=48)
        assert meta["framework"] == name, name
        for key in ("paper", "fidelity", "train_note", "msg_len", "size"):
            assert meta.get(key), f"{name} 缺 {key}"
        eb, db = enc.build(), dec.build()
        ml = int(enc.inputs["message"][0])
        assert tuple(db.out_shape) == (ml,), f"{name} decoder 输出 {db.out_shape} != ({ml},)"
        assert tuple(eb.out_shape) == (3, 48, 48), f"{name} encoder 输出 {eb.out_shape}"

        em, dm = eb.as_module().train(), db.as_module().train()
        x = torch.rand(2, 3, 48, 48)
        b = (torch.rand(2, ml) > 0.5).float()
        y = em({"image": x, "message": b})
        assert y.shape == (2, 3, 48, 48), name
        z = dm({"image": y})
        assert z.shape == (2, ml), name
        loss = F.mse_loss(y, x) + F.binary_cross_entropy_with_logits(z, b)
        loss.backward()

        for side, mod in (("encoder", em), ("decoder", dm)):
            gs = [p.grad for p in mod.parameters() if p.grad is not None]
            assert gs, f"{name} {side} 没有梯度"
            assert all(torch.isfinite(g).all() for g in gs), f"{name} {side} 梯度非有限"
            tot = float(sum(float(g.abs().sum()) for g in gs))
            assert tot > 0, f"{name} {side} 梯度全零 (死分支)"
        n_par = sum(p.numel() for p in em.parameters()) + \
            sum(p.numel() for p in dm.parameters())
        print(f"[ok] {name:11s} {ml:3d}bit params={n_par:>9,} "
              f"loss={float(loss):.3f}")
    assert len(RECIPES) >= 10, f"配方只有 {len(RECIPES)} 个"
    print(f"[ok] {len(RECIPES)} 个配方全部可训练 ({time.time()-t0:.1f}s)")


def test_recipe_list_meta():
    lst = list_recipes()
    assert set(lst) == set(RECIPES)
    for name, m in lst.items():
        assert m["trainable"] is True
        assert "error" not in m, f"{name}: {m.get('error')}"
        assert m["paper"] and m["fidelity"], name
    # 论文覆盖度: 至少包含这几个跨年代代表
    for must in ("hidden", "stegastamp", "mbrs", "pimog", "trustmark", "videoseal"):
        assert must in lst, must
    print(f"[ok] 框架清单 {len(lst)} 条: " + ", ".join(sorted(lst)))


def test_msg_len_matches_meta():
    """meta 里的 msg_len 与结构实际消息长一致 (免得 UI 显示 100bit 实际 30bit)。"""
    for name, fn in RECIPES.items():
        enc, dec, meta = fn()
        assert int(meta["msg_len"]) == int(enc.inputs["message"][0]), name
        assert int(meta["size"]) == int(enc.inputs["image"][1]), name
    print("[ok] 全部配方 meta.msg_len/size 与结构一致")


if __name__ == "__main__":
    test_recipe_list_meta()
    test_msg_len_matches_meta()
    test_every_recipe_trains_one_step()
    print("\nALL RECIPE-ZOO TESTS PASSED")
