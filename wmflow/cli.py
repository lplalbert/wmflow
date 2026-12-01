"""wmflow 命令行: 不开浏览器也能跑训练/评测 (给服务器批量/多机跑用)。

用法:
    python -m wmflow.cli list                              # 列出框架/传统算法/攻击层
    python -m wmflow.cli train --framework hidden \\
        --dataset /home/lpl2025/lpl/Datasets/DIV2K --epochs 10 --n 900 \\
        --attacks combo,jpeg_approx --batch 16 --size 128 --gpu 0
    python -m wmflow.cli train --recipe my_mix --dataset ...   # 自定义配方
    python -m wmflow.cli eval --ckpt runs/hidden_xxx/ckpt_ep10.pt \\
        --dataset /home/lpl2025/lpl/Datasets/DIV2K --n 32 \\
        --layers none,jpeg75,screen_shoot
    python -m wmflow.cli eval --framework algo:dwt_dct_svd --n 16

约定:
  - 输出全 ASCII (Windows GBK 控制台也能看);
  - `--gpu` 通过 CUDA_VISIBLE_DEVICES 生效, 多机跑就是不同机器各起一条;
  - 退出码非 0 表示失败 (脚本里可直接判断)。
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def _set_gpu(gpu):
    if gpu is None or gpu == "":
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def cmd_list(_a):
    from . import classic
    from .nodes_core import LAYER_DOC, all_layer_names
    from .recipes import list_recipes
    print("== trainable frameworks ==")
    for name, m in list_recipes().items():
        if m.get("error"):
            print(f"  {name:12s} ERROR {m['error']}")
            continue
        print(f"  {name:12s} {m['msg_len']:>4}bit  {m['paper'][:72]}")
    print("== classic algorithms (no training) ==")
    for a in classic.meta_list():
        print(f"  {a['name']:14s} {a['msg_len']:>4}bit  {a['paper'][:66]}")
    print("== attack layers ==")
    for n in all_layer_names():
        print(f"  {n:15s} {LAYER_DOC.get(n, '')}")


def _tail(log, last):
    for line in log[last:]:
        print(line, flush=True)
    return len(log)


def cmd_train(a):
    _set_gpu(a.gpu)
    from .train import STATE, start_training
    cfg = {
        "framework": a.framework,
        "dataset_path": a.dataset,
        "n_images": a.n, "size": a.size,
        "epochs": a.epochs, "batch_size": a.batch,
        "lr": a.lr, "strength": a.strength,
        "w_img": a.w_img, "w_msg": a.w_msg,
        "val_ratio": a.val_ratio, "seed": a.seed,
        "attacks": [x.strip() for x in a.attacks.split(",") if x.strip()],
    }
    if a.recipe:
        cfg["framework"] = f"custom:{a.recipe}"
    print(f"[train] {cfg['framework']} dataset={a.dataset} ep={a.epochs} "
          f"bs={a.batch} n={a.n} size={a.size} attacks={cfg['attacks']}")
    start_training(cfg)
    seen = 0
    while True:
        snap = STATE.snapshot()
        seen = _tail(snap["log"], seen)
        if not snap["running"]:
            break
        time.sleep(1.0)
    snap = STATE.snapshot()
    if snap["error"]:
        print(f"[train] FAILED: {snap['error']}")
        return 1
    cks = snap["ckpts"][-1] if snap["ckpts"] else "(no ckpt)"
    hist = snap["history"][-1] if snap["history"] else {}
    print(f"[train] done: {cks}")
    print(f"[train] last epoch: {hist}")
    return 0


def cmd_eval(a):
    _set_gpu(a.gpu)
    from .evaluate import STATE, start_eval
    cfg = {"dataset_path": a.dataset, "n_images": a.n, "size": a.size,
           "layers": [x.strip() for x in a.layers.split(",") if x.strip()],
           "strength": a.strength, "seed": a.seed}
    if a.ckpt:
        cfg["ckpt_path"] = a.ckpt
    elif a.recipe:
        cfg["framework"] = "custom"
        cfg["custom_recipe"] = a.recipe
    else:
        cfg["framework"] = a.framework or "hidden"
    print(f"[eval] model={cfg.get('ckpt_path') or cfg.get('framework') or a.recipe} "
          f"n={a.n} layers={cfg['layers']}")
    start_eval(cfg)
    seen = 0
    while True:
        snap = STATE.snapshot()
        seen = _tail(snap["log"], seen)
        if not snap["running"]:
            break
        time.sleep(0.8)
    snap = STATE.snapshot()
    if snap["error"]:
        print(f"[eval] FAILED: {snap['error']}")
        return 1
    res = snap["result"]
    print("\n%-16s %8s %8s %8s %8s" % ("attack", "BER", "PSNR", "SSIM", "ms/img"))
    for r in res["rows"]:
        print("%-16s %8.4f %8.2f %8.3f %8.1f" % (
            r["layer"], r["ber_mean"], r["psnr_attacked"], r["ssim"],
            r["ms_per_image"]))
    print(f"[eval] model={res['model']['framework']} status={res['model']['status']} "
          f"images={res['n_images']}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="wmflow", description="wmflow CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="列出框架/算法/攻击层")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("train", help="跑训练 (后台线程 + 进度输出)")
    p.add_argument("--framework", default="hidden")
    p.add_argument("--recipe", help="自定义配方名 (等价 --framework custom:<名>)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--n", type=int, default=200, help="图片数 (0=全部)")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--w-img", dest="w_img", type=float, default=1.0)
    p.add_argument("--w-msg", dest="w_msg", type=float, default=1.0)
    p.add_argument("--val-ratio", dest="val_ratio", type=float, default=0.1)
    p.add_argument("--attacks", default="combo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="批量评测 (BER/PSNR/SSIM)")
    p.add_argument("--framework", default="hidden")
    p.add_argument("--recipe", help="自定义配方名")
    p.add_argument("--ckpt", help="runs/ 下的 ckpt 路径")
    p.add_argument("--dataset", default="", help="留空 = 合成载体")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--layers", default="none,jpeg75,blur,screen_shoot")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", default=None)
    p.set_defaults(func=cmd_eval)

    a = ap.parse_args(argv)
    return a.func(a) or 0


if __name__ == "__main__":
    sys.exit(main())
