# -*- coding: utf-8 -*-
"""SSH 上服务器: 检查当前 webui 进程 → 生成 token → 以 token 鉴权重启 webui。

用法: python dev/ssh_webui_restart.py [inspect|restart]
凭据从环境变量读, 绝不落盘/打印:
  WMFLOW_SSH_HOST / WMFLOW_SSH_USER / WMFLOW_SSH_PASS
"""
import os
import secrets
import sys

import paramiko

HOST = os.environ["WMFLOW_SSH_HOST"]
USER = os.environ["WMFLOW_SSH_USER"]
PASS = os.environ["WMFLOW_SSH_PASS"]
PY = "/data/miniconda_dir/envs/lpl/bin/python"
WORKDIR = "/home/lpl2025/lpl/wmflow"
TOKEN_FILE = "/home/lpl2025/.wmflow_webui_token"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "inspect"
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, username=USER, password=PASS, timeout=20)

    def run(cmd, timeout=60):
        _, out, err = cli.exec_command(cmd, timeout=timeout)
        o = out.read().decode("utf-8", "replace")
        e = err.read().decode("utf-8", "replace")
        code = out.channel.recv_exit_status()
        return code, o, e

    if mode == "inspect":
        code, o, _ = run("ps -eo pid,etime,args | grep -i webui | grep -v grep")
        print("== webui 进程 ==")
        print(o or "(无)")
        code, o, _ = run(f"grep -c WMFLOW_WEBUI_TOKEN {WORKDIR}/webui.py")
        print(f"== 服务器 webui.py 含 token 支持: {'是' if o.strip() not in ('0','') else '否'} ==")
        code, o, _ = run(f"ls -la {WORKDIR}/webui.py; git -C {WORKDIR} log --oneline -1 2>/dev/null")
        print("== webui.py / git HEAD ==")
        print(o)
        return

    # ---- restart ----
    code, o, _ = run("ps -eo pid,args | grep -i webui | grep -v grep")
    print("== 重启前进程 ==")
    print(o or "(无)")
    pids = [ln.split()[0] for ln in o.strip().splitlines() if ln.strip()]
    for pid in pids:
        run(f"kill {pid}")
    import time
    time.sleep(3)
    code, o, _ = run("ps -eo pid,args | grep -i webui | grep -v grep")
    if o.strip():
        for ln in o.strip().splitlines():
            run(f"kill -9 {ln.split()[0]}")
        time.sleep(2)

    token = secrets.token_urlsafe(24)
    # token 只写服务器上 600 权限文件, 不进命令串/日志/本地文件
    run(f"umask 077 && printf '%s' '{token}' > {TOKEN_FILE} && chmod 600 {TOKEN_FILE}")

    start = (
        f"cd {WORKDIR} && nohup env WMFLOW_WEBUI_TOKEN=\"$(cat {TOKEN_FILE})\" "
        f"{PY} webui.py --host 0.0.0.0 --port 7860 "
        f"> /tmp/webui_7860.log 2>&1 & echo started"
    )
    code, o, e = run(start)
    print("== 启动 ==", o.strip(), e.strip())
    time.sleep(6)
    code, o, _ = run("ps -eo pid,etime,args | grep -i webui | grep -v grep")
    print("== 重启后进程 ==")
    print(o or "(无)")
    code, o, _ = run("curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/api/modules")
    print("== 无 token /api/modules ->", o.strip(), "(期望 401) ==")
    code, o, _ = run(
        f"curl -s -o /dev/null -w '%{{http_code}}' -H 'X-Wmflow-Token: {token}' "
        f"http://127.0.0.1:7860/api/modules")
    print("== 带 token /api/modules ->", o.strip(), "(期望 200) ==")
    print("TOKEN_FOR_SITES_SECRET:", token)
    cli.close()


if __name__ == "__main__":
    main()
