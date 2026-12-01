# -*- coding: utf-8 -*-
"""同步本地改动到校园服务器并重启 webui (保留现有 token, 不轮换)。

用法 (SSH 密钥免密, 推荐):
  set WMFLOW_SSH_HOST=222.20.98.60
  set WMFLOW_SSH_USER=lpl2025
  python dev/sync_deploy.py                     # 同步核心文件
  python dev/sync_deploy.py wmflow/foo.py ...   # 指定文件 (相对仓库根)

凭据: 默认用 ~/.ssh/wmflow_deploy 私钥免密 (可用 WMFLOW_SSH_KEY 覆盖);
未装密钥时可用 WMFLOW_SSH_PASS 密码回退。一律不落盘/打印; 服务器 token
保留原值, 浏览器 ?token= 不用改。
"""
import os
import socket
import sys
import time

import paramiko

HOST = os.environ["WMFLOW_SSH_HOST"]
USER = os.environ["WMFLOW_SSH_USER"]
PASS = os.environ.get("WMFLOW_SSH_PASS", "")
KEY = os.path.expanduser(os.environ.get("WMFLOW_SSH_KEY", "~/.ssh/wmflow_deploy"))
PY = "/data/miniconda_dir/envs/lpl/bin/python"
WORKDIR = "/home/lpl2025/lpl/wmflow"
TOKEN_FILE = "/home/lpl2025/.wmflow_webui_token"
PORT = 7860

DEFAULT_FILES = [
    "wmflow/modules.py",
    "wmflow/netspec.py",
    "wmflow/custom_modules.py",
    "wmflow/llm.py",
    "wmflow/webui_index.html",
    "webui.py",
]


def main():
    files = sys.argv[1:] or DEFAULT_FILES
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs = {"username": USER, "timeout": 20, "key_filename": KEY}
    if PASS:
        kwargs["password"] = PASS
    cli.connect(HOST, **kwargs)

    def run(cmd, timeout=60):
        _, out, err = cli.exec_command(cmd, timeout=timeout)
        o = out.read().decode("utf-8", "replace")
        e = err.read().decode("utf-8", "replace")
        code = out.channel.recv_exit_status()
        return code, o, e

    def run_start(cmd, timeout=15):
        """前台命令 (nohup & 后台起服务): 后台进程会占着通道, out.read() 永远等不到
        EOF, 所以读到底或超时就关通道, 别让它卡死整次同步。"""
        chan = cli.get_transport().open_session()
        chan.exec_command(cmd)
        chan.settimeout(timeout)
        buf = b""
        try:
            while True:
                d = chan.recv(65536)
                if not d:
                    break
                buf += d
        except socket.timeout:
            pass
        try:
            chan.close()
        except Exception:
            pass
        return 0, buf.decode("utf-8", "replace"), ""

    # 1) 上传 (相对仓库根 -> 服务器同路径)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sftp = cli.open_sftp()
    for rel in files:
        local = os.path.join(repo_root, rel)
        if not os.path.isfile(local):
            print(f"[sync] 跳过 (本地无此文件): {rel}")
            continue
        remote = f"{WORKDIR}/{rel}"
        sftp.put(local, remote)
        print(f"[sync] {rel} -> {remote}")
    sftp.close()

    # 2) 重启 (保留 token: 只读文件内容, 不回显)
    code, o, _ = run(f"test -s {TOKEN_FILE} && echo OK || echo EMPTY")
    if o.strip() != "OK":
        print(f"[warn] 服务器 {TOKEN_FILE} 不存在/为空, 将以无鉴权启动 (仅内网可达)")
    code, o, _ = run("ps -eo pid,args | grep -i webui | grep -v grep")
    pids = [ln.split()[0] for ln in o.strip().splitlines() if ln.strip()]
    for pid in pids:
        run(f"kill {pid}")
    time.sleep(3)
    code, o, _ = run("ps -eo pid,args | grep -i webui | grep -v grep")
    if o.strip():
        for ln in o.strip().splitlines():
            run(f"kill -9 {ln.split()[0]}")
        time.sleep(2)

    start = (
        f"cd {WORKDIR} && nohup env WMFLOW_WEBUI_TOKEN=\"$(cat {TOKEN_FILE})\" "
        f"{PY} -u webui.py --host 0.0.0.0 --port {PORT} "
        f"> /tmp/webui_{PORT}.log 2>&1 </dev/null & echo started"
    )
    code, o, e = run_start(start)
    print("[restart]", o.strip(), e.strip())
    time.sleep(6)
    code, o, _ = run("ps -eo pid,etime,args | grep -i webui | grep -v grep")
    print("[proc]", o.strip() or "(无)")
    code, o, _ = run(
        f"curl -s -o /dev/null -w '%{{http_code}}' "
        f"-H \"X-Wmflow-Token: $(cat {TOKEN_FILE})\" "
        f"http://127.0.0.1:{PORT}/api/modules")
    print(f"[check] /api/modules -> {o.strip()} (期望 200)")
    cli.close()


if __name__ == "__main__":
    main()
