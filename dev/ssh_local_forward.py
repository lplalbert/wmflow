"""个人使用: SSH 本地端口转发 -> 校园服务器 webui (127.0.0.1:7861 -> 服务器:7860)。

用法:
  set WMFLOW_SSH_HOST=222.20.98.60
  set WMFLOW_SSH_USER=lpl2025
  set WMFLOW_SSH_PASS=<你的SSH密码>
  python dev/ssh_local_forward.py

然后浏览器打开: http://127.0.0.1:7861/?token=<服务器令牌>
"""
import os
import socket
import threading

import paramiko

HOST = os.environ["WMFLOW_SSH_HOST"]
USER = os.environ["WMFLOW_SSH_USER"]
PASS = os.environ["WMFLOW_SSH_PASS"]
LOCAL_PORT = int(os.environ.get("WMFLOW_LOCAL_PORT", "7861"))
REMOTE_PORT = int(os.environ.get("WMFLOW_REMOTE_PORT", "7860"))

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, username=USER, password=PASS, timeout=15)
transport = cli.get_transport()
transport.set_keepalive(30)

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", LOCAL_PORT))
srv.listen(16)
print(f"[wmflow] 转发已就绪: http://127.0.0.1:{LOCAL_PORT}/ (Ctrl+C 退出)", flush=True)


def pump(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


while True:
    conn, addr = srv.accept()
    try:
        chan = transport.open_channel(
            "direct-tcpip", ("127.0.0.1", REMOTE_PORT), addr
        )
        threading.Thread(target=pump, args=(conn, chan), daemon=True).start()
        threading.Thread(target=pump, args=(chan, conn), daemon=True).start()
    except Exception as exc:
        print(f"[wmflow] 通道失败: {exc}", flush=True)
        conn.close()
