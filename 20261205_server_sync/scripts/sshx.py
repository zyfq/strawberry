"""Minimal SSH/SFTP helper. Credentials come from env H/P/U/PW; nothing is written to disk."""
import os, sys, paramiko

def conn():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(os.environ["H"], port=int(os.environ["P"]), username=os.environ["U"],
              password=os.environ["PW"], timeout=20, banner_timeout=20, auth_timeout=20)
    return c

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    mode = sys.argv[1]
    c = conn()
    if mode == "run":
        cmd = sys.argv[2]
        _, out, err = c.exec_command(cmd, timeout=int(sys.argv[3]) if len(sys.argv) > 3 else 120)
        so = out.read().decode(errors="replace"); se = err.read().decode(errors="replace")
        rc = out.channel.recv_exit_status()
        if so: print(so, end="")
        if se: print(se, end="", file=sys.stderr)
        print(f"\n[exit {rc}]")
    elif mode == "ls":
        s = c.open_sftp()
        for path in sys.argv[2:]:
            try:
                print(path, "->", s.listdir(path)[:20])
            except Exception as e:
                print(path, "ERR", repr(e))
    elif mode == "get":
        s = c.open_sftp()
        s.get(sys.argv[2], sys.argv[3])
        print(f"got {sys.argv[2]} -> {sys.argv[3]}")
    elif mode == "put":
        s = c.open_sftp()
        s.put(sys.argv[2], sys.argv[3])
        print(f"put {sys.argv[2]} -> {sys.argv[3]}")
    c.close()

main()
