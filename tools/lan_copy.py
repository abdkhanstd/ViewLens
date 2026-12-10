"""Copy directories between servers on the same local network without credentials: one tar stream over one TCP
connection. The sender serves exactly one connection from the given client address and exits.
usage: python3 lan_copy.py send <bind_ip> <port> <client_ip> <base_dir> <path> [path ...]
       python3 lan_copy.py recv <sender_ip> <port> <dest_dir>"""
import sys, socket, subprocess, time, shutil


def send(bind_ip, port, client_ip, base, paths):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((bind_ip, int(port)))
    s.listen(1)
    s.settimeout(1800)
    while True:
        c, addr = s.accept()
        if addr[0] == client_ip:
            break
        c.close()  # only the expected client is served
    s.close()
    t0 = time.time()
    p = subprocess.Popen(["tar", "cf", "-", "-C", base] + paths, stdout=subprocess.PIPE)
    n = 0
    with c:
        while True:
            b = p.stdout.read(1 << 22)
            if not b:
                break
            c.sendall(b)
            n += len(b)
    p.wait()
    print(f"SENT {n / 1e9:.2f} GB in {time.time() - t0:.0f} s ({n / 1e6 / max(1, time.time() - t0):.0f} MB/s) rc={p.returncode}", flush=True)


def recv(ip, port, dest):
    for attempt in range(60):
        try:
            c = socket.create_connection((ip, int(port)), timeout=60)
            break
        except OSError:
            time.sleep(2)
    else:
        raise SystemExit("could not connect")
    c.settimeout(600)
    p = subprocess.Popen(["tar", "xf", "-", "-C", dest], stdin=subprocess.PIPE)
    with c:
        while True:
            b = c.recv(1 << 22)
            if not b:
                break
            p.stdin.write(b)
    p.stdin.close()
    print("RECV_DONE rc=%d" % p.wait(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "send":
        send(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
    else:
        recv(sys.argv[2], sys.argv[3], sys.argv[4])
