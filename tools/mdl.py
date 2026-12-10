"""Multi-connection HTTP download with resume, for servers without aria2c (the mirror limits each connection).
usage: python3 mdl.py <list file: url out [sha256] per line> [connections]
Each file is fetched in 32 MB ranges by parallel connections; finished ranges are recorded in <out>.parts so an
interrupted download resumes. A sha256, when given, is checked at the end."""
import sys, os, hashlib, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

CHUNK = 32 << 20


def final_url_and_size(url):
    for _ in range(5):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mdl/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                n = r.headers.get("Content-Length")
                return r.geturl(), (int(n) if n else None)
        except Exception as e:
            print("head retry", url, e, flush=True)
            time.sleep(5)
    return url, None


def fetch_whole(url, out):
    for attempt in range(20):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mdl/1.0"}), timeout=120) as r:
                data = r.read()
            with open(out, "wb") as f:
                f.write(data)
            return
        except Exception as e:
            print("get retry", url, e, flush=True)
            time.sleep(3 + attempt)
    raise RuntimeError("failed " + url)


def fetch(url, out, n):
    furl, size = final_url_and_size(url)
    if size is None or size < CHUNK:
        fetch_whole(furl, out)
        print(f"got {out}", flush=True)
        return
    done_p = out + ".parts"
    done = set(int(x) for x in open(done_p).read().split()) if os.path.exists(done_p) else set()
    if not os.path.exists(out) or os.path.getsize(out) != size:
        with open(out, "wb") as f:
            f.truncate(size)
        done = set()
    lock = threading.Lock()
    fd = os.open(out, os.O_WRONLY)

    def get(i):
        a, b = i * CHUNK, min(size, (i + 1) * CHUNK) - 1
        for attempt in range(30):
            try:
                req = urllib.request.Request(furl, headers={"Range": f"bytes={a}-{b}", "User-Agent": "mdl/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError("short read")
                os.pwrite(fd, data, a)
                with lock:
                    with open(done_p, "a") as f:
                        f.write(f"{i}\n")
                return
            except Exception as e:
                time.sleep(3 + attempt)
        raise RuntimeError(f"chunk {i} of {out} failed")

    todo = [i for i in range((size + CHUNK - 1) // CHUNK) if i not in done]
    t0 = time.time()
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(get, todo))
    os.close(fd)
    print(f"got {out} {size / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)


def main():
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    bad = 0
    for line in open(sys.argv[1]):
        p = line.split()
        if not p:
            continue
        url, out, sha = p[0], p[1], (p[2] if len(p) > 2 and p[2] != "-" else None)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fetch(url, out, n)
        if sha:
            h = hashlib.sha256()
            with open(out, "rb") as f:
                for blk in iter(lambda: f.read(1 << 24), b""):
                    h.update(blk)
            if h.hexdigest() != sha:
                print("CHECKSUM_FAIL", out, flush=True)
                bad = 1
            else:
                os.remove(out + ".parts") if os.path.exists(out + ".parts") else None
    print("MDL_DONE" if not bad else "MDL_FAILED", flush=True)


if __name__ == "__main__":
    main()
