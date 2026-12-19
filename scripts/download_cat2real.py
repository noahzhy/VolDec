"""Fast multi-threaded HTTP Range downloader for zhanganyi88/Cat2Real-DINOv3-384
from hf-mirror.com bypassing proxy (trust_env=False).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import requests

BASE = "https://hf-mirror.com/zhanganyi88/Cat2Real-DINOv3-384/resolve/main"
OUT = Path("/datadrive/haoyu/VolDec/models/Cat2Real-DINOv3-384")


def make_session():
    s = requests.Session()
    s.trust_env = False
    return s


def download_small(fname: str):
    s = make_session()
    r = s.get(f"{BASE}/{fname}", timeout=30)
    r.raise_for_status()
    (OUT / fname).write_bytes(r.content)
    print(f"Downloaded {fname} ({len(r.content)} bytes)")


def download_chunk(url: str, start: int, end: int, part_path: Path):
    if part_path.exists() and part_path.stat().st_size == (end - start + 1):
        return part_path.stat().st_size
    s = make_session()
    for attempt in range(5):
        try:
            r = s.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=90, stream=True)
            if r.status_code != 206:
                raise RuntimeError(f"Expected 206, got {r.status_code}")
            buf = bytearray()
            for ch in r.iter_content(chunk_size=1024 * 256):
                if ch:
                    buf.extend(ch)
            if len(buf) != (end - start + 1):
                raise RuntimeError(f"Short read {len(buf)} vs {end-start+1}")
            part_path.write_bytes(buf)
            return len(buf)
        except Exception as e:
            print(f"  retry {attempt+1} for {part_path.name}: {e}", flush=True)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed chunk {part_path.name}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ["config.json", "preprocessor_config.json"]:
        download_small(f)

    url = f"{BASE}/model.safetensors"
    s = make_session()
    r = s.head(url, allow_redirects=True, timeout=30)
    total = int(r.headers["Content-Length"])
    print(f"model.safetensors total bytes: {total:,} ({total/1e9:.2f} GB)", flush=True)

    target = OUT / "model.safetensors"
    if target.exists() and target.stat().st_size == total:
        print("Already downloaded completely!")
        return

    chunk_size = 16 * 1024 * 1024  # 16 MB chunks
    parts_dir = OUT / ".parts"
    parts_dir.mkdir(exist_ok=True)
    ranges = []
    pos = 0
    idx = 0
    while pos < total:
        end = min(total - 1, pos + chunk_size - 1)
        ranges.append((idx, pos, end, parts_dir / f"part_{idx:04d}"))
        pos = end + 1
        idx += 1

    t0 = time.time()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(download_chunk, url, st, en, pp): (i, pp) for i, st, en, pp in ranges}
        done = 0
        for fut in as_completed(futs):
            done += 1
            sz = fut.result()
            done_bytes += sz
            if done % 10 == 0 or done == len(ranges):
                dt = max(time.time() - t0, 0.1)
                print(f"  progress {done}/{len(ranges)} chunks | {done_bytes/1e6:.1f}/{total/1e6:.1f} MB | {done_bytes/1e6/dt:.2f} MB/s", flush=True)

    print("Assembling model.safetensors...", flush=True)
    with open(target, "wb") as out_f:
        for _, _, _, pp in ranges:
            out_f.write(pp.read_bytes())
            pp.unlink(missing_ok=True)
    parts_dir.rmdir()
    assert target.stat().st_size == total, f"Size mismatch: {target.stat().st_size} vs {total}"
    print(f"DONE: {target} ({target.stat().st_size:,} bytes in {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
