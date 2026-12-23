"""In-memory image processing and bounded parallel downloads."""
import hashlib
import io
import multiprocessing as mp
import threading
import time
import zlib
from queue import Empty
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

SIZE = 384
GRAY = (128, 128, 128)
local = threading.local()


def clean_png(data):
    # Preserve critical chunks. Some source PNGs contain broken ancillary iTXt CRCs.
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        return data
    pos = 8
    chunks = [data[:8]]
    while pos+12 <= len(data):
        end = pos + int.from_bytes(data[pos:pos+4], 'big') + 12
        if end > len(data):
            return data
        if data[pos+4:pos+8] not in (b'iTXt', b'tEXt', b'zTXt') or (
            zlib.crc32(data[pos+4:end-4]) == int.from_bytes(data[end-4:end],'big')
        ):
            chunks.append(data[pos:end])
        pos = end
        if data[pos-8:pos-4] == b'IEND':
            break
    return b''.join(chunks)


def rgb(data):
    data = clean_png(data)
    with Image.open(io.BytesIO(data)) as source:
        if min(source.size) < 4 or source.width * source.height > 50_000_000:
            raise ValueError('invalid_dimensions')
        image = ImageOps.exif_transpose(source)
        if 'A' in image.getbands() or 'transparency' in image.info:
            image = image.convert('RGBA')
            result = Image.new('RGB', image.size, 'white')
            result.paste(image, mask=image.getchannel('A'))
            return result
        return image.convert('RGB')


def is_clean_bg(image):
    pixels = np.asarray(image)
    sides = [pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]]
    # Robust to an occasional point of contact between a pack and an edge.
    for side in sides:
        if (side.min(axis=1) >= 245).mean() < 0.85:
            return False
        if np.var(side, axis=0).mean() > 1500:
            return False
    return True


def geometry(width, height, pad):
    w, h = width + 2 * pad, height + 2 * pad
    scale = SIZE / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    return left, top, left + nw, top + nh


def encode(image, clean):
    w, h = image.size
    pad = max(2, round(max(w, h) * 0.025)) if clean else 0
    if pad:
        image = ImageOps.expand(image, pad, 'white')
    box = geometry(w, h, pad)
    x, y, right, bottom = box
    resized = image.resize((right - x, bottom - y), Image.Resampling.BICUBIC)
    canvas = Image.new('RGB', (SIZE, SIZE), GRAY)
    canvas.paste(resized, (x, y))
    out = io.BytesIO()
    canvas.save(out, 'JPEG', quality=90)
    jpeg = out.getvalue()
    meta = dict(orig_w=w, orig_h=h, orig_ar=w / h, prepad=pad,
                content_box=[v / SIZE for v in box], is_clean_bg=clean,
                image_hash=hashlib.sha256(jpeg).hexdigest())
    return jpeg, meta


def fetch(job):
    url, catalog = job
    for attempt in range(3):
        route = 'default' if attempt == 2 else 'direct'
        try:
            if not hasattr(local, route):
                client = requests.Session()
                client.trust_env = route == 'default'
                setattr(local, route, client)
            with getattr(local, route).get(url, timeout=(6, 25)) as response:
                response.raise_for_status()
                image = rgb(response.content)
            clean = catalog and is_clean_bg(image)
            if catalog and not clean:
                return None, {'is_clean_bg': False}
            jpeg, meta = encode(image, clean)
            return jpeg, meta
        except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError,
                SyntaxError, cv2.error) as exc:
            error = type(exc).__name__
            if isinstance(exc, requests.HTTPError):
                error = str(exc.response.status_code)
                if error in {'404', '410'}:
                    break
            if attempt < 2:
                time.sleep(0.25 * (2 ** attempt))
    return None, {'error': error}


def worker(tasks, results, threads):
    cv2.setNumThreads(1)

    def consume():
        while True:
            item = tasks.get()
            if item is None:
                return
            index, job = item
            try:
                result = fetch(job)
            except Exception as exc:
                result = None, {'error': 'decode_' + type(exc).__name__}
            results.put((index, result))

    with ThreadPoolExecutor(threads) as pool:
        futures = [pool.submit(consume) for _ in range(threads)]
        for future in futures:
            future.result()


@contextmanager
def downloads(processes, threads):
    ctx = mp.get_context('spawn')
    tasks, results = ctx.Queue(), ctx.Queue()
    workers = [ctx.Process(target=worker, args=(tasks, results, threads)) for _ in range(processes)]
    for proc in workers:
        proc.start()

    def run(jobs):
        pending = {}
        outstanding = min(len(jobs), 6 * processes * threads)
        for i in range(outstanding):
            tasks.put((i, jobs[i]))
        cursor = 0
        while cursor < len(jobs):
            try:
                index, result = results.get(timeout=10)
            except Empty:
                if not all(p.is_alive() for p in workers):
                    raise RuntimeError('Download worker stopped unexpectedly')
                continue
            pending[index] = result
            while cursor in pending:
                yield pending.pop(cursor)
                cursor += 1
            # Bound the reorder buffer even when an early request times out.
            while (outstanding < min(len(jobs),cursor+12288) and
                   outstanding - cursor - len(pending) < processes*threads*6):
                tasks.put((outstanding, jobs[outstanding]))
                outstanding += 1

    try:
        yield run
        for _ in range(processes*threads):
            tasks.put(None)
    finally:
        tasks.cancel_join_thread()
        for proc in workers:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        tasks.close()
        results.close()
