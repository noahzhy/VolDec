"""Fetch the two OmniSKU master tables using HF_TOKEN, without saving credentials."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import requests

BASE = 'https://huggingface.co/buckets/noahzhy/OmniSKU/resolve/merged%2Fsku%2F'
ROOT = Path('data/omnisku120k')
CHUNK = 32*1024*1024


def get(name, total):
    dest = ROOT/name
    if dest.exists():
        if dest.stat().st_size != total:
            raise ValueError(f'Unexpected size for existing {dest}')
        return
    part = dest.with_suffix('.part')
    log = dest.with_suffix('.ranges')
    done = set(map(int, log.read_text().split())) if part.exists() and log.exists() else set()
    part.touch()

    def download(start):
        end = min(total, start+CHUNK)-1
        headers = {'Range':f'bytes={start}-{end}'}
        for attempt in range(7):
            try:
                with requests.get(BASE+name, params={'t':time.time_ns()},
                                  headers={**headers,'Authorization':'Bearer '+os.environ['HF_TOKEN']},
                                  timeout=(10,45), allow_redirects=False, stream=True) as initial:
                    if initial.is_redirect:
                        url = initial.headers['Location']
                        target = urlsplit(url)
                        if target.scheme != 'https' or not target.hostname.endswith(('.hf.co','.huggingface.co')):
                            raise ValueError('Unexpected download host')
                        with requests.Session() as client:
                            client.trust_env = attempt >= 4
                            with client.get(url, headers=headers, timeout=(10,60), stream=True) as r:
                                data = validate(r,start,end,total)
                    else:
                        data = validate(initial,start,end,total)
                with part.open('r+b') as f:
                    f.seek(start)
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                return start
            except (requests.RequestException, ValueError) as exc:
                print(name,start,type(exc).__name__,flush=True)
                time.sleep(2**attempt)
        raise RuntimeError(f'Unable to download {name} offset {start}')

    with ThreadPoolExecutor(8) as pool, log.open('a') as f:
        jobs = [pool.submit(download, start) for start in range(0,total,CHUNK) if start not in done]
        for i, job in enumerate(as_completed(jobs),1):
            print(job.result(),file=f,flush=True)
            if i%5 == 0:
                print(name, len(done)+i, 'of', len(done)+len(jobs), flush=True)
    if part.stat().st_size != total:
        raise ValueError('Incomplete file')
    part.replace(dest)
    log.unlink()
    print('Downloaded',name,flush=True)


def validate(response, start, end, total):
    if not (response.status_code==206 and response.headers.get('Content-Range')==f'bytes {start}-{end}/{total}'
            or start==0 and end==total-1 and response.status_code==200):
        raise ValueError('Range mismatch')
    data=response.content
    if len(data) != end-start+1:
        raise ValueError('Length mismatch')
    return data


if __name__ == '__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    get('sku_pms_export.csv',30763083)
    get('crops.csv',4187574630)
