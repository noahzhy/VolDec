"""Download google/siglip2-base-patch16-224 locally for training-only text supervision."""

import argparse
import os
from pathlib import Path
import requests
import torch
from huggingface_hub import HfApi, hf_hub_url
from transformers import AutoTokenizer, Siglip2TextModel, SiglipTextModel, SiglipVisionModel


def download_via_requests(repo_id: str, local_dir: Path):
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    skip_ext = (".msgpack", ".h5", ".ot", ".onnx")
    keep_files = [
        f for f in info.siblings
        if not f.rfilename.endswith(skip_ext) and f.rfilename not in (".gitattributes", "README.md")
    ]
    for f in keep_files:
        dst = local_dir / f.rfilename
        if dst.exists() and f.size and dst.stat().st_size == f.size:
            print(f"  [skip] {f.rfilename} ({f.size/1e6:.1f} MB)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = hf_hub_url(repo_id, f.rfilename)
        print(f"  [get ] {f.rfilename} ({(f.size or 0)/1e6:.1f} MB) ...", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        total_expected = f.size or 0
        for attempt in range(1, 16):
            done = tmp.stat().st_size if tmp.exists() else 0
            if total_expected and done >= total_expected:
                break
            headers = {"Range": f"bytes={done}-"} if done > 0 else {}
            try:
                with requests.get(url, stream=True, allow_redirects=True, headers=headers, timeout=60) as r:
                    if r.status_code == 416:
                        break
                    r.raise_for_status()
                    mode = "ab" if (done > 0 and r.status_code == 206) else "wb"
                    if mode == "wb":
                        done = 0
                    with open(tmp, mode) as out:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                out.write(chunk)
                                done += len(chunk)
                if not total_expected or done >= total_expected:
                    break
            except Exception as e:
                print(f"  [retry {attempt}/15] {f.rfilename} at {done/1e6:.1f} MB: {e}", flush=True)
        if total_expected and tmp.stat().st_size != total_expected:
            raise RuntimeError(f"Incomplete download for {f.rfilename}: {tmp.stat().st_size} vs {total_expected}")
        tmp.replace(dst)
        print(f"  [done] {f.rfilename} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="google/siglip2-base-patch16-224")
    ap.add_argument("--local-dir", type=Path, default=None)
    args = ap.parse_args()

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    repo_id = args.repo_id
    if args.local_dir is None:
        local_dir = Path("/datadrive/haoyu/VolDec/models") / repo_id.split("/")[-1]
    else:
        local_dir = args.local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {local_dir} via HF endpoint={os.environ.get('HF_ENDPOINT', 'default')} ...", flush=True)
    download_via_requests(repo_id, local_dir)

    print("Verifying local-only load of SigLIP 2 text encoder + tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
    try:
        tm = SiglipTextModel.from_pretrained(str(local_dir), local_files_only=True)
        cls_used = "SiglipTextModel"
    except Exception as e:
        print(f"SiglipTextModel fallback ({e}), trying Siglip2TextModel...")
        tm = Siglip2TextModel.from_pretrained(str(local_dir), local_files_only=True)
        cls_used = "Siglip2TextModel"
    tm.eval()
    prompts = [
        "spec 350ml | lemon flavor sparkling water",
        "spec 500ml | lemon flavor sparkling water",
        "spec 350ml | peach flavor sparkling water",
    ]
    batch = tok(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = tm(**batch)
    emb = torch.nn.functional.normalize(out.pooler_output, dim=-1)
    sim = (emb @ emb.T).numpy()
    print(f"OK text! class={cls_used}, shape={tuple(emb.shape)}, dtype={emb.dtype}")
    print(f"  cos(350ml lemon, 500ml lemon)={sim[0,1]:.4f}, cos(350ml lemon, 350ml peach)={sim[0,2]:.4f}")

    print("Verifying local-only load of SigLIP 2 vision encoder...", flush=True)
    vm = SiglipVisionModel.from_pretrained(str(local_dir), local_files_only=True)
    vm.eval()
    cfg = vm.config
    img_sz = cfg.image_size
    x = torch.randn(1, 3, img_sz, img_sz)
    with torch.no_grad():
        vout = vm(pixel_values=x)
    print(
        f"OK vision! hidden={cfg.hidden_size}, image_size={img_sz}, patch_size={cfg.patch_size}, "
        f"layers={cfg.num_hidden_layers}, last_hidden={tuple(vout.last_hidden_state.shape)}, "
        f"pooler={tuple(vout.pooler_output.shape)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
