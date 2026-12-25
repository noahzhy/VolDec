"""Image transforms preserving aspect ratio (Letterbox) vs anisotropic Resize,
plus geometry metadata and blur sharpness estimation for gated reranking.
"""

import io
import random
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def extract_foreground_bbox(img: Image.Image, white_thresh: int = 242, pad_frac: float = 0.01):
    """Estimate tight foreground bbox on white/near-white catalog images.
    Returns (x0, y0, x1, y1) in pixel coordinates, or full image if unclear.
    """
    arr = np.asarray(img.convert("RGB"))
    h, w, _ = arr.shape
    # Check border median color; if bright/white use color distance to white
    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    bg_med = np.median(border, axis=0)
    if np.mean(bg_med) > 220:
        dist = np.linalg.norm(arr.astype(np.float32) - bg_med[None, None, :], axis=2)
        mask = dist > 18.0
    else:
        return 0, 0, w, h
    ys, xs = np.where(mask)
    if len(xs) < 0.01 * h * w:
        return 0, 0, w, h
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    # Small safety margin
    pad = max(2, int(pad_frac * max(w, h))) if pad_frac > 0.0 else 0
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)
    return x0, y0, x1, y1


def tight_crop_catalog(img: Image.Image, pad_frac: float = 0.01) -> Image.Image:
    """Tightly crop white border around catalog product so AR reflects physical shape."""
    x0, y0, x1, y1 = extract_foreground_bbox(img, pad_frac=pad_frac)
    return img.crop((x0, y0, x1, y1))


def tight_crop_catalog_padded(img: Image.Image, pad_frac: float = 0.03) -> Image.Image:
    """Tightly crop white border around catalog product, then add clean white safety margin."""
    img = img.convert("RGB")
    x0, y0, x1, y1 = extract_foreground_bbox(img, pad_frac=0.0)
    fg = img.crop((x0, y0, x1, y1))
    if pad_frac > 0.0:
        pad = max(2, int(round(pad_frac * max(fg.width, fg.height))))
        fg = ImageOps.expand(fg, pad, fill=(255, 255, 255))
    return fg


def apply_wide_crop_aug(
    img: Image.Image,
    scale_range: tuple[float, float] = (0.78, 0.96),
    ratio_range: tuple[float, float] = (0.85, 1.18),
) -> Image.Image:
    """Moderate wide/partial crop augmentation keeping product identity intact."""
    w, h = img.size
    if w < 16 or h < 16:
        return img
    area = float(w * h)
    for _ in range(10):
        target_area = area * float(np.random.uniform(scale_range[0], scale_range[1]))
        ar_mul = float(np.random.uniform(ratio_range[0], ratio_range[1]))
        base_ar = w / float(h)
        new_ar = base_ar * ar_mul
        cw = int(round(np.sqrt(target_area * new_ar)))
        ch = int(round(np.sqrt(target_area / max(new_ar, 1e-4))))
        if 8 <= cw <= w and 8 <= ch <= h:
            x0 = int(np.random.randint(0, w - cw + 1))
            y0 = int(np.random.randint(0, h - ch + 1))
            return img.crop((x0, y0, x0 + cw, y0 + ch))
    return img


def apply_rot90_aug(img: Image.Image) -> Image.Image:
    """Randomly rotate image by +90 or -90 degrees (handles sideways shelf placement)."""
    if float(np.random.random()) < 0.5:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img.transpose(Image.Transpose.ROTATE_270)


def _apply_linear_motion_blur(arr_rgb: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    """Apply directional linear motion blur kernel to an uint8 RGB numpy array."""
    k = np.zeros((ksize, ksize), dtype=np.float32)
    k[ksize // 2, :] = 1.0
    rot_m = cv2.getRotationMatrix2D((ksize * 0.5 - 0.5, ksize * 0.5 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot_m, (ksize, ksize))
    s = float(k.sum())
    if s > 1e-6:
        k /= s
    else:
        k[ksize // 2, ksize // 2] = 1.0
    return cv2.filter2D(arr_rgb, -1, k, borderType=cv2.BORDER_REPLICATE)


def apply_real_degradation_aug(img: Image.Image) -> Image.Image:
    """Simulate real far-distance / blurry / compressed shelf Query crops.

    STRICTLY for real-crop Query side ONLY — NEVER call on catalog_white anchors!
    """
    out = img.convert("RGB")
    applied = False

    # 1. Low-res down/up resampling (short side 64px ~ 160px)
    if random.random() < 0.80:
        w, h = out.size
        short = min(w, h)
        target_short = random.randint(64, 160)
        if short > target_short and short >= 16:
            scale = target_short / float(short)
            nw = max(8, int(round(w * scale)))
            nh = max(8, int(round(h * scale)))
            down_algo = cv2.INTER_AREA if random.random() < 0.5 else cv2.INTER_LINEAR
            arr = cv2.resize(np.asarray(out), (nw, nh), interpolation=down_algo)
            up_algo = Image.BILINEAR if random.random() < 0.5 else Image.BICUBIC
            out = Image.fromarray(arr).resize((w, h), up_algo)
            applied = True

    # 2. Random Gaussian or directional motion blur
    if random.random() < 0.75:
        if random.random() < 0.5:
            radius = random.uniform(0.6, 2.2)
            out = out.filter(ImageFilter.GaussianBlur(radius=radius))
        else:
            ksize = random.choice((5, 7, 9, 11))
            angle = random.uniform(0.0, 180.0)
            out = Image.fromarray(_apply_linear_motion_blur(np.asarray(out), ksize, angle))
        applied = True

    # 3. JPEG compression + mild contrast/brightness degradation
    if random.random() < 0.85:
        quality = random.randint(30, 75)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        out = ImageEnhance.Contrast(out).enhance(random.uniform(0.65, 1.05))
        out = ImageEnhance.Brightness(out).enhance(random.uniform(0.75, 1.15))
        applied = True

    # Fallback guarantee so calling this function always produces real degradation
    if not applied:
        out = out.filter(ImageFilter.GaussianBlur(radius=1.2))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=50)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")

    return out


def letterbox_with_meta(
    img: Image.Image,
    size: int = 384,
    fill=(255, 255, 255),
    patch_size: int = 16,
    tight_white: bool = False,
    return_pixel_mask: bool = False,
):
    """Aspect-ratio-preserving Letterbox pad to (size, size).
    Returns:
      padded_img: PIL.Image (size, size)
      geo_meta: np.float32 [log(W/H), W/(W+H), H/(W+H), area_ratio]
      patch_mask: np.float32 (grid, grid) where 1 = valid image patch, 0 = pure pad
    """
    img = img.convert("RGB")
    if tight_white:
        img = tight_crop_catalog(img)
    w, h = img.size
    w = max(w, 1)
    h = max(h, 1)
    scale = size / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    off_x = (size - new_w) // 2
    off_y = (size - new_h) // 2
    canvas.paste(resized, (off_x, off_y))

    ar = w / float(h)
    geo_meta = np.array(
        [
            np.clip(np.log(ar), -2.5, 2.5),
            w / float(w + h),
            h / float(w + h),
            (new_w * new_h) / float(size * size),
        ],
        dtype=np.float32,
    )

    grid = size // patch_size
    pixel_mask = np.zeros((size, size), dtype=np.float32)
    pixel_mask[off_y : off_y + new_h, off_x : off_x + new_w] = 1.0
    patch_mask = (
        pixel_mask.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3)) > 0.25
    ).astype(np.float32)
    if patch_mask.sum() == 0:
        patch_mask[:] = 1.0
    if return_pixel_mask:
        return canvas, geo_meta, patch_mask, pixel_mask
    return canvas, geo_meta, patch_mask


def compute_vol_geo_map(canvas_pil: Image.Image, pixel_mask_2d: np.ndarray) -> np.ndarray:
    """Build 2-channel geometric map (2, H, W) in [0, 1] strictly for z_vol:
      - Ch 0: Binary foreground silhouette (color distance to bright border on white-bg
              catalogs; valid letterbox region envelope on real shelf crops).
      - Ch 1: Normalized Sobel edge contour magnitude masked by valid letterbox region.
    """
    arr = np.asarray(canvas_pil.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    pm = (pixel_mask_2d > 0.5).astype(np.float32)

    # Channel 0: Foreground silhouette inside valid region
    ys, xs = np.where(pm > 0.5)
    sil = pm.copy()
    if len(xs) >= 16:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = arr[y0:y1, x0:x1]
        border = np.concatenate([sub[0, :, :], sub[-1, :, :], sub[:, 0, :], sub[:, -1, :]], axis=0)
        bg_med = np.median(border, axis=0)
        if float(np.mean(bg_med)) > 220.0:
            dist = np.linalg.norm(sub - bg_med[None, None, :], axis=2)
            fg = (dist > 18.0).astype(np.float32)
            if float(fg.mean()) >= 0.05:
                sil_sub = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                sil = np.zeros((h, w), dtype=np.float32)
                sil[y0:y1, x0:x1] = sil_sub

    # Channel 1: Normalized Sobel edge contour strictly inside valid region
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0.0)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) * pm
    mmax = float(np.percentile(mag[pm > 0.5], 99.0)) if float(pm.sum()) > 16 else float(mag.max())
    if mmax > 1e-4:
        edge = np.clip(mag / mmax, 0.0, 1.0)
    else:
        edge = np.zeros_like(mag)

    return np.stack([sil, edge], axis=0).astype(np.float32)


def apply_vol_texture_dropout(
    canvas_pil: Image.Image,
    pixel_mask_2d: np.ndarray,
    gray_prob: float = 0.75,
    drop_prob: float = 0.70,
    margin_frac: float = 0.12,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """z_vol-ONLY surface purification augmentation:
      - Random high-probability grayscale conversion (strips color/flavor shortcuts).
      - Random interior Texture Dropout (preserves outer margin_frac silhouette border!).
    NEVER apply this to z_series or z_detail inputs!
    """
    if rng is None:
        rng = np.random.default_rng()
    arr = np.asarray(canvas_pil.convert("RGB")).copy()

    if float(rng.random()) < gray_prob:
        g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        arr = np.stack([g, g, g], axis=-1)

    if float(rng.random()) < drop_prob:
        ys, xs = np.where(pixel_mask_2d > 0.5)
        if len(xs) >= 64:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            bw, bh = x1 - x0, y1 - y0
            my = max(2, int(round(bh * margin_frac)))
            mx = max(2, int(round(bw * margin_frac)))
            iy0, iy1 = y0 + my, y1 - my
            ix0, ix1 = x0 + mx, x1 - mx
            if iy1 - iy0 >= 16 and ix1 - ix0 >= 16:
                ih, iw = iy1 - iy0, ix1 - ix0
                fill_val = np.median(arr[iy0:iy1, ix0:ix1].reshape(-1, 3), axis=0).astype(np.uint8)
                n_blocks = int(rng.integers(2, 5))
                for _ in range(n_blocks):
                    frac_h = float(rng.uniform(0.16, 0.36))
                    frac_w = float(rng.uniform(0.20, 0.48))
                    rh = max(6, int(round(ih * frac_h)))
                    rw = max(6, int(round(iw * frac_w)))
                    ry = int(rng.integers(iy0, max(iy0 + 1, iy1 - rh + 1)))
                    rx = int(rng.integers(ix0, max(ix0 + 1, ix1 - rw + 1)))
                    arr[ry : ry + rh, rx : rx + rw] = fill_val

    return Image.fromarray(arr)


def compute_sharpness_score(img: Image.Image) -> float:
    """Estimate normalized sharpness/quality u(q) in [0, 1] using Laplacian variance.
    Higher = sharper (trust micro-text more); lower = blurry (trust silhouette more).
    """
    arr = np.asarray(img.convert("L"))
    h, w = arr.shape
    if min(h, w) < 16:
        return 0.1
    # Resize longest side to 256 so variance is comparable across resolutions
    scale = 256.0 / max(h, w)
    if scale < 1.0:
        arr = cv2.resize(
            arr, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    lap_var = float(cv2.Laplacian(arr, cv2.CV_64F).var())
    # Smooth sigmoid around log-variance ~ 4.8 (var ~ 120)
    z = (np.log1p(lap_var) - 4.8) / 1.2
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -10.0, 10.0))))


def make_normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD):
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def make_series_train_aug(size: int = 384, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Standard appearance-robust augmentation for z_series (allows crop/color jitter)."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def make_vol_photometric_aug():
    """Photometric-ONLY augmentation for z_vol and z_detail.
    STRICTLY preserves physical aspect ratio and silhouette — NO RandomResizedCrop, NO stretch!
    """
    return transforms.Compose(
        [
            transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.18, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.15),
        ]
    )


def make_series_train_aug_flavor_safe(size: int = 384, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Hue-protected augmentation for flavor SKUs: zero hue/saturation drift, mild brightness/contrast/glare."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.0, hue=0.0),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def make_vol_photometric_aug_flavor_safe():
    """Hue-protected photometric augmentation for flavor SKUs (z_detail / clean z_vol)."""
    return transforms.Compose(
        [
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.0, hue=0.0),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.7))], p=0.12),
        ]
    )


def apply_anisotropic_stretch(img: Image.Image, factor: float) -> Image.Image:
    """Counterfactual stretch: scale width by (1 + factor) while keeping height constant.
    factor in {-0.2, -0.1, 0.0, +0.1, +0.2}.
    """
    img = img.convert("RGB")
    w, h = img.size
    new_w = max(8, int(round(w * (1.0 + factor))))
    return img.resize((new_w, h), Image.BICUBIC)


def apply_controlled_homography_jitter(
    img: Image.Image,
    max_warp: float = 0.12,
    max_rot_deg: float = 6.0,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Apply controlled perspective/homography tilt + mild rotation to simulate real
    overhead, low-angle, and oblique shelf views (0% to max_warp) while keeping physical
    bottle/cap/body proportions intact (breaking raw 2D axis-aligned bbox shortcuts).

    50% chance: top-down trapezoid warp sampled uniformly in [0.0, max_warp]
                (matches diagnostic apply_perspective_tilt spectrum 0%..12%).
    50% chance: general 4-corner oblique perspective warp up to 0.75 * max_warp.
    """
    if rng is None:
        rng = np.random.default_rng()
    arr = np.asarray(img.convert("RGB"))
    h, w, _ = arr.shape
    if min(h, w) < 16:
        return img.convert("RGB")

    # Mild in-plane rotation
    angle = float(rng.uniform(-max_rot_deg, max_rot_deg))
    M_rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    arr = cv2.warpAffine(arr, M_rot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    if float(rng.random()) < 0.5:
        # Top-down / bottom-up trapezoid tilt covering [0, max_warp]
        tilt = float(rng.uniform(0.0, max_warp))
        dw = tilt * w
        dh = 0.45 * tilt * h
        if float(rng.random()) < 0.5:
            # Top edge narrowed (overhead view)
            dst = np.array(
                [
                    [dw, 0.0],
                    [w - 1 - dw, dh],
                    [w - 1, h - 1],
                    [0.0, h - 1 - dh],
                ],
                dtype=np.float32,
            )
        else:
            # Symmetric top/bottom tilt variation
            dst = np.array(
                [
                    [dw, dh],
                    [w - 1 - dw, 0.0],
                    [w - 1, h - 1 - dh],
                    [0.0, h - 1],
                ],
                dtype=np.float32,
            )
    else:
        # General 4-corner oblique perspective warp up to 0.75 * max_warp
        dw = 0.75 * max_warp * w
        dh = 0.75 * max_warp * h
        dst = src + np.array(
            [
                [rng.uniform(0.0, dw), rng.uniform(0.0, dh)],
                [rng.uniform(-dw, 0.0), rng.uniform(0.0, dh)],
                [rng.uniform(-dw, 0.0), rng.uniform(-dh, 0.0)],
                [rng.uniform(0.0, dw), rng.uniform(-dh, 0.0)],
            ],
            dtype=np.float32,
        )
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped)


def apply_perspective_tilt(img: Image.Image, tilt: float = 0.08) -> Image.Image:
    """Deterministic top-down perspective trapezoid warp for diagnostic evaluation."""
    if tilt <= 0.0:
        return img.convert("RGB")
    arr = np.asarray(img.convert("RGB"))
    h, w, _ = arr.shape
    dw = float(tilt * w)
    dh = float(0.45 * tilt * h)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array(
        [
            [dw, 0.0],
            [w - 1 - dw, dh],
            [w - 1, h - 1],
            [0.0, h - 1 - dh],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped)


def _local_ring_median_color(arr: np.ndarray, x0: int, y0: int, x1: int, y1: int, pad: int = 4):
    h, w, _ = arr.shape
    ring = []
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(w, x1 + pad), min(h, y1 + pad)
    if py0 < y0:
        ring.append(arr[py0:y0, px0:px1].reshape(-1, 3))
    if y1 < py1:
        ring.append(arr[y1:py1, px0:px1].reshape(-1, 3))
    if px0 < x0:
        ring.append(arr[y0:y1, px0:x0].reshape(-1, 3))
    if x1 < px1:
        ring.append(arr[y0:y1, x1:px1].reshape(-1, 3))
    if ring:
        return np.median(np.concatenate(ring, axis=0), axis=0).astype(np.uint8)
    return np.median(arr.reshape(-1, 3), axis=0).astype(np.uint8)


def map_norm_boxes_to_pixels(img_size_wh: tuple[int, int], norm_boxes: list, is_catalog: bool = False, fg_bbox: tuple | None = None):
    """Map tight-crop normalized [x0, y0, x1, y1] boxes into image pixel coords."""
    w, h = img_size_wh
    if is_catalog and fg_bbox is not None:
        bx0, by0, bx1, by1 = fg_bbox
        bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    else:
        bx0, by0, bw, bh = 0, 0, max(1, w), max(1, h)
    px_boxes = []
    for b in norm_boxes:
        x0 = max(0, min(w - 1, int(round(bx0 + b[0] * bw))))
        y0 = max(0, min(h - 1, int(round(by0 + b[1] * bh))))
        x1 = max(x0 + 1, min(w, int(round(bx0 + b[2] * bw))))
        y1 = max(y0 + 1, min(h, int(round(by0 + b[3] * bh))))
        px_boxes.append((x0, y0, x1, y1))
    return px_boxes


def erase_norm_boxes(img_rgb: Image.Image, norm_boxes: list, is_catalog: bool = False, fg_bbox: tuple | None = None, ring_pad: int = 4) -> Image.Image:
    """Erase tight-crop normalized boxes using 4px outer ring median color (seamless counterfactual)."""
    im = img_rgb.convert("RGB")
    if not norm_boxes:
        return im
    arr = np.asarray(im).copy()
    h, w, _ = arr.shape
    if is_catalog and fg_bbox is None:
        fg_bbox = extract_foreground_bbox(im)
    for (x0, y0, x1, y1) in map_norm_boxes_to_pixels((w, h), norm_boxes, is_catalog=is_catalog, fg_bbox=fg_bbox):
        col = _local_ring_median_color(arr, x0, y0, x1, y1, pad=ring_pad)
        arr[y0:y1, x0:x1] = col
    return Image.fromarray(arr)


def boxes_to_letterbox_patch_mask(
    img_size_wh: tuple[int, int],
    norm_boxes: list,
    is_catalog: bool = False,
    fg_bbox: tuple | None = None,
    size: int = 384,
    patch_size: int = 16,
) -> np.ndarray:
    """Convert tight-crop normalized boxes to a (grid, grid) boolean patch mask in Letterbox space."""
    grid = size // patch_size
    out = np.zeros((grid, grid), dtype=bool)
    if not norm_boxes:
        return out
    w, h = img_size_wh
    if is_catalog and fg_bbox is not None:
        bx0, by0, bx1, by1 = fg_bbox
        src_w, src_h = max(1, bx1 - bx0), max(1, by1 - by0)
        scale = size / float(max(src_w, src_h))
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        off_x, off_y = (size - new_w) // 2, (size - new_h) // 2
        # In tight-crop Letterbox space, norm_boxes map directly onto (off_x..off_x+new_w, off_y..off_y+new_h)
        mapped = [(off_x + b[0] * new_w, off_y + b[1] * new_h, off_x + b[2] * new_w, off_y + b[3] * new_h) for b in norm_boxes]
    else:
        src_w, src_h = max(1, w), max(1, h)
        scale = size / float(max(src_w, src_h))
        new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
        off_x, off_y = (size - new_w) // 2, (size - new_h) // 2
        mapped = [(off_x + b[0] * new_w, off_y + b[1] * new_h, off_x + b[2] * new_w, off_y + b[3] * new_h) for b in norm_boxes]

    px_m = np.zeros((size, size), dtype=np.float32)
    for (x0, y0, x1, y1) in mapped:
        ix0, iy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        ix1, iy1 = min(size, int(np.ceil(x1))), min(size, int(np.ceil(y1)))
        if ix1 > ix0 and iy1 > iy0:
            px_m[iy0:iy1, ix0:ix1] = 1.0
    out = px_m.reshape(grid, patch_size, grid, patch_size).mean(axis=(1, 3)) > 0.15
    return out
