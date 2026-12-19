"""Geometry-locked product compositor for Diffusion refinement.

Segments the foreground product from white-background catalog images and composites
it onto real store shelf backgrounds while STRICTLY preserving original physical
aspect ratio. Generates aligned (sim_rgb, edit_mask) pairs.
"""

import cv2
import numpy as np
from PIL import Image


def segment_white_bg_foreground(img: Image.Image, thresh: float = 20.0):
    """Extract soft alpha matte for a product on a white/light catalog background.
    Returns (rgb_uint8, alpha_float01) cropped tightly around the foreground.
    """
    rgb = np.asarray(img.convert("RGB"))
    h, w, _ = rgb.shape
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
    )
    bg_color = np.median(border, axis=0).astype(np.float32)
    is_light_bg = float(bg_color.mean()) > 215.0

    if not is_light_bg:
        return rgb, np.ones((h, w), dtype=np.float32)

    dist = np.linalg.norm(rgb.astype(np.float32) - bg_color[None, None, :], axis=2)
    raw = (dist > thresh).astype(np.uint8) * 255

    # Flood-fill from image borders on the inverse mask so white pixels INSIDE the
    # product (e.g. white packaging, diapers, labels) stay fully opaque!
    inv = (raw == 0).astype(np.uint8)
    ff = inv.copy()
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x in range(0, w, max(1, w // 16)):
        if ff[0, x] == 1:
            cv2.floodFill(ff, ff_mask, (x, 0), 2)
        if ff[h - 1, x] == 1:
            cv2.floodFill(ff, ff_mask, (x, h - 1), 2)
    for y in range(0, h, max(1, h // 16)):
        if ff[y, 0] == 1:
            cv2.floodFill(ff, ff_mask, (0, y), 2)
        if ff[y, w - 1] == 1:
            cv2.floodFill(ff, ff_mask, (w - 1, y), 2)

    fg = (ff != 2).astype(np.uint8) * 255
    # Remove tiny dust components
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep = np.zeros_like(fg)
        for i in range(1, num_lbl):
            if stats[i, cv2.CC_STAT_AREA] >= max(64, int(0.02 * max_area)):
                keep[labels == i] = 255
        fg = keep

    ys, xs = np.where(fg > 0)
    if len(xs) < 0.02 * h * w:
        return rgb, np.ones((h, w), dtype=np.float32)

    # Smooth edge feather
    alpha = cv2.GaussianBlur(fg.astype(np.float32) / 255.0, (3, 3), 0.7)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return rgb[y0:y1, x0:x1], alpha[y0:y1, x0:x1]


def compute_text_protect_mask(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Estimate editable mask (255 = editable lighting/bg/border, 0 = protected fine text/edges).
    Protects strong high-frequency ink edges inside the product while still allowing
    soft illumination adjustment around the product border and background.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge = np.clip(0.6 * grad + 0.8 * lap, 0.0, 1.0)
    # Dilate edges slightly so glyphs/numbers remain sharp
    high_freq = (edge > 0.28).astype(np.uint8)
    high_freq = cv2.dilate(high_freq, np.ones((3, 3), np.uint8), iterations=1)
    # Protect high-frequency foreground text while editing background & smooth regions
    protect = (high_freq > 0) & (alpha > 0.5)
    editable = (~protect).astype(np.uint8) * 255
    return editable


def compose_on_shelf(
    catalog_img: Image.Image,
    shelf_bg: Image.Image,
    out_size: int = 384,
    rng: np.random.Generator | None = None,
    fg_scale_range=(0.76, 0.90),
):
    """Paste foreground product onto a random patch of a real shelf background,
    strictly preserving aspect ratio. Returns (sim_pil, edit_mask_pil, fg_alpha_canvas).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    fg_rgb, fg_alpha = segment_white_bg_foreground(catalog_img)
    fh, fw, _ = fg_rgb.shape

    # Random crop of shelf background
    bg_arr = np.asarray(shelf_bg.convert("RGB"))
    bh, bw, _ = bg_arr.shape
    crop_sz = int(min(bh, bw) * rng.uniform(0.35, 0.85))
    crop_sz = max(64, min(crop_sz, bh, bw))
    y0 = int(rng.integers(0, max(1, bh - crop_sz + 1)))
    x0 = int(rng.integers(0, max(1, bw - crop_sz + 1)))
    bg_crop = cv2.resize(
        bg_arr[y0 : y0 + crop_sz, x0 : x0 + crop_sz],
        (out_size, out_size),
        interpolation=cv2.INTER_CUBIC,
    ).astype(np.float32)

    # Mildly darken/blur background so foreground product stands out naturally
    bg_blur = int(rng.choice([0, 3, 5, 7]))
    if bg_blur > 0:
        bg_crop = cv2.GaussianBlur(bg_crop, (bg_blur, bg_blur), 0)
    bg_crop = np.clip(bg_crop * rng.uniform(0.70, 1.05), 0, 255)

    # Fit foreground STRICTLY preserving aspect ratio
    fill_ratio = float(rng.uniform(*fg_scale_range))
    scale = (out_size * fill_ratio) / float(max(fw, fh))
    nw = max(8, int(round(fw * scale)))
    nh = max(8, int(round(fh * scale)))
    fg_r = cv2.resize(fg_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC).astype(np.float32)
    al_r = cv2.resize(fg_alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # Simulate gentle store illumination gradient & white-balance shift
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
    ang = float(rng.uniform(0, 2 * np.pi))
    grad = ((xx / max(nw, 1) - 0.5) * np.cos(ang) + (yy / max(nh, 1) - 0.5) * np.sin(ang))
    illum_gain = 1.0 + grad * float(rng.uniform(0.08, 0.24))
    wb = np.array([
        rng.uniform(0.92, 1.08),
        rng.uniform(0.94, 1.04),
        rng.uniform(0.88, 1.08),
    ], dtype=np.float32)
    brightness = float(rng.uniform(0.82, 1.06))
    fg_lit = np.clip(fg_r * illum_gain[:, :, None] * wb[None, None, :] * brightness, 0, 255)

    # Mild placement jitter inside canvas without clipping product
    max_ox = max(0, out_size - nw)
    max_oy = max(0, out_size - nh)
    ox = int(max_ox * rng.uniform(0.35, 0.65))
    oy = int(max_oy * rng.uniform(0.35, 0.70))

    canvas = bg_crop.copy()
    alpha_canvas = np.zeros((out_size, out_size), dtype=np.float32)
    alpha_canvas[oy : oy + nh, ox : ox + nw] = al_r

    # Subtle contact shadow under/around product
    shadow = cv2.GaussianBlur(alpha_canvas, (15, 15), 5.0)
    shadow = np.roll(shadow, shift=min(6, max(2, out_size // 64)), axis=0)
    canvas = canvas * (1.0 - 0.28 * shadow[:, :, None])

    a3 = al_r[:, :, None]
    canvas[oy : oy + nh, ox : ox + nw] = (
        a3 * fg_lit + (1.0 - a3) * canvas[oy : oy + nh, ox : ox + nw]
    )

    sim_uint8 = np.clip(canvas, 0, 255).astype(np.uint8)
    edit_mask = compute_text_protect_mask(sim_uint8, alpha_canvas)
    return Image.fromarray(sim_uint8), Image.fromarray(edit_mask, mode="L"), alpha_canvas
