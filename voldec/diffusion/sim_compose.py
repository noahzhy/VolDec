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

    # Edge-barrier closure so pure-white boxes (e.g., white skincare cartons) do NOT
    # get flood-filled transparent through thin bright borders.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    barrier = ((raw > 0) | (edges > 0)).astype(np.uint8)
    barrier = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # Flood-fill from image borders on the inverse mask so white pixels INSIDE the
    # product (e.g. white packaging, diapers, labels) stay fully opaque!
    inv = (barrier == 0).astype(np.uint8)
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


def compose_on_shelf_v2(
    catalog_img: Image.Image,
    shelf_bg: Image.Image,
    out_size: int = 256,
    rng: np.random.Generator | None = None,
    is_flavor: bool = False,
):
    """Diverse pose, perspective, store lighting, glare & sensor compositor for Diffusion v2.

    Directly fixes the lack of view/angle/lighting diversity observed in v1:
    - Random in-plane rotation (-8..+8 deg) & 3D-like perspective/trapezoid tilt (±6%)
    - Varied framing scale (0.66..0.92) & optional bottom shelf-lip occlusion (p=0.25)
    - Strong directional overhead/side lighting gradient + fluorescent specular reflection band
    - Realistic store color-temperature shift (gentler for Flavor to protect scent hues)
    - Subtle lens blur (p=0.30) & sensor grain
    """
    if rng is None:
        rng = np.random.default_rng(42)

    fg_rgb, fg_alpha = segment_white_bg_foreground(catalog_img)
    fh, fw, _ = fg_rgb.shape

    # Pad foreground slightly before rotation/perspective warp so corners never clip
    pad = max(12, int(0.14 * max(fw, fh)))
    fg_p = cv2.copyMakeBorder(fg_rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    al_p = cv2.copyMakeBorder(fg_alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    ph, pw = al_p.shape

    # 1. Diverse rotation & 3D-like perspective tilt (simulates俯拍/仰拍/斜拍)
    angle = float(rng.uniform(-8.0, 8.0))
    M_rot = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), angle, 1.0)
    fg_p = cv2.warpAffine(fg_p, M_rot, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    al_p = cv2.warpAffine(al_p, M_rot, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    warp_frac = 0.06
    dw, dh = warp_frac * fw, warp_frac * fh
    src = np.array([[pad, pad], [pad + fw, pad], [pad + fw, pad + fh], [pad, pad + fh]], dtype=np.float32)
    dst = src + np.array([
        [rng.uniform(-dw, dw), rng.uniform(-dh, dh)],
        [rng.uniform(-dw, dw), rng.uniform(-dh, dh)],
        [rng.uniform(-dw, dw), rng.uniform(-dh, dh)],
        [rng.uniform(-dw, dw), rng.uniform(-dh, dh)],
    ], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    fg_p = cv2.warpPerspective(fg_p, H, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    al_p = cv2.warpPerspective(al_p, H, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    ys, xs = np.where(al_p > 0.25)
    if len(xs) > 100:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        fg_rgb, fg_alpha = fg_p[y0:y1, x0:x1], al_p[y0:y1, x0:x1]
        fh, fw = fg_alpha.shape

    # 2. Random crop of real shelf background
    bg_arr = np.asarray(shelf_bg.convert("RGB"))
    bh, bw, _ = bg_arr.shape
    crop_sz = max(64, min(int(min(bh, bw) * rng.uniform(0.30, 0.90)), bh, bw))
    by0 = int(rng.integers(0, max(1, bh - crop_sz + 1)))
    bx0 = int(rng.integers(0, max(1, bw - crop_sz + 1)))
    bg_crop = cv2.resize(bg_arr[by0 : by0 + crop_sz, bx0 : bx0 + crop_sz], (out_size, out_size), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    bg_blur = int(rng.choice([0, 3, 5, 7]))
    if bg_blur > 0:
        bg_crop = cv2.GaussianBlur(bg_crop, (bg_blur, bg_blur), 0)
    bg_crop = np.clip(bg_crop * rng.uniform(0.55, 1.15), 0, 255)

    # 3. Fit foreground preserving warped aspect ratio with diverse framing
    fill_ratio = float(rng.uniform(0.66, 0.92))
    scale = (out_size * fill_ratio) / float(max(fw, fh))
    nw = max(8, int(round(fw * scale)))
    nh = max(8, int(round(fh * scale)))
    fg_r = cv2.resize(fg_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC).astype(np.float32)
    al_r = cv2.resize(fg_alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # 4. Rich store lighting: directional gradient + specular highlight band + color temp
    yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
    ang = float(rng.uniform(0, 2 * np.pi))
    xn = xx / max(nw, 1) - 0.5
    yn = yy / max(nh, 1) - 0.5
    grad = xn * np.cos(ang) + yn * np.sin(ang)
    illum = 1.0 + grad * float(rng.uniform(0.15, 0.38))

    if is_flavor:
        wb = np.array([rng.uniform(0.95, 1.05), rng.uniform(0.96, 1.04), rng.uniform(0.93, 1.05)], dtype=np.float32)
        brightness = float(rng.uniform(0.84, 1.08))
    else:
        wb = np.array([rng.uniform(0.86, 1.16), rng.uniform(0.90, 1.08), rng.uniform(0.82, 1.18)], dtype=np.float32)
        brightness = float(rng.uniform(0.72, 1.15))

    fg_lit = fg_r * illum[:, :, None] * wb[None, None, :] * brightness

    # Soft fluorescent specular highlight streak (p=0.55)
    if rng.random() < 0.55:
        s_ang = float(rng.uniform(-0.8, 0.8))
        pos = float(rng.uniform(-0.35, 0.35))
        width = float(rng.uniform(0.06, 0.16))
        dist_band = (xn * np.cos(s_ang) + yn * np.sin(s_ang)) - pos
        glare_amp = float(rng.uniform(18.0, 42.0 if not is_flavor else 28.0))
        glare = glare_amp * np.exp(-0.5 * (dist_band / width) ** 2)
        fg_lit = fg_lit + glare[:, :, None]

    fg_lit = np.clip(fg_lit, 0, 255)

    # 5. Placement jitter + optional subtle shelf-lip occlusion
    max_ox = max(0, out_size - nw)
    max_oy = max(0, out_size - nh)
    ox = int(max_ox * rng.uniform(0.20, 0.80))
    oy = int(max_oy * rng.uniform(0.25, 0.78))

    canvas = bg_crop.copy()
    alpha_canvas = np.zeros((out_size, out_size), dtype=np.float32)
    alpha_canvas[oy : oy + nh, ox : ox + nw] = al_r

    shadow = cv2.GaussianBlur(alpha_canvas, (17, 17), 5.5)
    shadow = np.roll(shadow, shift=min(8, max(3, out_size // 48)), axis=0)
    canvas = canvas * (1.0 - float(rng.uniform(0.22, 0.42)) * shadow[:, :, None])

    a3 = al_r[:, :, None]
    canvas[oy : oy + nh, ox : ox + nw] = a3 * fg_lit + (1.0 - a3) * canvas[oy : oy + nh, ox : ox + nw]

    if rng.random() < 0.25:
        lip_h = int(out_size * rng.uniform(0.03, 0.07))
        lip_tone = float(rng.uniform(140, 210))
        canvas[out_size - lip_h :, :] = 0.25 * canvas[out_size - lip_h :, :] + 0.75 * lip_tone

    # 6. Mild lens blur & sensor grain
    if rng.random() < 0.30:
        canvas = cv2.GaussianBlur(canvas, (3, 3), float(rng.uniform(0.4, 0.9)))
    grain_sigma = float(rng.uniform(1.5, 5.5))
    canvas = canvas + rng.normal(0.0, grain_sigma, canvas.shape).astype(np.float32)

    sim_uint8 = np.clip(canvas, 0, 255).astype(np.uint8)
    edit_mask = compute_text_protect_mask(sim_uint8, alpha_canvas)
    return Image.fromarray(sim_uint8), Image.fromarray(edit_mask, mode="L"), alpha_canvas
