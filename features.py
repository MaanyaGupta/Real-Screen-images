"""
features.py
------------
Hand-crafted feature extraction for "real photo" vs "photo of a screen" detection.

Feature set was trimmed via ablation (ablate_features.py): of 7 candidate
additions, only local_color_range and gradient_entropy showed a real,
individually-positive contribution. brightness_uniformity, power_law_slope,
power_law_residual, rgb_correlation, and texture_regularity were tested and
dropped -- they didn't improve accuracy on their own and add latency/noise
without a clear justification for keeping them.

All functions take a BGR uint8 image (as loaded by cv2.imread) and return floats.
"""

import cv2
import numpy as np


def _to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _resize_max(img, max_side=512):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _fft_peakiness(gray):
    """
    Peakiness, not raw energy: moire is a few narrow, tall spikes;
    broadband natural texture (fabric, foliage, brick) spreads energy more
    evenly across the same band. KNOWN LIMITATION (confirmed via error
    diagnosis): still the single largest remaining error driver, since it
    conflates moire with genuinely periodic real-world texture and misses
    screens with no visible pixel grid (matte displays, dim/muted content).
    """
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag_log = np.log1p(np.abs(fshift))

    h, w = mag_log.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mid_mask = (dist >= (0.04 * max(h, w))) & (dist < (0.45 * max(h, w)))

    mid_vals = mag_log[mid_mask]
    median = np.median(mid_vals)
    mad = np.median(np.abs(mid_vals - median)) + 1e-6

    k = max(int(0.005 * mid_vals.size), 5)
    top_k_mean = np.sort(mid_vals)[-k:].mean()

    peakiness = (top_k_mean - median) / mad
    energy_ratio = mag_log[mid_mask].sum() / (mag_log.sum() + 1e-6)
    return peakiness, energy_ratio


def fft_features(gray):
    """Dual-scale grayscale FFT peakiness/energy (moire detection)."""
    peak_full, energy_full = _fft_peakiness(gray)
    small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
    peak_half, energy_half = _fft_peakiness(small)
    return {
        "fft_peak_score": float(max(peak_full, peak_half)),
        "fft_high_freq_ratio": float(max(energy_full, energy_half)),
    }


def sharpness_features(gray):
    """Micro-contrast: global sharpness + local-block uniformity of sharpness."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    lap_var_global = lap.var()

    h, w = gray.shape
    block = 32
    local_vars = []
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            local_vars.append(lap[y:y + block, x:x + block].var())
    local_vars = np.array(local_vars) + 1e-6
    local_uniformity = local_vars.std() / (local_vars.mean() + 1e-6)

    return {
        "lap_var_global": float(np.log1p(lap_var_global)),
        "lap_local_uniformity": float(local_uniformity),
    }


def color_features(img):
    """Saturation, highlight/shadow ratios, clipping, colorfulness."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_, v_ = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)

    sat_mean, sat_std = s_.mean(), s_.std()
    highlight_ratio = float(np.mean(v_ > 245))
    shadow_ratio = float(np.mean(v_ < 8))

    b, g, r = img[..., 0].astype(np.int16), img[..., 1].astype(np.int16), img[..., 2].astype(np.int16)
    clipped = (b >= 253) | (g >= 253) | (r >= 253) | (b <= 2) | (g <= 2) | (r <= 2)
    clip_ratio = float(clipped.mean())

    rg = r.astype(np.float32) - g.astype(np.float32)
    yb = 0.5 * (r.astype(np.float32) + g.astype(np.float32)) - b.astype(np.float32)
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    return {
        "sat_mean": float(sat_mean), "sat_std": float(sat_std),
        "highlight_ratio": highlight_ratio, "shadow_ratio": shadow_ratio,
        "clip_ratio": clip_ratio, "colorfulness": colorfulness,
    }


def noise_feature(gray):
    med = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    return {"noise_std": float((gray - med).std())}


def edge_feature(gray):
    edges = cv2.Canny(gray.astype(np.uint8), 80, 160)
    return {"edge_density": float(np.mean(edges > 0))}


def chroma_fft_features(img_bgr):
    """
    Chroma-channel (Cr/Cb) FFT peakiness: LCD/OLED subpixel-stripe moire.
    Same known limitation as fft_features -- the single largest error
    driver per diagnosis, for the same underlying reason.
    """
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]

    def midband_peak(channel):
        f = np.fft.fftshift(np.fft.fft2(channel))
        mag = np.log1p(np.abs(f))
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        mid_mask = (dist >= 0.04 * max(h, w)) & (dist < 0.45 * max(h, w))
        vals = mag[mid_mask]
        median = np.median(vals)
        mad = np.median(np.abs(vals - median)) + 1e-6
        k = max(int(0.005 * vals.size), 5)
        top_k_mean = np.sort(vals)[-k:].mean()
        return float((top_k_mean - median) / mad)

    return {"chroma_fft_peak": max(midband_peak(cr), midband_peak(cb))}


def focus_gradient_feature(gray):
    """Spatial coherence of local sharpness (depth-of-field proxy)."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    block = 32
    h, w = gray.shape
    grid_h, grid_w = h // block, w // block
    sharpness_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    for i in range(grid_h):
        for j in range(grid_w):
            sharpness_map[i, j] = lap[i * block:(i + 1) * block, j * block:(j + 1) * block].var()

    if sharpness_map.size < 4:
        return {"focus_gradient_strength": 0.0}

    gy, gx = np.gradient(sharpness_map)
    grad_mag = np.sqrt(gy ** 2 + gx ** 2)
    norm = sharpness_map.mean() + 1e-6
    return {"focus_gradient_strength": float(grad_mag.mean() / norm)}


def double_compression_feature(img_bgr):
    """
    Double-JPEG-compression signature: re-save at a few quality levels and
    measure how irregularly the image degrades. Single-compressed images
    degrade smoothly; already-compressed images are more "brittle".
    """
    small = cv2.resize(img_bgr, (160, 160), interpolation=cv2.INTER_AREA)
    gray = _to_gray(small)
    diffs = []
    for q in (55, 75, 95):
        ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            continue
        decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        diffs.append(np.mean(np.abs(gray - _to_gray(decoded))))

    if len(diffs) < 2:
        return {"dq_signature": 0.0}

    deltas = np.diff(np.array(diffs))
    irregularity = float(np.std(deltas) / (np.mean(np.abs(deltas)) + 1e-6))
    return {"dq_signature": irregularity}


def local_color_range_feature(img_bgr):
    """Local hue diversity -- real scenes vary more than a single rendered screen image."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0].astype(np.float32)
    block = 32
    h, w = hue.shape[:2]
    ranges = []
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            patch = hue[y:y + block, x:x + block]
            ranges.append(patch.max() - patch.min())
    if len(ranges) < 4:
        return {"local_color_range": 0.0}
    return {"local_color_range": float(np.mean(ranges))}


def gradient_entropy_feature(gray):
    """Edge orientation entropy -- screens skew toward axis-aligned UI/bezel edges."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.arctan2(gy, gx)

    mask = mag > np.percentile(mag, 50)
    if mask.sum() < 10:
        return {"gradient_entropy": 0.0}

    hist, _ = np.histogram(angle[mask], bins=36, range=(-np.pi, np.pi), weights=mag[mask])
    hist = hist / (hist.sum() + 1e-6)
    hist = hist[hist > 0]
    return {"gradient_entropy": float(-np.sum(hist * np.log2(hist)))}


# Canonical feature order, used everywhere
FEATURE_NAMES = [
    "fft_peak_score", "fft_high_freq_ratio",
    "lap_var_global", "lap_local_uniformity",
    "sat_mean", "sat_std", "highlight_ratio", "shadow_ratio", "clip_ratio", "colorfulness",
    "noise_std",
    "edge_density",
    "chroma_fft_peak",
    "focus_gradient_strength",
    "dq_signature",
    "local_color_range",
    "gradient_entropy",
]


def extract_features(img_bgr):
    img_bgr = _resize_max(img_bgr, 512)
    gray = _to_gray(img_bgr)

    feats = {}
    feats.update(fft_features(gray))
    feats.update(chroma_fft_features(img_bgr))
    feats.update(sharpness_features(gray))
    feats.update(color_features(img_bgr))
    feats.update(noise_feature(gray))
    feats.update(edge_feature(gray))
    feats.update(focus_gradient_feature(gray))
    feats.update(double_compression_feature(img_bgr))
    feats.update(local_color_range_feature(img_bgr))
    feats.update(gradient_entropy_feature(gray))
    return feats


def extract_feature_vector(img_bgr):
    d = extract_features(img_bgr)
    return np.array([d[name] for name in FEATURE_NAMES], dtype=np.float64)


def extract_from_path(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return extract_feature_vector(img)