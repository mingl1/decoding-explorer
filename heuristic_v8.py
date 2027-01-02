"""Numba-accelerated Exact-K 2.0 heuristic classifier (lr_v8 & lr_v9) with:
  - Unsupervised per-channel chromatic shift alignment (lr_v9)
  - Local per-tile K_c(r) & squared-distance r^2 LUT (zero sqrt in 29-px disk inner loop)
  - Active-neighbor compaction & fused Numba prep / asinh / inline GMM+qnorm scoring
  - Stage-2 linear abstention head (abstain_v8 75f / abstain_v9 144f bounded+top2+worst-cycle)

100% non-neural, channel-count agnostic (arbitrary C), cycle-count agnostic (arbitrary T),
permutation-equivariant, zero protein keys at inference.
"""

import json
import math
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import psutil
from numba import njit, prange
from scipy.spatial import cKDTree

import heuristic_numba as _hnb

_V8_JSON_PATH = Path(__file__).with_name("heuristic_lr_v8.json")
_V9_JSON_PATH = Path(__file__).with_name("heuristic_lr_v9.json")


def _resolve_model_json(version: str) -> Path:
    filename = "heuristic_lr_v9.json" if version == "lr_v9" else "heuristic_lr_v8.json"
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "decoders" / filename)
        candidates.append(Path(meipass) / filename)
    root = Path(__file__).resolve().parent
    candidates.append(root / "assets" / "decoders" / filename)
    candidates.append(_V9_JSON_PATH if version == "lr_v9" else _V8_JSON_PATH)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]

_LUT_N = 241
_LUT_MAX_R = 12.0
_LUT_INV_DR = (_LUT_N - 1) / _LUT_MAX_R

_LUT_R2_N = 1025
_LUT_MAX_R2 = 144.0
_LUT_INV_DR2 = (_LUT_R2_N - 1) / _LUT_MAX_R2
_LUT_R2_RS = np.sqrt(np.linspace(0.0, _LUT_MAX_R2, _LUT_R2_N, dtype=np.float32))

_DISK29 = np.array(
    [(dx, dy) for dy in range(-3, 4) for dx in range(-3, 4) if dx * dx + dy * dy <= 9],
    dtype=np.float32,
)
_DX29 = np.ascontiguousarray(_DISK29[:, 0])
_DY29 = np.ascontiguousarray(_DISK29[:, 1])
_IDX_3X3 = np.ascontiguousarray(
    np.flatnonzero((np.abs(_DX29) <= 1.0) & (np.abs(_DY29) <= 1.0)).astype(np.int32)
)
_ANG12 = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
_WX12 = np.ascontiguousarray((3.5 * np.cos(_ANG12)).astype(np.float32))
_WY12 = np.ascontiguousarray((3.5 * np.sin(_ANG12)).astype(np.float32))
_ANG8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
_HX8 = np.ascontiguousarray((5.0 * np.cos(_ANG8)).astype(np.float32))
_HY8 = np.ascontiguousarray((5.0 * np.sin(_ANG8)).astype(np.float32))

_LOG1P_U16 = np.log1p(np.arange(65536, dtype=np.float32))

_MODEL_CACHE: dict[str, dict] = {}


def load_v8_model(version: str = "lr_v8") -> dict:
    if version in _MODEL_CACHE:
        return _MODEL_CACHE[version]
    path = _resolve_model_json(version)
    raw = json.loads(path.read_text(encoding="utf-8"))
    base_cols = list(raw["base_cols"])
    key_cols = list(raw["key_cols"])
    base_pos = {c: i for i, c in enumerate(base_cols)}
    n_base = len(base_cols)
    n_key = len(key_cols)
    w_all = np.asarray(raw["weights"], dtype=np.float32)
    key_idx = np.array([base_pos[c] for c in key_cols], dtype=np.int32)

    ah = raw["abstention_head"]
    unc_cols = list(ah["unc_cols"])
    unc_idx = np.array([base_pos[c] for c in unc_cols], dtype=np.int32)
    unc_only_cols = [c for c in unc_cols if c not in key_cols]
    unc_only_idx = np.array([base_pos[c] for c in unc_only_cols], dtype=np.int32)
    key_pos = {c: i for i, c in enumerate(key_cols)}
    uo_pos = {c: i for i, c in enumerate(unc_only_cols)}
    unc_from_key = np.array([1 if c in key_pos else 0 for c in unc_cols], dtype=np.int8)
    unc_src_slot = np.array(
        [key_pos[c] if c in key_pos else uo_pos[c] for c in unc_cols], dtype=np.int32
    )

    unc_pos = {c: i for i, c in enumerate(unc_cols)}
    abstain_type = str(ah.get("type", "logistic_regression_oof"))
    t2_cols = list(ah.get("top2_cols", []))
    wcyc_cols = list(ah.get("wcyc_cols", []))
    t2_idx = np.array([unc_pos[c] for c in t2_cols], dtype=np.int32)
    wcyc_idx = np.array([unc_pos[c] for c in wcyc_cols], dtype=np.int32)
    wcyc_sign = np.array([-1.0 if c == "fit_r" else 1.0 for c in wcyc_cols], dtype=np.float64)

    mu = np.asarray(ah["mu"], dtype=np.float64)
    sd = np.asarray(ah["sd"], dtype=np.float64)
    w = np.asarray(ah["weights"], dtype=np.float64)
    b = float(ah["bias"])
    inv_sd_w = np.ascontiguousarray(w / sd, dtype=np.float64)
    b_adj = float(b - float(np.dot(mu, inv_sd_w)))

    entry = {
        "version": version,
        "chromatic_shift_align": bool(raw.get("chromatic_shift_align", False)),
        "n_base": n_base,
        "n_key": n_key,
        "w_base": np.ascontiguousarray(w_all[:n_base], dtype=np.float32),
        "w_rel": np.ascontiguousarray(w_all[n_base : n_base + n_key], dtype=np.float32),
        "w_marg": np.ascontiguousarray(w_all[n_base + n_key :], dtype=np.float32),
        "w_temp": np.ascontiguousarray(w_all[81:92], dtype=np.float32),
        "bias": float(raw["bias"]),
        "key_idx": key_idx,
        "unc_idx": unc_idx,
        "unc_only_idx": unc_only_idx,
        "unc_from_key": unc_from_key,
        "unc_src_slot": unc_src_slot,
        "n_unc": len(unc_cols),
        "n_unc_only": len(unc_only_cols),
        "abstain_type": abstain_type,
        "abstain_mu": mu,
        "abstain_sd": sd,
        "abstain_w": w,
        "abstain_b": b,
        "abstain_inv_sd_w": inv_sd_w,
        "abstain_b_adj": b_adj,
        "t2_idx": t2_idx,
        "wcyc_idx": wcyc_idx,
        "wcyc_sign": wcyc_sign,
        "thr_747": float(ah.get("recommended_thr_747flt", ah["recommended_thr_705flt"])),
        "thr_705": float(ah["recommended_thr_705flt"]),
        "thr_650": float(ah["recommended_thr_650flt"]),
        "thr_600": float(ah["recommended_thr_600flt"]),
    }
    _MODEL_CACHE[version] = entry
    return entry


def load_v9_model() -> dict:
    return load_v8_model("lr_v9")


def _ring_offsets(r_lo: float, r_hi: float):
    rad = int(np.ceil(r_hi))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    dist = np.hypot(xx, yy)
    m = (dist >= r_lo) & (dist <= r_hi)
    ys, xs = np.nonzero(m)
    return (ys - rad).astype(np.int32), (xs - rad).astype(np.int32), np.float32(1.0 / max(int(m.sum()), 1))


def _fit_qnorm_params(values: np.ndarray, qlo: float = 15.0, qhi: float = 88.0) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return 0.0, 1.0
    step = max(arr.size // 8000, 1)
    lo, hi = np.percentile(arr[::step], (qlo, qhi))
    return float(lo), 1.0 / max(float(hi - lo), 1e-6)


def _qnorm_fast(values: np.ndarray, qlo: float = 15.0, qhi: float = 88.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, inv_span = _fit_qnorm_params(arr, qlo=qlo, qhi=qhi)
    return ((arr - np.float32(lo)) * np.float32(inv_span)).astype(np.float32, copy=False)


def _fit_gmm_params(
    arr: np.ndarray,
    prior_on: float = 0.25,
    n_iter: int = 12,
    already_strided: bool = False,
):
    if already_strided:
        s = np.asarray(arr, dtype=np.float64)
    else:
        step = max(arr.size // 12000, 1)
        s = np.asarray(arr[::step], dtype=np.float64)
    if float(np.var(s)) < 1e-10:
        return None
    mu0 = float(np.percentile(s, max(100.0 * (1.0 - prior_on) * 0.5, 5.0)))
    mu1 = float(np.percentile(s, min(100.0 * (1.0 - prior_on * 0.45), 98.0)))
    var0 = max(float(np.var(s)) * 0.25, 1e-4)
    var1 = max(float(np.var(s)) * 0.25, 1e-4)
    pi1 = float(np.clip(prior_on, 0.05, 0.90))
    for _ in range(n_iter):
        lp0 = -0.5 * np.log(var0) - 0.5 * ((s - mu0) ** 2) / var0 + np.log(max(1.0 - pi1, 1e-6))
        lp1 = -0.5 * np.log(var1) - 0.5 * ((s - mu1) ** 2) / var1 + np.log(max(pi1, 1e-6))
        m = np.maximum(lp0, lp1)
        e0 = np.exp(lp0 - m)
        e1 = np.exp(lp1 - m)
        r1 = e1 / (e0 + e1 + 1e-12)
        r0 = 1.0 - r1
        w0 = float(r0.sum()) + 1e-6
        w1 = float(r1.sum()) + 1e-6
        mu0 = float((r0 * s).sum() / w0)
        mu1 = float((r1 * s).sum() / w1)
        var0 = max(float((r0 * (s - mu0) ** 2).sum() / w0), 1e-4)
        var1 = max(float((r1 * (s - mu1) ** 2).sum() / w1), 1e-4)
        pi1 = float(np.clip(0.8 * (w1 / (w0 + w1)) + 0.2 * prior_on, 0.05, 0.90))
        if mu0 > mu1:
            mu0, mu1 = mu1, mu0
            var0, var1 = var1, var0
            pi1 = 1.0 - pi1
    c_diff = np.float32(
        (np.log(max(pi1, 1e-6)) - 0.5 * np.log(var1))
        - (np.log(max(1.0 - pi1, 1e-6)) - 0.5 * np.log(var0))
    )
    return (
        np.float32(mu0),
        np.float32(mu1),
        np.float32(-0.5 / var0),
        np.float32(-0.5 / var1),
        c_diff,
        np.float32(1.0 / np.sqrt(var0)),
    )


def _estimate_chromatic_shift_fast(
    pl: np.ndarray, xy32: np.ndarray, xi: np.ndarray, yi: np.ndarray, ni16: np.ndarray
) -> tuple[float, float]:
    """Fast, 100% unsupervised, permutation-equivariant per-channel chromatic shift (dx, dy) in px."""
    h, w = pl.shape
    n = len(xy32)
    if n < 30 or h < 20 or w < 20:
        return 0.0, 0.0
    step = max(n // 40000, 1)
    sub = np.arange(0, n, step, dtype=np.int32)
    bg_sample = pl[:: max(h // 256, 1), :: max(w // 256, 1)]
    pos = bg_sample[bg_sample > 0]
    if pos.size < 32:
        return 0.0, 0.0
    bg = float(np.percentile(pos, 10))
    xi_s, yi_s = xi[sub], yi[sub]
    raw_s = pl[yi_s, xi_s].astype(np.float32)
    exc_sub = raw_s - bg
    thr_on = float(np.percentile(exc_sub, 80))
    thr_off = float(np.percentile(exc_sub, 55))
    x_s, y_s = xy32[sub, 0], xy32[sub, 1]
    in_b = (x_s >= 10.0) & (x_s < w - 10.0) & (y_s >= 10.0) & (y_s < h - 10.0)
    k_chk = min(8, ni16.shape[1])
    if k_chk > 0:
        nbr_s = ni16[sub, :k_chk]
        nbr_exc = pl[yi[nbr_s], xi[nbr_s]].astype(np.float32) - bg
        nbr_off = (nbr_exc <= thr_off).all(axis=1)
    else:
        nbr_off = np.ones(len(sub), dtype=bool)
    iso = in_b & (exc_sub >= thr_on) & (raw_s < 58000.0) & nbr_off
    idx_iso = sub[iso]
    if len(idx_iso) < 15:
        return 0.0, 0.0
    rng = np.random.default_rng(0)
    sel = rng.choice(idx_iso, size=min(350, len(idx_iso)), replace=False)
    offs = np.arange(-4, 5, dtype=np.int32)
    dy_g, dx_g = np.meshgrid(offs, offs, indexing="ij")
    dxs = []
    dys = []
    for bi in sel:
        bx, by = float(xy32[bi, 0]), float(xy32[bi, 1])
        ix0, iy0 = int(round(bx)), int(round(by))
        patch = pl[iy0 - 4 : iy0 + 5, ix0 - 4 : ix0 + 5].astype(np.float32) - bg
        if float(patch.min()) <= -bg + 0.5:
            continue
        np.maximum(patch, 0.0, out=patch)
        s = float(patch.sum())
        if s > 100.0:
            cx = float((patch * (ix0 + dx_g)).sum() / s)
            cy = float((patch * (iy0 + dy_g)).sum() / s)
            dxs.append(cx - bx)
            dys.append(cy - by)
    if len(dxs) < 10:
        return 0.0, 0.0
    return float(np.clip(np.median(dxs), -1.5, 1.5)), float(np.clip(np.median(dys), -1.5, 1.5))


def _align_plane_chromatic(
    pl: np.ndarray,
    xy32: np.ndarray,
    xi: np.ndarray,
    yi: np.ndarray,
    ni16: np.ndarray,
    has_zero_border_override: bool | None = None,
    pad_src: np.ndarray | None = None,
    pad_top: int = 0,
) -> np.ndarray:
    dx, dy = _estimate_chromatic_shift_fast(pl, xy32, xi, yi, ni16)
    if dx * dx + dy * dy < 0.0025:
        return pl
    h, w = pl.shape
    if has_zero_border_override is None:
        st = max(min(h, w) // 128, 1)
        has_zero_border = (
            float(pl[0, ::st].min()) <= 0.0
            or float(pl[h - 1, ::st].min()) <= 0.0
            or float(pl[::st, 0].min()) <= 0.0
            or float(pl[::st, w - 1].min()) <= 0.0
        )
    else:
        has_zero_border = bool(has_zero_border_override)
    M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    src = pad_src if pad_src is not None else pl
    sh, sw = src.shape
    border_mode = cv2.BORDER_CONSTANT if has_zero_border else cv2.BORDER_REPLICATE
    warped = cv2.warpAffine(
        src, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=border_mode, borderValue=0
    )
    if pad_src is not None and (pad_top > 0 or sh > h):
        return np.ascontiguousarray(warped[pad_top : pad_top + h, :])
    return warped


def _debleed_nb(raw_sig, nbr_sum, grid_n, cell_groups, off_mask=None, shrink=250.0, max_beta=0.95):
    n = len(raw_sig)
    has_off = off_mask is not None and int(off_mask.sum()) >= 200
    if has_off:
        mg = off_mask
    else:
        step = max(n // 25_000, 1)
        mg = raw_sig <= float(np.percentile(raw_sig[::step], 65))
    xg, yg = nbr_sum[mg], raw_sig[mg]
    xc_g = xg - float(xg.mean())
    denom_g = float(np.dot(xc_g, xc_g))
    if denom_g < 1e-6:
        z = np.zeros(n, dtype=np.float32)
        return raw_sig.astype(np.float32), z, z
    beta_g = float(np.clip(np.dot(xc_g, yg - float(yg.mean())) / (denom_g + 1e-6), 0.0, max_beta))
    if grid_n <= 1 or cell_groups is None:
        bl = (beta_g * nbr_sum).astype(np.float32)
        return (raw_sig - bl).astype(np.float32), bl, np.full(n, beta_g, dtype=np.float32)
    order, offsets, fu, fv, b_idx, grid_nx = cell_groups
    dummy_off = off_mask if has_off else np.zeros(1, dtype=np.bool_)
    bg = _hnb.fit_beta_grid_nb(
        raw_sig, nbr_sum, order, offsets, has_off, dummy_off,
        np.float32(beta_g), grid_nx, np.float32(shrink), np.float32(max_beta),
    )
    return _hnb.apply_debleed_grid_nb(raw_sig, nbr_sum, bg, grid_nx, b_idx, fu, fv)


def _v4s_grid_size(h: int, w: int, grid_n: int | None = None) -> int:
    if grid_n is not None:
        return int(grid_n)
    return int(np.clip(round(max(h, w) / 600.0), 6, 20))


def _build_cell_groups(xy: np.ndarray, h: int, w: int, grid_n: int, grid_ny: int | None = None):
    g_nx = int(grid_n)
    g_ny = int(grid_n if grid_ny is None else grid_ny)
    if g_nx < 2 or g_ny < 2:
        return None
    cell_h = max(h / float(g_ny), 1.0)
    cell_w = max(w / float(g_nx), 1.0)
    gx_i = np.clip((xy[:, 0] / cell_w).astype(np.int32), 0, g_nx - 1)
    gy_i = np.clip((xy[:, 1] / cell_h).astype(np.int32), 0, g_ny - 1)
    cell_id = gy_i * g_nx + gx_i
    order = np.argsort(cell_id, kind="mergesort")
    counts = np.bincount(cell_id, minlength=g_ny * g_nx)
    offsets = np.zeros(g_ny * g_nx + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    u = np.clip(xy[:, 0] / cell_w - 0.5, 0.0, g_nx - 1.0001).astype(np.float32)
    v = np.clip(xy[:, 1] / cell_h - 0.5, 0.0, g_ny - 1.0001).astype(np.float32)
    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    fu = u - u0
    fv = v - v0
    b_idx = v0 * g_nx + u0
    return order, offsets, fu, fv, b_idx, g_nx


_R_GRID = np.array(
    [0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.5, 10.0, 11.5], dtype=np.float32
)
_LUT_RS = np.linspace(0.0, _LUT_MAX_R, _LUT_N, dtype=np.float32)
_K_FALLBACK = np.array(
    [1.0, 1.0, 0.91, 0.75, 0.66, 0.50, 0.32, 0.14, 0.06, 0.02, 0.0, 0.0, 0.0], dtype=np.float32
)


def _estimate_K_radial_subset(
    pl: np.ndarray,
    bg_g: np.ndarray,
    xy32: np.ndarray,
    ni16: np.ndarray,
    exc_all: np.ndarray,
    pl_c_all: np.ndarray,
    sub_idx: np.ndarray,
    sat_thr: float = 60000.0,
    max_samples: int = 450,
    min_beads: int = 25,
):
    h, w = pl.shape
    gh, gw = bg_g.shape
    if len(sub_idx) < min_beads:
        return None
    # Fast strided cap for large tiles (preserves distribution while cutting tile gather 20x!)
    if len(sub_idx) > 8000:
        sub_s = sub_idx[:: max(len(sub_idx) // 8000, 1)]
    else:
        sub_s = sub_idx
    exc_s = exc_all[sub_s]
    thr_on = float(np.percentile(exc_s, 78))
    thr_off = float(np.percentile(exc_s, 55))
    x_s = xy32[sub_s, 0]
    y_s = xy32[sub_s, 1]
    in_b = (x_s >= 12) & (x_s < w - 12) & (y_s >= 12) & (y_s < h - 12)
    k_chk = min(12, ni16.shape[1])
    if k_chk > 0:
        nbr_off = (exc_all[ni16[sub_s, :k_chk]] <= thr_off).all(axis=1)
    else:
        nbr_off = np.ones(len(sub_s), dtype=bool)
    m = in_b & (exc_s >= thr_on) & (pl_c_all[sub_s] < sat_thr) & nbr_off
    gi = sub_s[m]
    if len(gi) < min_beads:
        thr_off2 = float(np.percentile(exc_s, 63))
        k_chk2 = min(8, ni16.shape[1])
        if k_chk2 > 0:
            nbr_off2 = (exc_all[ni16[sub_s, :k_chk2]] <= thr_off2).all(axis=1)
        else:
            nbr_off2 = np.ones(len(sub_s), dtype=bool)
        m = in_b & (exc_s >= float(np.percentile(exc_s, 72))) & (pl_c_all[sub_s] < sat_thr) & nbr_off2
        gi = sub_s[m]
    if len(gi) < 15:
        return None

    rng = np.random.default_rng(0)
    sel = rng.choice(gi, size=min(max_samples, len(gi)), replace=False)
    rad = 9
    offs = np.arange(-rad, rad + 1, dtype=np.int32)
    dy_g, dx_g = np.meshgrid(offs, offs, indexing="ij")
    xc = xy32[sel, 0]
    yc = xy32[sel, 1]
    ix = np.rint(xc).astype(np.int32)
    iy = np.rint(yc).astype(np.int32)
    fx = (xc - ix).astype(np.float32)
    fy = (yc - iy).astype(np.float32)
    py = iy[:, None, None] + dy_g[None, :, :]
    px = ix[:, None, None] + dx_g[None, :, :]
    raw_patches = np.asarray(pl[py, px], dtype=np.float32)
    keep_p = raw_patches.reshape(len(sel), -1).max(axis=1) < sat_thr + 3000.0
    if int(keep_p.sum()) < 10:
        keep_p = np.ones(len(sel), dtype=bool)
    py_k = py[keep_p]
    px_k = px[keep_p]
    u = np.clip((px_k.astype(np.float32) + 0.5) * (gw / float(w)) - 0.5, 0.0, gw - 1.0001)
    v = np.clip((py_k.astype(np.float32) + 0.5) * (gh / float(h)) - 0.5, 0.0, gh - 1.0001)
    u0 = u.astype(np.int32)
    v0 = v.astype(np.int32)
    u1 = np.minimum(u0 + 1, gw - 1)
    v1 = np.minimum(v0 + 1, gh - 1)
    fu = u - u0
    fv = v - v0
    bg_p = (1.0 - fv) * ((1.0 - fu) * bg_g[v0, u0] + fu * bg_g[v0, u1]) + fv * (
        (1.0 - fu) * bg_g[v1, u0] + fu * bg_g[v1, u1]
    )
    patches = raw_patches[keep_p] - bg_p
    norm = np.maximum(exc_all[sel[keep_p]], 1.0)[:, None, None]
    pnorm = patches / norm
    rr = np.hypot(
        dx_g[None, :, :] - fx[keep_p, None, None], dy_g[None, :, :] - fy[keep_p, None, None]
    )
    k_vals = np.zeros(len(_R_GRID), dtype=np.float32)
    for i, rc in enumerate(_R_GRID):
        bw = 0.55 if rc < 4.5 else 0.75
        mb = (rr >= rc - bw) & (rr <= rc + bw)
        if mb.any():
            k_vals[i] = float(np.median(pnorm[mb]))
        else:
            k_vals[i] = k_vals[max(i - 1, 0)]
    k0 = max(float(k_vals[0]), 0.1)
    k_vals = np.maximum(k_vals / k0, 0.0)
    far_floor = min(float(k_vals[-1]), 0.08)
    k_vals = np.maximum((k_vals - far_floor) / max(1.0 - far_floor, 0.5), 0.0)
    k_vals[0] = 1.0
    for i in range(4, len(k_vals)):
        k_vals[i] = min(k_vals[i], k_vals[i - 1])
    return k_vals.astype(np.float32)


def _build_local_k_luts(
    pl, bg_g, bg_v, xy32, xi, yi, ni16, tile_size: int = 2000, tile_cache=None, pl_c_pre=None
):
    h, w = pl.shape
    n = len(xy32)
    pl_c_all = pl_c_pre if pl_c_pre is not None else np.asarray(pl[yi, xi], dtype=np.float32)
    exc_all = (pl_c_all - bg_v).astype(np.float32, copy=False)

    all_idx = np.arange(n, dtype=np.int32)
    if max(h, w) <= 2500:
        kv_g = _estimate_K_radial_subset(pl, bg_g, xy32, ni16, exc_all, pl_c_all, all_idx)
        if kv_g is None:
            kv_g = _K_FALLBACK
        lut_g = np.interp(_LUT_RS, _R_GRID, kv_g, right=0.0).astype(np.float32)
        lut_g[0] = 1.0
        lut_r2_g = np.interp(_LUT_R2_RS, _R_GRID, kv_g, right=0.0).astype(np.float32)
        lut_r2_g[0] = 1.0
        luts = np.ascontiguousarray(lut_g[None, :])
        luts_r2 = np.ascontiguousarray(lut_r2_g[None, :])
        tile_id = np.zeros(n, dtype=np.int32)
        k30 = np.full(n, float(np.interp(3.0, _R_GRID, kv_g)), dtype=np.float32)
        k55 = np.full(n, float(np.interp(5.5, _R_GRID, kv_g)), dtype=np.float32)
        k70 = np.full(n, float(np.interp(7.0, _R_GRID, kv_g)), dtype=np.float32)
        return luts, luts_r2, tile_id, pl_c_all, exc_all, k30, k55, k70

    step_g = max(n // 40000, 1)
    kv_g = _estimate_K_radial_subset(pl, bg_g, xy32, ni16, exc_all, pl_c_all, all_idx[::step_g])
    if kv_g is None:
        kv_g = _K_FALLBACK

    if tile_cache is not None and tile_cache.get("data") is not None:
        tile_id, order, offsets, n_tiles = tile_cache["data"]
    else:
        gh_k = max(1, int(round(h / float(tile_size))))
        gw_k = max(1, int(round(w / float(tile_size))))
        tx = np.clip((xy32[:, 0] * (gw_k / float(w))).astype(np.int32), 0, gw_k - 1)
        ty = np.clip((xy32[:, 1] * (gh_k / float(h))).astype(np.int32), 0, gh_k - 1)
        tile_id = np.ascontiguousarray(ty * gw_k + tx, dtype=np.int32)
        n_tiles = gh_k * gw_k
        order = np.argsort(tile_id, kind="mergesort")
        counts = np.bincount(tile_id, minlength=n_tiles)
        offsets = np.zeros(n_tiles + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        if tile_cache is not None:
            tile_cache["data"] = (tile_id, order, offsets, n_tiles)

    luts = np.empty((n_tiles, _LUT_N), dtype=np.float32)
    luts_r2 = np.empty((n_tiles, _LUT_R2_N), dtype=np.float32)
    tk30 = np.empty(n_tiles, dtype=np.float32)
    tk55 = np.empty(n_tiles, dtype=np.float32)
    tk70 = np.empty(n_tiles, dtype=np.float32)
    for tid in range(n_tiles):
        s0, s1 = int(offsets[tid]), int(offsets[tid + 1])
        sub = order[s0:s1]
        kv_t = _estimate_K_radial_subset(pl, bg_g, xy32, ni16, exc_all, pl_c_all, sub, max_samples=350)
        if kv_t is None:
            kv_t = kv_g
        lut_t = np.interp(_LUT_RS, _R_GRID, kv_t, right=0.0).astype(np.float32)
        lut_t[0] = 1.0
        lut_r2_t = np.interp(_LUT_R2_RS, _R_GRID, kv_t, right=0.0).astype(np.float32)
        lut_r2_t[0] = 1.0
        luts[tid] = lut_t
        luts_r2[tid] = lut_r2_t
        tk30[tid] = float(np.interp(3.0, _R_GRID, kv_t))
        tk55[tid] = float(np.interp(5.5, _R_GRID, kv_t))
        tk70[tid] = float(np.interp(7.0, _R_GRID, kv_t))
    return (
        np.ascontiguousarray(luts),
        np.ascontiguousarray(luts_r2),
        tile_id,
        pl_c_all,
        exc_all,
        tk30[tile_id],
        tk55[tile_id],
        tk70[tile_id],
    )


@njit(inline="always")
def _lut_eval(luts, tid, d):
    if d >= _LUT_MAX_R:
        return np.float32(0.0)
    pos = d * np.float32(_LUT_INV_DR)
    idx = int(pos)
    if idx >= _LUT_N - 1:
        return luts[tid, _LUT_N - 1]
    frac = pos - np.float32(idx)
    return luts[tid, idx] * (np.float32(1.0) - frac) + luts[tid, idx + 1] * frac


@njit(inline="always")
def _lut_eval_r2(luts_r2, tid, r2):
    if r2 >= np.float32(_LUT_MAX_R2):
        return np.float32(0.0)
    pos = r2 * np.float32(_LUT_INV_DR2)
    idx = int(pos)
    if idx >= _LUT_R2_N - 1:
        return luts_r2[tid, _LUT_R2_N - 1]
    frac = pos - np.float32(idx)
    return luts_r2[tid, idx] * (np.float32(1.0) - frac) + luts_r2[tid, idx + 1] * frac


@njit(inline="always")
def _gmm_scalar(v, gmm_p, row):
    mu0 = gmm_p[row, 0]
    mu1 = gmm_p[row, 1]
    c0 = gmm_p[row, 2]
    c1 = gmm_p[row, 3]
    cd = gmm_p[row, 4]
    if c0 == np.float32(0.0) and c1 == np.float32(0.0):
        return np.float32(0.0)
    d0 = v - mu0
    d1 = v - mu1
    llr = cd + c1 * d1 * d1 - c0 * d0 * d0
    if llr > np.float32(25.0):
        return np.float32(25.0)
    if llr < np.float32(-25.0):
        return np.float32(-25.0)
    return llr


@njit(inline="always")
def _sort_small_f32(arr, m):
    for p in range(1, m):
        key = arr[p]
        q = p - 1
        while q >= 0 and arr[q] > key:
            arr[q + 1] = arr[q]
            q -= 1
        arr[q + 1] = key


@njit(parallel=True, cache=True)
def _v7_prep_nb(bg_v, v_c, v_min3, v_min3_x, v_max3, l_01, l_12, l_35, gx, gy, ux, uy):
    n = len(bg_v)
    l_bg = np.empty(n, dtype=np.float32)
    l_c = np.empty(n, dtype=np.float32)
    l_min3 = np.empty(n, dtype=np.float32)
    l_min3_x = np.empty(n, dtype=np.float32)
    l_max3 = np.empty(n, dtype=np.float32)
    grad_nn = np.empty(n, dtype=np.float32)
    exc_c = np.empty(n, dtype=np.float32)
    exc_m = np.empty(n, dtype=np.float32)
    lc_bg = np.empty(n, dtype=np.float32)
    lm_bg = np.empty(n, dtype=np.float32)
    l01_bg = np.empty(n, dtype=np.float32)
    l12_35 = np.empty(n, dtype=np.float32)
    for i in prange(n):
        bv = bg_v[i]
        vc = v_c[i]
        vm = v_min3[i]
        vmx = v_min3_x[i]
        vmax = v_max3[i]
        lb = math.log1p(bv)
        lc = math.log1p(vc if vc > np.float32(0.0) else np.float32(0.0))
        lm = math.log1p(vm if vm > np.float32(0.0) else np.float32(0.0))
        lmx = math.log1p(vmx if vmx > np.float32(0.0) else np.float32(0.0))
        lmax = math.log1p(vmax if vmax > np.float32(0.0) else np.float32(0.0))
        l_bg[i] = lb
        l_c[i] = lc
        l_min3[i] = lm
        l_min3_x[i] = lmx
        l_max3[i] = lmax
        grad_nn[i] = gx[i] * ux[i] + gy[i] * uy[i]
        ec = vc - bv
        em = vm - bv
        exc_c[i] = ec if ec > np.float32(0.0) else np.float32(0.0)
        exc_m[i] = em if em > np.float32(0.0) else np.float32(0.0)
        lc_bg[i] = lc - lb
        lm_bg[i] = lm - lb
        l01_bg[i] = l_01[i] - lb
        l12_35[i] = l_12[i] - l_35[i]
    return l_bg, l_c, l_min3, l_min3_x, l_max3, grad_nn, exc_c, exc_m, lc_bg, lm_bg, l01_bg, l12_35


@njit(parallel=True, cache=True)
def _v7_deb_log_nb(deb_m, deb_c, deb_mw, bg_v):
    n = len(bg_v)
    ldm = np.empty(n, dtype=np.float32)
    ldc = np.empty(n, dtype=np.float32)
    ldmw = np.empty(n, dtype=np.float32)
    for i in prange(n):
        inv_b = np.float32(1.0) / bg_v[i]
        dm = deb_m[i]
        dc = deb_c[i]
        dw = deb_mw[i]
        ldm[i] = math.log1p((dm if dm > np.float32(0.0) else np.float32(0.0)) * inv_b)
        ldc[i] = math.log1p((dc if dc > np.float32(0.0) else np.float32(0.0)) * inv_b)
        ldmw[i] = math.log1p((dw if dw > np.float32(0.0) else np.float32(0.0)) * inv_b)
    return ldm, ldc, ldmw


@njit(parallel=True, cache=True)
def _v7_p2_prep_nb(
    bg_v, v_c, v_min3, v_max3, l_bg, l_c, l_min3, l_max3, l_23, l_35,
    exc_c, exc_m, deb_c_2p, bl_c_2p, deb_m_2p, bl_m_2p,
):
    n = len(bg_v)
    s_dm_2p = np.empty(n, dtype=np.float32)
    s_dc_2p = np.empty(n, dtype=np.float32)
    s_snr_c = np.empty(n, dtype=np.float32)
    s_snr_m = np.empty(n, dtype=np.float32)
    slope_lin = np.empty(n, dtype=np.float32)
    slope_log = np.empty(n, dtype=np.float32)
    bowl_23 = np.empty(n, dtype=np.float32)
    bowl_35 = np.empty(n, dtype=np.float32)
    bowl_rel = np.empty(n, dtype=np.float32)
    surv_m = np.empty(n, dtype=np.float32)
    surv_c = np.empty(n, dtype=np.float32)
    bleed_frac_m = np.empty(n, dtype=np.float32)
    bleed_frac_c = np.empty(n, dtype=np.float32)
    sat_self = np.empty(n, dtype=np.float32)
    sat_frac = np.empty(n, dtype=np.float32)
    for i in prange(n):
        bv = bg_v[i]
        inv_b = np.float32(1.0) / bv
        dm2 = deb_m_2p[i]
        dc2 = deb_c_2p[i]
        bm2 = bl_m_2p[i]
        bc2 = bl_c_2p[i]
        s_dm_2p[i] = math.asinh(dm2 * inv_b)
        s_dc_2p[i] = math.asinh(dc2 * inv_b)
        den_c = bv + np.float32(0.5) * bc2
        if den_c < np.float32(1.0):
            den_c = np.float32(1.0)
        den_m = bv + np.float32(0.5) * bm2
        if den_m < np.float32(1.0):
            den_m = np.float32(1.0)
        s_snr_c[i] = math.asinh(dc2 / den_c)
        s_snr_m[i] = math.asinh(dm2 / den_m)

        vc = v_c[i]
        vm = v_min3[i]
        vmax = v_max3[i]
        b15 = np.float32(0.15) * bv
        d_sl = vc - bv
        if d_sl < b15:
            d_sl = b15
        sl = (vmax - vm) / d_sl
        if sl < np.float32(0.0):
            sl = np.float32(0.0)
        elif sl > np.float32(6.0):
            sl = np.float32(6.0)
        slope_lin[i] = sl

        lc = l_c[i]
        lb = l_bg[i]
        d_ll = lc - lb
        if d_ll < np.float32(0.08):
            d_ll = np.float32(0.08)
        sll = (l_max3[i] - l_min3[i]) / d_ll
        if sll < np.float32(0.0):
            sll = np.float32(0.0)
        elif sll > np.float32(6.0):
            sll = np.float32(6.0)
        slope_log[i] = sll

        b23 = l_23[i] - lc
        b35 = l_35[i] - lc
        bowl_23[i] = b23
        bowl_35[i] = b35
        br = b35 / d_ll
        if br < np.float32(-4.0):
            br = np.float32(-4.0)
        elif br > np.float32(4.0):
            br = np.float32(4.0)
        bowl_rel[i] = br

        em = exc_m[i]
        ec = exc_c[i]
        dem = em if em > b15 else b15
        dec = ec if ec > b15 else b15
        sm = dm2 / dem
        if sm < np.float32(-1.0):
            sm = np.float32(-1.0)
        elif sm > np.float32(1.5):
            sm = np.float32(1.5)
        surv_m[i] = sm
        sc = dc2 / dec
        if sc < np.float32(-1.0):
            sc = np.float32(-1.0)
        elif sc > np.float32(1.5):
            sc = np.float32(1.5)
        surv_c[i] = sc

        bfm = bm2 / dem
        if bfm < np.float32(0.0):
            bfm = np.float32(0.0)
        elif bfm > np.float32(4.0):
            bfm = np.float32(4.0)
        bleed_frac_m[i] = bfm
        bfc = bc2 / dec
        if bfc < np.float32(0.0):
            bfc = np.float32(0.0)
        elif bfc > np.float32(4.0):
            bfc = np.float32(4.0)
        bleed_frac_c[i] = bfc

        sat_self[i] = np.float32(1.0) if vmax >= np.float32(62000.0) else np.float32(0.0)
        sf = (vmax - np.float32(50000.0)) * np.float32(1.0 / 15535.0)
        if sf < np.float32(0.0):
            sf = np.float32(0.0)
        elif sf > np.float32(1.0):
            sf = np.float32(1.0)
        sat_frac[i] = sf
    return (
        s_dm_2p, s_dc_2p, s_snr_c, s_snr_m,
        slope_lin, slope_log, bowl_23, bowl_35, bowl_rel,
        surv_m, surv_c, bleed_frac_m, bleed_frac_c, sat_self, sat_frac,
    )


@njit(inline="always")
def _clamp_asinh(x):
    if x < np.float32(-2.5):
        x = np.float32(-2.5)
    elif x > np.float32(300.0):
        x = np.float32(300.0)
    return math.asinh(x)


@njit(parallel=True, cache=True)
def _ek2_asinh_batch_nb(ek_mat, bg_v):
    n = len(bg_v)
    out = np.empty((18, n), dtype=np.float32)
    for i in prange(n):
        inv_b = np.float32(1.0) / bg_v[i]
        sb = ek_mat[i, 24]
        inv_s = np.float32(1.0) / (sb if sb > np.float32(1.0) else np.float32(1.0))
        a_ir = ek_mat[i, 3]
        a_as = ek_mat[i, 4]
        cf6 = ek_mat[i, 6]
        cp20 = ek_mat[i, 11]
        halo = ek_mat[i, 13]
        out[0, i] = _clamp_asinh(ek_mat[i, 0] * inv_b)
        out[1, i] = _clamp_asinh(ek_mat[i, 1] * inv_b)
        out[2, i] = _clamp_asinh(ek_mat[i, 2] * inv_b)
        out[3, i] = _clamp_asinh(a_ir * inv_b)
        out[4, i] = _clamp_asinh(a_as * inv_b)
        out[5, i] = _clamp_asinh(ek_mat[i, 5] * inv_b)
        out[6, i] = _clamp_asinh(cf6 * inv_b)
        out[7, i] = _clamp_asinh(ek_mat[i, 7] * inv_b)
        out[8, i] = _clamp_asinh(ek_mat[i, 8] * inv_b)
        out[9, i] = _clamp_asinh(ek_mat[i, 9] * inv_b)
        out[10, i] = _clamp_asinh(cp20 * inv_b)
        out[11, i] = _clamp_asinh(ek_mat[i, 12] * inv_b)
        out[12, i] = _clamp_asinh((a_ir - halo) * inv_b)
        out[13, i] = _clamp_asinh((cp20 - halo) * inv_b)
        out[14, i] = _clamp_asinh(a_ir * inv_s)
        out[15, i] = _clamp_asinh(a_as * inv_s)
        out[16, i] = _clamp_asinh(cf6 * inv_s)
        out[17, i] = _clamp_asinh(cp20 * inv_s)
    return out


@njit(parallel=True, cache=True)
def _build_w_nbr_nb(nd, luts, tile_id):
    n, k = nd.shape
    w_nbr = np.empty((n, k), dtype=np.float32)
    for i in prange(n):
        tid = tile_id[i]
        for j in range(k):
            d = nd[i, j]
            if d > np.float32(11.8):
                w_nbr[i, j] = np.float32(0.0)
            else:
                w_nbr[i, j] = _lut_eval(luts, tid, d)
    return w_nbr


@njit(parallel=True, cache=True)
def _deconv_iter_nb(a_cur, a_nxt, y_pos, ni, w_nbr, damp):
    n, k = ni.shape
    one_m = np.float32(1.0 - damp)
    dm = np.float32(damp)
    for i in prange(n):
        bl = np.float32(0.0)
        for j in range(k):
            bl += a_cur[ni[i, j]] * w_nbr[i, j]
        tgt = y_pos[i] - bl
        if tgt < np.float32(0.0):
            tgt = np.float32(0.0)
        a_nxt[i] = one_m * a_cur[i] + dm * tgt


@njit(parallel=True, cache=True)
def _precompute_gated_nb(a_cur, a_g, gate_thr, gate_scale):
    n = len(a_cur)
    inv_s = np.float32(1.0) / gate_scale
    for i in prange(n):
        aj = a_cur[i]
        z = (aj - gate_thr) * inv_s
        if z > np.float32(10.0):
            a_g[i] = aj
        elif z < np.float32(-10.0):
            a_g[i] = np.float32(0.0)
        else:
            a_g[i] = aj / (np.float32(1.0) + math.exp(-z))


@njit(parallel=True, cache=True)
def _deconv_iter_gated_nb(a_cur, a_g, a_nxt, y_pos, ni, w_nbr, damp):
    n, k = ni.shape
    one_m = np.float32(1.0 - damp)
    dm = np.float32(damp)
    for i in prange(n):
        bl = np.float32(0.0)
        for j in range(k):
            bl += a_g[ni[i, j]] * w_nbr[i, j]
        tgt = y_pos[i] - bl
        if tgt < np.float32(0.0):
            tgt = np.float32(0.0)
        a_nxt[i] = one_m * a_cur[i] + dm * tgt


@njit(parallel=True, cache=True)
def _recover_saturated_donors_nb(
    pl, bg_v, xy, ni, a_pass1, y_pos, luts_r2, tile_id, sat_thr, wing_max_sat, max_cap, wx12, wy12
):
    h, w = pl.shape
    n, k = ni.shape
    out_y = y_pos.copy()
    sat_ratio = np.ones(n, dtype=np.float32)
    is_sat_arr = np.zeros(n, dtype=np.float32)
    for i in prange(n):
        xc = xy[i, 0]
        yc = xy[i, 1]
        ix = int(round(xc))
        iy = int(round(yc))
        if ix < 0:
            ix = 0
        elif ix >= w:
            ix = w - 1
        if iy < 0:
            iy = 0
        elif iy >= h:
            iy = h - 1
        if np.float32(pl[iy, ix]) < sat_thr:
            continue
        is_sat_arr[i] = np.float32(1.0)
        tid = tile_id[i]
        vals = np.empty(12, dtype=np.float32)
        cnt = 0
        bg_i = bg_v[i]
        for m in range(12):
            pxi = int(round(xc + wx12[m]))
            pyi = int(round(yc + wy12[m]))
            if pxi < 0 or pxi >= w or pyi < 0 or pyi >= h:
                continue
            pv = np.float32(pl[pyi, pxi])
            if pv >= wing_max_sat:
                continue
            dx0 = pxi - xc
            dy0 = pyi - yc
            ks = _lut_eval_r2(luts_r2, tid, dx0 * dx0 + dy0 * dy0)
            if ks < np.float32(0.22):
                continue
            bl = np.float32(0.0)
            for j in range(k):
                nj = ni[i, j]
                aj = a_pass1[nj]
                if aj > np.float32(0.0):
                    dxj = pxi - xy[nj, 0]
                    dyj = pyi - xy[nj, 1]
                    r2 = dxj * dxj + dyj * dyj
                    if r2 < np.float32(139.24):
                        bl += aj * _lut_eval_r2(luts_r2, tid, r2)
            vals[cnt] = (pv - bg_i - bl) / ks
            cnt += 1
        if cnt >= 4:
            _sort_small_f32(vals, cnt)
            a_est = vals[int(0.30 * (cnt - 1))]
            if a_est < y_pos[i]:
                a_est = y_pos[i]
            if a_est > max_cap:
                a_est = max_cap
            out_y[i] = a_est
            sat_ratio[i] = a_est / max(y_pos[i], np.float32(1.0))
    return out_y, sat_ratio, is_sat_arr


@njit(parallel=True, cache=True)
def _fused_disk29_physics_nb(
    pl, bg_v, xy, ni, w_nbr, a_sol, a_soft, is_sat_arr, luts_r2, tile_id, dx29, dy29, idx3x3, hx8, hy8,
    i0: int = 0, step: int = 1, count: int = -1,
):
    """Fused 29-px disk + 8-pt halo physics with active-neighbor compaction & zero-sqrt r^2 LUT."""
    h, w = pl.shape
    n, k = ni.shape
    m_out = n if count < 0 else count
    out = np.empty((m_out, 26), dtype=np.float32)
    k_use = k if k <= 16 else 16
    for idx_o in prange(m_out):
        i = i0 + idx_o * step
        tid = tile_id[i]
        xc = xy[i, 0]
        yc = xy[i, 1]
        bg_i = bg_v[i]
        ix = int(round(xc))
        iy = int(round(yc))
        if ix < 0:
            ix = 0
        elif ix >= w:
            ix = w - 1
        if iy < 0:
            iy = 0
        elif iy >= h:
            iy = h - 1
        obs_c = np.float32(pl[iy, ix]) - bg_i

        bl_tot = np.float32(0.0)
        bl_soft_tot = np.float32(0.0)
        bl_var = np.float32(0.0)
        sat_bl = np.float32(0.0)
        gx_bl = np.float32(0.0)
        gy_bl = np.float32(0.0)
        act_x = np.empty(16, dtype=np.float32)
        act_y = np.empty(16, dtype=np.float32)
        act_a = np.empty(16, dtype=np.float32)
        m_act = 0
        for j in range(k_use):
            nj = ni[i, j]
            nxj = xy[nj, 0]
            nyj = xy[nj, 1]
            naj = a_sol[nj]
            wij = w_nbr[i, j]
            bj = naj * wij
            bl_tot += bj
            bl_soft_tot += a_soft[nj] * wij
            bl_var += bj * bj
            if is_sat_arr[nj] > np.float32(0.5):
                sat_bl += bj
            ddx = nxj - xc
            ddy = nyj - yc
            d2_c = ddx * ddx + ddy * ddy
            dn = math.sqrt(d2_c) + np.float32(1e-4)
            gx_bl += bj * (ddx / dn)
            gy_bl += bj * (ddy / dn)
            # Only compact active neighbors close enough to touch either r=3 disk or r=5 halo (11.8+5.0=16.8 -> 282.24)
            if naj > np.float32(0.0) and d2_c < np.float32(283.0):
                act_x[m_act] = nxj
                act_y[m_act] = nyj
                act_a[m_act] = naj
                m_act += 1

        a_signed = obs_c - bl_tot
        a_soft_s = obs_c - bl_soft_tot

        cl29 = np.empty(29, dtype=np.float32)
        cl29_n = np.empty(29, dtype=np.float32)
        bl29 = np.empty(29, dtype=np.float32)
        o29 = np.empty(29, dtype=np.float32)
        ks29 = np.empty(29, dtype=np.float32)

        sum_k2 = np.float32(0.0)
        sum_ck = np.float32(0.0)
        sum_c = np.float32(0.0)
        sum_k = np.float32(0.0)
        sum_in = np.float32(0.0)
        n_in = 0
        sum_out = np.float32(0.0)
        n_out = 0
        cx_num = np.float32(0.0)
        cy_num = np.float32(0.0)
        c_den = np.float32(0.0)

        for p in range(29):
            pxi = ix + int(dx29[p])
            pyi = iy + int(dy29[p])
            if pxi < 0:
                pxi = 0
            elif pxi >= w:
                pxi = w - 1
            if pyi < 0:
                pyi = 0
            elif pyi >= h:
                pyi = h - 1
            ov = np.float32(pl[pyi, pxi]) - bg_i
            o29[p] = ov
            fpx = np.float32(pxi)
            fpy = np.float32(pyi)
            bl_p = np.float32(0.0)
            for j in range(m_act):
                ex = fpx - act_x[j]
                ey = fpy - act_y[j]
                r2 = ex * ex + ey * ey
                if r2 < np.float32(139.24):
                    bl_p += act_a[j] * _lut_eval_r2(luts_r2, tid, r2)
            bl29[p] = bl_p
            cp = ov - bl_p
            cl29[p] = cp
            ex0 = fpx - xc
            ey0 = fpy - yc
            ds2 = ex0 * ex0 + ey0 * ey0
            kp = _lut_eval_r2(luts_r2, tid, ds2)
            ks29[p] = kp
            k_div = kp if kp > np.float32(0.45) else np.float32(0.45)
            cl29_n[p] = cp / k_div
            sum_k2 += kp * kp
            sum_ck += cp * kp
            sum_c += cp
            sum_k += kp
            if ds2 <= np.float32(2.1025):
                sum_in += cp
                n_in += 1
            elif ds2 >= np.float32(4.84):
                sum_out += cp
                n_out += 1
            if cp > np.float32(0.0):
                cx_num += cp * ex0
                cy_num += cp * ey0
                c_den += cp

        a_fit = sum_ck / (sum_k2 + np.float32(1e-4))
        mu_c = sum_c / np.float32(29.0)
        mu_k = sum_k / np.float32(29.0)
        cov = np.float32(0.0)
        vc = np.float32(0.0)
        vk = np.float32(0.0)
        for p in range(29):
            dc = cl29[p] - mu_c
            dk = ks29[p] - mu_k
            cov += dc * dk
            vc += dc * dc
            vk += dk * dk
        fit_r = cov / (math.sqrt(vc * vk) + np.float32(1e-4))

        a_irls = a_fit
        res_abs = np.empty(29, dtype=np.float32)
        for _ in range(3):
            for p in range(29):
                res_abs[p] = abs(cl29[p] - a_irls * ks29[p])
            _sort_small_f32(res_abs, 29)
            scale = np.float32(1.4826) * res_abs[14]
            s_floor = np.float32(0.18) * bg_i
            if scale < s_floor:
                scale = s_floor
            inv_s = np.float32(1.0) / (np.float32(1.5) * scale)
            num = np.float32(0.0)
            den = np.float32(0.0)
            for p in range(29):
                e = (cl29[p] - a_irls * ks29[p]) * inv_s
                wp = np.float32(1.0) / (np.float32(1.0) + e * e)
                kp = ks29[p]
                num += wp * kp * cl29[p]
                den += wp * kp * kp
            a_irls = num / (den + np.float32(1e-4))

        a_asym = a_irls
        for _ in range(3):
            for p in range(29):
                res_abs[p] = abs(cl29[p] - a_asym * ks29[p])
            _sort_small_f32(res_abs, 29)
            scale = np.float32(1.4826) * res_abs[14]
            s_floor = np.float32(0.18) * bg_i
            if scale < s_floor:
                scale = s_floor
            inv_sp = np.float32(1.0) / (np.float32(0.75) * scale)
            inv_sn = np.float32(1.0) / (np.float32(2.5) * scale)
            num = np.float32(0.0)
            den = np.float32(0.0)
            for p in range(29):
                r = cl29[p] - a_asym * ks29[p]
                e = r * (inv_sp if r > np.float32(0.0) else inv_sn)
                wp = np.float32(1.0) / (np.float32(1.0) + e * e)
                kp = ks29[p]
                num += wp * kp * cl29[p]
                den += wp * kp * kp
            a_asym = num / (den + np.float32(1e-4))

        sse = np.float32(0.0)
        mae_pos = np.float32(0.0)
        mae_neg = np.float32(0.0)
        a_pos_ref = a_irls if a_irls > np.float32(0.0) else np.float32(0.0)
        for p in range(29):
            r = cl29[p] - a_irls * ks29[p]
            sse += r * r
            rp = cl29[p] - a_pos_ref * ks29[p]
            if rp > np.float32(0.0):
                mae_pos += rp
            else:
                mae_neg -= rp
        ref_amp = abs(a_irls)
        if ref_amp < bg_i:
            ref_amp = bg_i
        fit_nrmse = math.sqrt(sse / np.float32(29.0)) / ref_amp
        fit_mae_pos = (mae_pos / np.float32(29.0)) / ref_amp
        fit_mae_neg = (mae_neg / np.float32(29.0)) / ref_amp

        c_den_safe = c_den + np.float32(0.25) * bg_i
        cx = cx_num / c_den_safe
        cy = cy_num / c_den_safe
        c_mag = math.sqrt(cx * cx + cy * cy)
        g_mag = math.sqrt(gx_bl * gx_bl + gy_bl * gy_bl) + np.float32(1e-4)
        c_dot_bl = (cx * gx_bl + cy * gy_bl) / g_mag

        mu_in = sum_in / max(n_in, 1)
        mu_out = sum_out / max(n_out, 1)
        c_bowl29 = (mu_in - mu_out) / (abs(mu_in) + np.float32(0.3) * bg_i)

        bl9 = np.empty(9, dtype=np.float32)
        cl9 = np.empty(9, dtype=np.float32)
        o9 = np.empty(9, dtype=np.float32)
        ord9 = np.empty(9, dtype=np.int32)
        for q in range(9):
            pp = idx3x3[q]
            bl9[q] = bl29[pp]
            cl9[q] = cl29[pp]
            o9[q] = o29[pp]
            ord9[q] = q
        for p in range(1, 9):
            kv = ord9[p]
            bv = bl9[kv]
            q = p - 1
            while q >= 0 and bl9[ord9[q]] > bv:
                ord9[q + 1] = ord9[q]
                q -= 1
            ord9[q + 1] = kv
        cfar3 = (cl9[ord9[0]] + cl9[ord9[1]] + cl9[ord9[2]]) / np.float32(3.0)
        rfar3 = (o9[ord9[0]] + o9[ord9[1]] + o9[ord9[2]]) / np.float32(3.0)
        cnear3 = (cl9[ord9[6]] + cl9[ord9[7]] + cl9[ord9[8]]) / np.float32(3.0)
        _sort_small_f32(cl9, 9)
        cmin3 = cl9[0]
        cp2 = cl9[1]
        cmed3 = cl9[4]
        csl3 = (cl9[8] - cl9[0]) / max(cmed3, np.float32(0.2) * bg_i)
        if csl3 > np.float32(6.0):
            csl3 = np.float32(6.0)
        elif csl3 < np.float32(0.0):
            csl3 = np.float32(0.0)

        ord29 = np.empty(29, dtype=np.int32)
        for q in range(29):
            ord29[q] = q
        for p in range(1, 29):
            kv = ord29[p]
            bv = bl29[kv]
            q = p - 1
            while q >= 0 and bl29[ord29[q]] > bv:
                ord29[q + 1] = ord29[q]
                q -= 1
            ord29[q + 1] = kv
        cfar6_29 = np.float32(0.0)
        for q in range(6):
            cfar6_29 += cl29_n[ord29[q]]
        cfar6_29 /= np.float32(6.0)

        _sort_small_f32(cl29_n, 29)
        cp20_29 = cl29_n[5]
        cp50_29 = cl29_n[14]

        hvals = np.empty(8, dtype=np.float32)
        hcnt = 0
        for m in range(8):
            pxi = int(round(xc + hx8[m]))
            pyi = int(round(yc + hy8[m]))
            if pxi < 0 or pxi >= w or pyi < 0 or pyi >= h:
                continue
            ov = np.float32(pl[pyi, pxi]) - bg_i
            fpx = np.float32(pxi)
            fpy = np.float32(pyi)
            bl_h = np.float32(0.0)
            for j in range(m_act):
                ex = fpx - act_x[j]
                ey = fpy - act_y[j]
                r2 = ex * ex + ey * ey
                if r2 < np.float32(139.24):
                    bl_h += act_a[j] * _lut_eval_r2(luts_r2, tid, r2)
            ex0 = fpx - xc
            ey0 = fpy - yc
            ds2_h = ex0 * ex0 + ey0 * ey0
            self_tail = a_irls * _lut_eval_r2(luts_r2, tid, ds2_h) if a_irls > np.float32(0.0) else np.float32(0.0)
            hvals[hcnt] = ov - bl_h - self_tail
            hcnt += 1
        bg_halo = np.float32(0.0)
        if hcnt >= 4:
            _sort_small_f32(hvals, hcnt)
            bg_halo = hvals[int(0.25 * (hcnt - 1))]

        far_near = (cnear3 - cfar3) / (abs(cmed3) + np.float32(0.3) * bg_i)
        if far_near > np.float32(4.0):
            far_near = np.float32(4.0)
        elif far_near < np.float32(-4.0):
            far_near = np.float32(-4.0)
        surv_far = cfar3 / max(max(rfar3, np.float32(0.0)), np.float32(0.2) * bg_i)
        if surv_far > np.float32(1.5):
            surv_far = np.float32(1.5)
        elif surv_far < np.float32(-1.0):
            surv_far = np.float32(-1.0)

        sigma_bl = math.sqrt(bg_i * bg_i + np.float32(0.25) * bl_var)
        sat_bl_frac = sat_bl / max(bl_tot, np.float32(0.25) * bg_i)
        if sat_bl_frac > np.float32(1.0):
            sat_bl_frac = np.float32(1.0)

        out[idx_o, 0] = a_signed
        out[idx_o, 1] = a_soft_s
        out[idx_o, 2] = a_fit
        out[idx_o, 3] = a_irls
        out[idx_o, 4] = a_asym
        out[idx_o, 5] = cfar3
        out[idx_o, 6] = cfar6_29
        out[idx_o, 7] = rfar3
        out[idx_o, 8] = cmin3
        out[idx_o, 9] = cp2
        out[idx_o, 10] = cmed3
        out[idx_o, 11] = cp20_29
        out[idx_o, 12] = cp50_29
        out[idx_o, 13] = bg_halo
        out[idx_o, 14] = fit_r
        out[idx_o, 15] = min(fit_nrmse, np.float32(6.0))
        out[idx_o, 16] = min(fit_mae_pos, np.float32(6.0))
        out[idx_o, 17] = min(fit_mae_neg, np.float32(6.0))
        out[idx_o, 18] = min(c_mag, np.float32(4.0))
        out[idx_o, 19] = max(min(c_dot_bl, np.float32(4.0)), np.float32(-4.0))
        out[idx_o, 20] = max(min(c_bowl29, np.float32(3.0)), np.float32(-3.0))
        out[idx_o, 21] = csl3
        out[idx_o, 22] = far_near
        out[idx_o, 23] = surv_far
        out[idx_o, 24] = sigma_bl
        out[idx_o, 25] = sat_bl_frac
    return out


@njit(inline="always")
def _f32_to_bf16(x):
    bits = np.float32(x).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    bits = np.uint32(bits + np.uint32(0x7FFF) + lsb)
    return np.uint16(bits >> np.uint32(16))


@njit(inline="always")
def _bf16_to_f32(u):
    return np.uint32(np.uint32(u) << np.uint32(16)).view(np.float32)


@njit(parallel=True, cache=True)
def _fused_score_v8_inline_nb(
    logits, r_sum, top1, top2, arg1, unc_all, want_unc, dmw_nc, q12_nc, temp_ctx_nc8,
    ch_idx, n_channels, w_base, w_rel, w_marg, key_idx, unc_idx, b_val,
    # v7 LLRs & scalars
    llr_c, llr_m, llr_01, llr_dm, llr_dc, llr_dmw, llr_12_35,
    llr_dm_2p, llr_dc_2p, z_dm_2p,
    surv_m, surv_c, bleed_frac_m, bleed_frac_c, llr_snr_c, llr_snr_m,
    grad_nn, grad_br, d1, beta_xy, sharp,
    slope_lin, slope_log, bowl_23, bowl_35, bowl_rel,
    llr_away,
    sat_self, sat_nbr, sat_nbr_exc, sat_any_nbr, log_nbr_bg, sat_frac,
    # Raw arrays for inline v7 qnorm (eliminates 16 temporary arrays!)
    l_bg, l_c, l_min3, l_min3_x, l_01, l_12, l_max3, l_35, deb_c, deb_m, s_dm_2p, s_dc_2p, l_away,
    # EK2 (18, n) asinh matrix + inline GMM (17, 5) + inline qnorm (27, 2)
    ek_s, ek_gmm_p, qn_p, ek_mat, sat_rat_l, k30, k55, k70,
):
    n = logits.shape[0]
    n_key = len(key_idx)
    n_unc = len(unc_idx)
    use_marg = n_channels >= 2
    ch_a1 = np.uint8(ch_idx) if n_channels <= 255 else np.uint16(ch_idx)
    for i in prange(n):
        f = np.empty(214, dtype=np.float32)
        ldm = llr_dm[i]
        lc = llr_c[i]
        ldc = llr_dc[i]
        ldmw = llr_dmw[i]
        lm = llr_m[i]
        l12 = llr_12_35[i]
        lsnr = llr_snr_m[i]
        law = llr_away[i]
        f[0] = lc
        f[1] = lm
        f[2] = llr_01[i]
        f[3] = ldm
        f[4] = ldc
        f[5] = ldmw
        f[6] = l12

        lb = l_bg[i]
        lci = l_c[i]
        lmi = l_min3[i]
        l01i = l_01[i]
        l12i = l_12[i]
        l35i = l_35[i]
        lmaxi = l_max3[i]
        dc_v = deb_c[i]
        dm_v = deb_m[i]

        qcb = (lci - lb - qn_p[0, 0]) * qn_p[0, 1]
        q12b = (l12i - lb - qn_p[4, 0]) * qn_p[4, 1]
        dmw_nc[i, ch_idx] = ldmw
        q12_nc[i, ch_idx] = q12b
        f[7] = qcb
        f[8] = (lmi - lb - qn_p[1, 0]) * qn_p[1, 1]
        f[9] = (l_min3_x[i] - lb - qn_p[2, 0]) * qn_p[2, 1]
        f[10] = (l01i - lb - qn_p[3, 0]) * qn_p[3, 1]
        f[11] = q12b
        f[12] = (lmaxi - lb - qn_p[5, 0]) * qn_p[5, 1]
        f[13] = (math.log1p(dc_v if dc_v > np.float32(0.0) else np.float32(0.0)) - qn_p[6, 0]) * qn_p[6, 1]
        f[14] = (math.log1p(dm_v if dm_v > np.float32(0.0) else np.float32(0.0)) - qn_p[7, 0]) * qn_p[7, 1]
        f[15] = (lci - l35i - qn_p[8, 0]) * qn_p[8, 1]
        f[16] = (lmi - l35i - qn_p[9, 0]) * qn_p[9, 1]
        f[17] = (l01i - l35i - qn_p[10, 0]) * qn_p[10, 1]
        f[18] = (lmaxi - lmi - qn_p[11, 0]) * qn_p[11, 1]
        f[19] = (l12i - l01i - qn_p[12, 0]) * qn_p[12, 1]

        f[20] = grad_nn[i]
        d1i = d1[i]
        f[21] = d1i
        sl = slope_lin[i]
        f[22] = sl
        f[23] = slope_log[i]
        b23 = bowl_23[i]
        b35 = bowl_35[i]
        f[24] = b23
        f[25] = b35
        f[26] = bowl_rel[i]
        bx = beta_xy[i]
        sh = sharp[i]
        f[27] = bx
        f[28] = sh
        sm = surv_m[i]
        sc = surv_c[i]
        bfm = bleed_frac_m[i]
        sn = sat_nbr[i]
        lnb = log_nbr_bg[i]
        pos_dm = ldm if ldm > 0.0 else np.float32(0.0)
        pos_qcb = qcb if qcb > 0.0 else np.float32(0.0)
        pos_dmw = ldmw if ldmw > 0.0 else np.float32(0.0)
        pos_lc = lc if lc > 0.0 else np.float32(0.0)
        pos_lm = lm if lm > 0.0 else np.float32(0.0)
        pos_l12 = l12 if l12 > 0.0 else np.float32(0.0)

        v = sl * pos_dm
        f[29] = v if v < 60.0 else np.float32(60.0)
        v = b35 * pos_qcb
        f[30] = np.float32(-10.0) if v < -10.0 else (np.float32(10.0) if v > 10.0 else v)
        f[31] = bx * ldm
        f[32] = bx * lc
        f[33] = d1i * ldm
        f[34] = d1i * ldc
        f[35] = sl * (np.float32(1.0) - sm)
        f[36] = llr_dm_2p[i]
        f[37] = llr_dc_2p[i]
        f[38] = (s_dm_2p[i] - qn_p[13, 0]) * qn_p[13, 1]
        f[39] = (s_dc_2p[i] - qn_p[14, 0]) * qn_p[14, 1]
        f[40] = sm
        f[41] = sc
        f[42] = bfm
        f[43] = bleed_frac_c[i]
        f[44] = llr_snr_c[i]
        f[45] = lsnr
        f[46] = z_dm_2p[i]
        f[47] = grad_br[i]
        f[48] = law
        f[49] = (l_away[i] - qn_p[15, 0]) * qn_p[15, 1]
        f[50] = sat_self[i]
        f[51] = sn
        f[52] = sat_nbr_exc[i]
        f[53] = sat_any_nbr[i]
        f[54] = lnb
        f[55] = sat_frac[i]
        f[56] = sat_self[i] * ldmw
        v = sn * ldmw
        f[57] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        v = sn * lc
        f[58] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        v = sn * bfm
        f[59] = np.float32(0.0) if v < 0.0 else (np.float32(20.0) if v > 20.0 else v)
        v = bfm * pos_dmw
        f[60] = v if v < 60.0 else np.float32(60.0)
        v = bfm * pos_lm
        f[61] = v if v < 60.0 else np.float32(60.0)
        v = bfm * pos_lc
        f[62] = v if v < 60.0 else np.float32(60.0)
        v = sl * pos_dmw
        f[63] = v if v < 60.0 else np.float32(60.0)
        v = sl * pos_l12
        f[64] = v if v < 60.0 else np.float32(60.0)
        v = b23 * pos_qcb
        f[65] = np.float32(-10.0) if v < -10.0 else (np.float32(10.0) if v > 10.0 else v)
        v = b35 * pos_dmw
        f[66] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        f[67] = bx * ldmw
        f[68] = bx * lsnr
        f[69] = sh * ldmw
        f[70] = sh * b23
        f[71] = sh * b35
        f[72] = sh * sl
        f[73] = sh * l12
        v = lnb * ldmw
        f[74] = np.float32(-60.0) if v < -60.0 else (np.float32(60.0) if v > 60.0 else v)
        v = lnb * lm
        f[75] = np.float32(-60.0) if v < -60.0 else (np.float32(60.0) if v > 60.0 else v)
        v = lnb * law
        f[76] = np.float32(-60.0) if v < -60.0 else (np.float32(60.0) if v > 60.0 else v)
        f[77] = d1i * ldmw
        f[78] = d1i * sl
        v = (np.float32(1.0) - sc) * pos_lc
        f[79] = np.float32(-20.0) if v < -20.0 else (np.float32(60.0) if v > 60.0 else v)
        v = (ldmw - law) * pos_dmw * np.float32(0.1)
        f[80] = np.float32(-40.0) if v < -40.0 else (np.float32(40.0) if v > 40.0 else v)
        for j in range(81, 92):
            f[j] = np.float32(0.0)
        f[92] = sl - np.float32(0.5) if sl > 0.5 else np.float32(0.0)
        f[93] = sl - np.float32(1.0) if sl > 1.0 else np.float32(0.0)
        f[94] = bfm - np.float32(0.5) if bfm > 0.5 else np.float32(0.0)
        f[95] = bfm - np.float32(1.0) if bfm > 1.0 else np.float32(0.0)
        f[96] = b35 if b35 > 0.0 else np.float32(0.0)
        f[97] = pos_dmw
        f[98] = ldmw - np.float32(3.0) if ldmw > 3.0 else np.float32(0.0)
        f[99] = np.float32(0.5) - sm if sm < 0.5 else np.float32(0.0)
        f[100] = lnb - np.float32(1.0) if lnb > 1.0 else np.float32(0.0)
        v = sl * sl
        f[101] = v if v < 16.0 else np.float32(16.0)
        v = bfm * bfm
        f[102] = v if v < 16.0 else np.float32(16.0)
        v = b35 * b35
        f[103] = v if v < 4.0 else np.float32(4.0)
        v = bx * bx
        f[104] = v if v < 1.0 else np.float32(1.0)
        tdmw = math.tanh(ldmw * np.float32(0.25))
        f[105] = tdmw
        f[106] = math.tanh(ldc * np.float32(0.25))
        f[107] = math.tanh(lm * np.float32(0.25))
        tc = math.tanh(lc * np.float32(0.25))
        f[108] = tc
        tls = math.tanh(lsnr * np.float32(0.25))
        f[109] = tls
        tla = math.tanh(law * np.float32(0.25))
        f[110] = tla
        tl12 = math.tanh(l12 * np.float32(0.25))
        f[111] = tl12
        f[112] = math.tanh(ldmw * np.float32(0.4))
        f[113] = math.tanh(ldmw * np.float32(1.0 / 6.0))
        f[114] = math.tanh(lm * np.float32(0.4))
        f[115] = math.tanh(lc * np.float32(0.4))
        f[116] = math.tanh(lsnr * np.float32(0.4))
        f[117] = math.tanh(law * np.float32(0.4))
        f[118] = math.tanh(l12 * np.float32(0.4))
        f[119] = math.tanh(ldc * np.float32(0.4))
        f[120] = tdmw * sl
        f[121] = tdmw * bfm
        f[122] = tdmw * bx
        f[123] = tdmw * sh
        f[124] = tdmw * sn
        f[125] = tdmw * lnb
        f[126] = tdmw * b35
        f[127] = tdmw * d1i
        f[128] = tdmw * sm
        f[129] = tc * sc
        f[130] = tla * bfm
        f[131] = tls * sl
        f[132] = tl12 * b35

        # Exact-K 2.0 (133..160) — inline GMM & qnorm directly from ek_s!
        s0 = ek_s[0, i]
        s1 = ek_s[1, i]
        s2 = ek_s[2, i]
        s3 = ek_s[3, i]
        s4 = ek_s[4, i]
        s5 = ek_s[5, i]
        s6 = ek_s[6, i]
        s7 = ek_s[7, i]
        s8 = ek_s[8, i]
        s9 = ek_s[9, i]
        s10 = ek_s[10, i]
        s11 = ek_s[11, i]
        s12 = ek_s[12, i]
        s13 = ek_s[13, i]
        s14 = ek_s[14, i]
        s15 = ek_s[15, i]
        s16 = ek_s[16, i]
        s17 = ek_s[17, i]

        f[133] = _gmm_scalar(s0, ek_gmm_p, 0)
        f[134] = _gmm_scalar(s1, ek_gmm_p, 1)
        af = _gmm_scalar(s2, ek_gmm_p, 2)
        f[135] = af
        f[136] = _gmm_scalar(s3, ek_gmm_p, 3)
        aa = _gmm_scalar(s4, ek_gmm_p, 4)
        f[137] = aa
        cf3 = _gmm_scalar(s5, ek_gmm_p, 5)
        f[138] = cf3
        cf6 = _gmm_scalar(s6, ek_gmm_p, 6)
        f[139] = cf6
        rf3 = _gmm_scalar(s7, ek_gmm_p, 7)
        f[140] = rf3
        f[141] = _gmm_scalar(s9, ek_gmm_p, 8)
        cp20 = _gmm_scalar(s10, ek_gmm_p, 9)
        f[142] = cp20
        f[143] = _gmm_scalar(s11, ek_gmm_p, 10)
        lh = _gmm_scalar(s12, ek_gmm_p, 11)
        f[144] = lh
        f[145] = _gmm_scalar(s13, ek_gmm_p, 12)
        f[146] = _gmm_scalar(s14, ek_gmm_p, 13)
        las = _gmm_scalar(s15, ek_gmm_p, 14)
        f[147] = las
        f[148] = _gmm_scalar(s16, ek_gmm_p, 15)
        ls20 = _gmm_scalar(s17, ek_gmm_p, 16)
        f[149] = ls20

        f[150] = (s3 - qn_p[16, 0]) * qn_p[16, 1]
        f[151] = (s4 - qn_p[17, 0]) * qn_p[17, 1]
        f[152] = (s5 - qn_p[18, 0]) * qn_p[18, 1]
        f[153] = (s6 - qn_p[19, 0]) * qn_p[19, 1]
        f[154] = (s10 - qn_p[20, 0]) * qn_p[20, 1]
        f[155] = (s9 - qn_p[21, 0]) * qn_p[21, 1]
        f[156] = (s8 - qn_p[22, 0]) * qn_p[22, 1]
        f[157] = (s12 - qn_p[23, 0]) * qn_p[23, 1]
        f[158] = (s14 - qn_p[24, 0]) * qn_p[24, 1]
        f[159] = (s16 - qn_p[25, 0]) * qn_p[25, 1]
        f[160] = (s17 - qn_p[26, 0]) * qn_p[26, 1]

        fit_r = ek_mat[i, 14]
        fit_nrmse = ek_mat[i, 15]
        fit_mp = ek_mat[i, 16]
        fit_mn = ek_mat[i, 17]
        c_mag = ek_mat[i, 18]
        c_dot_bl = ek_mat[i, 19]
        c_bowl = ek_mat[i, 20]
        csl3 = ek_mat[i, 21]
        far_n = ek_mat[i, 22]
        surv_f = ek_mat[i, 23]
        sat_bf = ek_mat[i, 25]
        k55v = k55[i]

        f[161] = fit_r
        f[162] = fit_nrmse
        f[163] = fit_mp
        f[164] = fit_mn
        f[165] = c_mag
        f[166] = c_dot_bl
        f[167] = c_bowl
        f[168] = csl3
        f[169] = far_n
        f[170] = surv_f
        f[171] = sat_bf
        f[172] = sat_rat_l[i]
        f[173] = k30[i]
        f[174] = k55v
        f[175] = k70[i]

        v = aa - af
        f[176] = np.float32(-20.0) if v < -20.0 else (np.float32(20.0) if v > 20.0 else v)
        v = cp20 - rf3
        f[177] = np.float32(-20.0) if v < -20.0 else (np.float32(20.0) if v > 20.0 else v)
        v = aa - cf6
        f[178] = np.float32(-20.0) if v < -20.0 else (np.float32(20.0) if v > 20.0 else v)
        v = ldmw - cp20
        f[179] = np.float32(-25.0) if v < -25.0 else (np.float32(25.0) if v > 25.0 else v)
        v = ldmw - aa
        f[180] = np.float32(-25.0) if v < -25.0 else (np.float32(25.0) if v > 25.0 else v)
        v = cf6 - cp20
        f[181] = np.float32(-25.0) if v < -25.0 else (np.float32(25.0) if v > 25.0 else v)
        v = lc - cp20
        f[182] = np.float32(-25.0) if v < -25.0 else (np.float32(25.0) if v > 25.0 else v)

        t4_cp20 = math.tanh(cp20 * np.float32(0.25))
        t4_aa = math.tanh(aa * np.float32(0.25))
        t4_cf6 = math.tanh(cf6 * np.float32(0.25))
        f[183] = math.tanh(cp20 * np.float32(0.4))
        f[184] = t4_cp20
        f[185] = math.tanh(cp20 * np.float32(1.0 / 6.0))
        f[186] = math.tanh(aa * np.float32(0.4))
        f[187] = t4_aa
        f[188] = math.tanh(aa * np.float32(1.0 / 6.0))
        f[189] = math.tanh(cf6 * np.float32(0.4))
        f[190] = t4_cf6
        f[191] = math.tanh(las * np.float32(0.25))
        f[192] = math.tanh(ls20 * np.float32(0.25))
        f[193] = math.tanh(lh * np.float32(0.25))
        f[194] = math.tanh(cf3 * np.float32(0.25))

        f[195] = t4_cp20 * fit_r
        f[196] = t4_aa * fit_r
        f[197] = t4_cp20 * c_mag
        f[198] = t4_aa * c_mag
        f[199] = t4_cp20 * c_dot_bl
        f[200] = t4_aa * c_dot_bl
        f[201] = t4_cp20 * fit_nrmse
        f[202] = t4_aa * fit_mp
        f[203] = t4_cp20 * sat_bf
        f[204] = t4_cp20 * c_bowl
        f[205] = t4_cp20 * csl3
        f[206] = t4_cf6 * k55v
        f[207] = t4_cp20 * k55v
        f[208] = t4_aa * k55v
        f[209] = fit_r * c_bowl
        f[210] = c_mag - np.float32(0.5) if c_mag > 0.5 else np.float32(0.0)
        f[211] = fit_nrmse - np.float32(0.5) if fit_nrmse > 0.5 else np.float32(0.0)
        f[212] = fit_mp - np.float32(0.3) if fit_mp > 0.3 else np.float32(0.0)
        f[213] = fit_r if fit_r > 0.0 else np.float32(0.0)

        acc = np.float32(b_val)
        for j in range(214):
            acc += w_base[j] * f[j]

        r_acc = np.float32(0.0)
        m_acc = np.float32(0.0)
        if ch_idx == 0:
            neg_inf_bf16 = _f32_to_bf16(np.float32(-1e30))
            for k in range(n_key):
                val = f[key_idx[k]]
                r_acc += w_rel[k] * val
                wm = w_marg[k]
                if use_marg and wm != np.float32(0.0):
                    m_acc += wm * val
                    top1[i, k] = _f32_to_bf16(val)
                    top2[i, k] = neg_inf_bf16
                    arg1[i, k] = 0
        else:
            for k in range(n_key):
                val = f[key_idx[k]]
                r_acc += w_rel[k] * val
                wm = w_marg[k]
                if use_marg and wm != np.float32(0.0):
                    m_acc += wm * val
                    t1_u = top1[i, k]
                    t1 = _bf16_to_f32(t1_u)
                    if val > t1:
                        top2[i, k] = t1_u
                        top1[i, k] = _f32_to_bf16(val)
                        arg1[i, k] = ch_a1
                    elif val > _bf16_to_f32(top2[i, k]):
                        top2[i, k] = _f32_to_bf16(val)

        logits[i, ch_idx] = acc + r_acc + m_acc
        r_sum[i, ch_idx] = r_acc

        temp_ctx_nc8[i, ch_idx, 0] = _f32_to_bf16(sl)
        temp_ctx_nc8[i, ch_idx, 1] = _f32_to_bf16(bleed_frac_m[i])
        temp_ctx_nc8[i, ch_idx, 2] = _f32_to_bf16(bx)
        temp_ctx_nc8[i, ch_idx, 3] = _f32_to_bf16(sh)
        temp_ctx_nc8[i, ch_idx, 4] = _f32_to_bf16(sat_nbr[i])
        temp_ctx_nc8[i, ch_idx, 5] = _f32_to_bf16(log_nbr_bg[i])
        temp_ctx_nc8[i, ch_idx, 6] = _f32_to_bf16(b35)
        temp_ctx_nc8[i, ch_idx, 7] = _f32_to_bf16(d1i)

        if want_unc:
            for u in range(n_unc):
                unc_all[i, ch_idx, u] = _f32_to_bf16(f[unc_idx[u]])


@njit(parallel=True, cache=True)
def _finalize_rel_marg_temp_nb(
    logits, r_sum, top1, top2, arg1, w_marg, dmw_nc, q12_nc, temp_ctx_nc8, w_temp
):
    """Exact streaming relative-mean, top-2 margin, and temperature-gate pass for arbitrary C."""
    n_beads, n_ch = logits.shape
    n_key = top1.shape[1]
    inv_c = np.float32(1.0 / float(n_ch))
    slots = (0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5)
    clips = (80.0, 80.0, 40.0, 60.0, 60.0, 80.0, 60.0, 40.0, 15.0, 15.0, 15.0)
    for i in prange(n_beads):
        rm = np.float32(0.0)
        for c in range(n_ch):
            rm += r_sum[i, c]
        rm *= inv_c

        if n_ch < 2:
            logits[i, 0] -= rm
            continue

        sum_t1 = np.float32(0.0)
        for k in range(n_key):
            wm = w_marg[k]
            if wm != np.float32(0.0):
                t1 = _bf16_to_f32(top1[i, k])
                t2 = _bf16_to_f32(top2[i, k])
                sum_t1 += wm * t1
                logits[i, arg1[i, k]] += wm * (t1 - t2)

        sub = rm + sum_t1

        # Top-1 / Top-2 for dmw_nc and q12_nc across arbitrary C
        d_t1 = dmw_nc[i, 0]
        d_t2 = np.float32(-1e30)
        d_a1 = 0
        q_t1 = q12_nc[i, 0]
        q_t2 = np.float32(-1e30)
        q_a1 = 0
        for c in range(1, n_ch):
            dv = dmw_nc[i, c]
            if dv > d_t1:
                d_t2 = d_t1
                d_t1 = dv
                d_a1 = c
            elif dv > d_t2:
                d_t2 = dv
            qv = q12_nc[i, c]
            if qv > q_t1:
                q_t2 = q_t1
                q_t1 = qv
                q_a1 = c
            elif qv > q_t2:
                q_t2 = qv

        for c in range(n_ch):
            md = dmw_nc[i, c] - (d_t2 if c == d_a1 else d_t1)
            mq = q12_nc[i, c] - (q_t2 if c == q_a1 else q_t1)
            tg = np.float32(0.0)
            for j in range(11):
                wj = w_temp[j]
                if wj == np.float32(0.0):
                    continue
                sl = slots[j]
                cl = np.float32(clips[j])
                v = (md if j < 8 else mq) * _bf16_to_f32(temp_ctx_nc8[i, c, sl])
                if v < -cl:
                    v = -cl
                elif v > cl:
                    v = cl
                tg += wj * v
            logits[i, c] = logits[i, c] - sub + tg


@njit(parallel=True, cache=True)
def _gather_unc_top12_nb(logits, unc_all, want_top2):
    n_beads, n_ch = logits.shape
    n_unc = unc_all.shape[2]
    u1 = np.empty((n_beads, n_unc), dtype=np.float32)
    u2 = np.empty((n_beads, n_unc if want_top2 else 1), dtype=np.float32)
    for i in prange(n_beads):
        b1 = 0
        v1 = logits[i, 0]
        b2 = 0
        v2 = np.float32(-1e30)
        for c in range(1, n_ch):
            vc = logits[i, c]
            if vc > v1:
                v2 = v1
                b2 = b1
                v1 = vc
                b1 = c
            elif vc > v2:
                v2 = vc
                b2 = c
        if n_ch < 2:
            b2 = b1
        for j in range(n_unc):
            val1 = _bf16_to_f32(unc_all[i, b1, j])
            u1[i, j] = val1 if math.isfinite(val1) else np.float32(0.0)
            if want_top2:
                val2 = _bf16_to_f32(unc_all[i, b2, j])
                u2[i, j] = val2 if math.isfinite(val2) else np.float32(0.0)
    return u1, u2


def _available_headroom_bytes() -> int:
    avail_phys = int(psutil.virtual_memory().available)
    if sys.platform != "win32":
        return avail_phys
    try:
        import ctypes
        from ctypes import wintypes

        class _PerfInfo(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("CommitTotal", ctypes.c_size_t),
                ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t),
                ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t),
                ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t),
                ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t),
                ("PageSize", ctypes.c_size_t),
                ("HandleCount", wintypes.DWORD),
                ("ProcessCount", wintypes.DWORD),
                ("ThreadCount", wintypes.DWORD),
            ]

        pi = _PerfInfo()
        pi.cb = ctypes.sizeof(pi)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
            rem_commit = max(0, int(pi.CommitLimit - pi.CommitTotal)) * int(pi.PageSize)
            return min(avail_phys, rem_commit)
    except Exception:
        pass
    return avail_phys


def _query_kdtree_chunked(xy: np.ndarray, k_use: int, chunk_size: int = 250_000):
    n = len(xy)
    nd16 = np.empty((n, k_use), dtype=np.float32)
    ni16 = np.empty((n, k_use), dtype=np.int32)
    tree = cKDTree(xy)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        nd_c, ni_c = tree.query(xy[i0:i1], k=k_use + 1, workers=-1)
        nd16[i0:i1] = nd_c[:, 1:]
        ni16[i0:i1] = ni_c[:, 1:]
    return nd16, ni16


def _score_cycle_v8_logits_core(
    planes: Sequence[np.ndarray],
    xy: np.ndarray,
    grid_n: int | None = None,
    grid_ny: int | None = None,
    return_dead_mask: bool = False,
    return_unc: bool = False,
    geom_cache: dict | None = None,
    cache_key=None,
    store_in_cache: bool = True,
    version: str = "lr_v8",
    zero_borders: list[bool] | None = None,
    pad_planes: list[tuple[np.ndarray, int]] | None = None,
):
    model = load_v8_model(version)
    want_top2 = model["abstain_type"] == "logistic_regression_oof_v9"
    n_channels = len(planes)
    n_beads = len(xy)
    if n_channels == 0 or n_beads == 0:
        empty = np.zeros((n_beads, n_channels), dtype=np.float32)
        out = [empty]
        if return_dead_mask:
            out.append(np.zeros((n_beads,), dtype=bool))
        if return_unc:
            z = np.zeros((n_beads, model["n_unc"]), dtype=np.float32)
            out.append((z, z.copy()) if want_top2 else z)
        return tuple(out) if len(out) > 1 else empty

    h, w = planes[0].shape[:2]
    eff_grid = _v4s_grid_size(h, w, grid_n=grid_n)
    eff_grid_ny = eff_grid if grid_ny is None else int(grid_ny)
    k_use = min(16, max(n_beads - 1, 0))
    if cache_key is None:
        cache_key = ("v8_lean", h, w, eff_grid, eff_grid_ny, n_beads)

    if geom_cache is not None and cache_key in geom_cache:
        xy32, xi, yi, ni16, nd16, ux, uy, d1, cell_groups, tile_cache = geom_cache[cache_key]
    else:
        tile_cache = {}
        xy32 = np.ascontiguousarray(xy, dtype=np.float32)
        xi = np.clip(np.rint(xy[:, 0]).astype(np.int32), 0, w - 1)
        yi = np.clip(np.rint(xy[:, 1]).astype(np.int32), 0, h - 1)
        if k_use > 0:
            nd16, ni16 = _query_kdtree_chunked(xy, k_use)
            ux, uy, d1 = _hnb.geom_lean_nb(xy, ni16, nd16)
            cell_groups = (
                _build_cell_groups(xy, h, w, eff_grid, grid_ny=eff_grid_ny)
                if (eff_grid > 1 and eff_grid_ny > 1 and n_beads >= 200)
                else None
            )
        else:
            nd16 = np.zeros((n_beads, 0), dtype=np.float32)
            ni16 = np.zeros((n_beads, 0), dtype=np.int32)
            ux = np.zeros((n_beads,), dtype=np.float32)
            uy = np.zeros((n_beads,), dtype=np.float32)
            d1 = np.full((n_beads,), 1.0, dtype=np.float32)
            cell_groups = None
        if geom_cache is not None and store_in_cache:
            geom_cache[cache_key] = (
                xy32, xi, yi, ni16, nd16, ux, uy, d1, cell_groups, tile_cache
            )

    k12 = min(12, k_use)
    k6 = min(6, k_use)
    n_key = model["n_key"]
    n_unc = model["n_unc"]
    w_base = model["w_base"]
    w_rel = model["w_rel"]
    w_marg = model["w_marg"]
    w_temp = model["w_temp"]
    b_val = model["bias"]
    key_idx = model["key_idx"]
    unc_idx = model["unc_idx"]
    do_chromatic = model["chromatic_shift_align"]

    o01_y, o01_x, w01 = _ring_offsets(0.0, 1.5)
    o12_y, o12_x, w12 = _ring_offsets(1.0, 2.5)
    o23_y, o23_x, w23 = _ring_offsets(2.0, 3.5)
    o35_y, o35_x, w35 = _ring_offsets(3.5, 5.5)
    prior_on = 1.0 / max(n_channels, 1)

    arg_dtype = np.uint8 if n_channels <= 255 else np.uint16
    logits = np.empty((n_beads, n_channels), dtype=np.float32)
    r_sum = np.empty((n_beads, n_channels), dtype=np.float32)
    top1 = np.empty((n_beads, n_key), dtype=np.uint16)
    top2 = np.empty((n_beads, n_key), dtype=np.uint16)
    arg1 = np.empty((n_beads, n_key), dtype=arg_dtype)
    unc_all = (
        np.empty((n_beads, n_channels, n_unc), dtype=np.uint16)
        if return_unc
        else np.empty((1, 1, 1), dtype=np.uint16)
    )
    dmw_nc = np.empty((n_beads, n_channels), dtype=np.float32)
    q12_nc = np.empty((n_beads, n_channels), dtype=np.float32)
    temp_ctx_nc8 = np.empty((n_beads, n_channels, 8), dtype=np.uint16)
    zero_ch_count = np.zeros(n_beads, dtype=np.int16)

    def _gmm(arr):
        p = _fit_gmm_params(arr, prior_on=prior_on)
        if p is None:
            return np.zeros(arr.shape, dtype=np.float32)
        return _hnb.gmm_eval_nb(arr, p[0], p[1], p[2], p[3], p[4])

    def _gmm_full(arr):
        p = _fit_gmm_params(arr, prior_on=prior_on)
        if p is None:
            z = np.zeros(arr.shape, dtype=np.float32)
            return z, z
        return _hnb.gmm_eval_full_nb(arr, p[0], p[1], p[2], p[3], p[4], p[5])

    ek_gmm_rows = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17)
    ek_qn_rows = (3, 4, 5, 6, 10, 9, 8, 12, 14, 16, 17)
    inv30 = np.float32(-0.5 / 9.0)
    inv45 = np.float32(-0.5 / 20.25)

    for ch_idx, raw_plane in enumerate(planes):
        if isinstance(raw_plane, np.memmap):
            raw_plane = np.array(raw_plane, copy=True)
        elif raw_plane.dtype not in (np.uint16, np.float32):
            raw_plane = np.asarray(raw_plane, dtype=np.float32)
        if do_chromatic:
            zb_ov = None if zero_borders is None else zero_borders[ch_idx]
            p_src = None if pad_planes is None else pad_planes[ch_idx][0]
            p_top = 0 if pad_planes is None else pad_planes[ch_idx][1]
            if p_src is not None and p_src.dtype not in (np.uint16, np.float32):
                p_src = np.asarray(p_src, dtype=np.float32)
            raw_plane = _align_plane_chromatic(
                raw_plane,
                xy32,
                xi,
                yi,
                ni16,
                has_zero_border_override=zb_ov,
                pad_src=p_src,
                pad_top=p_top,
            )
        is_u16 = raw_plane.dtype == np.uint16
        bg_g, sg = _hnb.fill_grids_nb(raw_plane, 128, _LOG1P_U16, is_u16)
        gh, gw = bg_g.shape
        for ag in (bg_g, sg):
            if gh >= 2 and (h - (gh - 1) * 128) < 64:
                ag[gh - 1, :] = ag[gh - 2, :]
            if gw >= 2 and (w - (gw - 1) * 128) < 64:
                ag[:, gw - 1] = ag[:, gw - 2]
            if np.any(ag <= 0.0) and np.any(ag > 0.0):
                ag[ag <= 0.0] = float(np.median(ag[ag > 0.0]))
        sg_l = np.log1p(sg * np.float32(1e3))
        bg_v, sh_r, v_c, v_min3, v_min3_x, v_max3, l_01, l_12, l_23, l_35, gx, gy = _hnb.sample_bead_ops_nb(
            raw_plane, xi, yi, bg_g, sg_l, _LOG1P_U16, is_u16,
            o01_y, o01_x, w01, o12_y, o12_x, w12, o23_y, o23_x, w23, o35_y, o35_x, w35,
        )
        zero_ch_count += v_min3 <= 0.0
        sharp = _qnorm_fast(sh_r)
        del sh_r

        (
            l_bg, l_c, l_min3, l_min3_x, l_max3, grad_nn,
            exc_c, exc_m, lc_bg, lm_bg, l01_bg, l12_35,
        ) = _v7_prep_nb(bg_v, v_c, v_min3, v_min3_x, v_max3, l_01, l_12, l_35, gx, gy, ux, uy)
        del v_min3_x

        if k6 > 0 and n_beads >= 200:
            deb_c, _, _ = _debleed_nb(
                exc_c,
                _hnb.nbr_sum_gauss_nb(exc_c, ni16, nd16, k6, inv30),
                eff_grid,
                cell_groups,
                max_beta=0.85,
            )
            deb_m, _, beta_xy = _debleed_nb(
                exc_m,
                _hnb.nbr_sum_gauss_nb(exc_m, ni16, nd16, k6, inv30),
                eff_grid,
                cell_groups,
                max_beta=0.85,
            )
            deb_mw, _, _ = _debleed_nb(
                deb_m,
                _hnb.nbr_sum_gauss_nb(np.maximum(deb_m, 0.0), ni16, nd16, k6, inv45),
                eff_grid,
                cell_groups,
                max_beta=0.85,
            )
        else:
            deb_c = exc_c
            deb_m = exc_m
            deb_mw = exc_m
            beta_xy = np.zeros(n_beads, dtype=np.float32)

        l_dm_in, l_dc_in, l_dmw_in = _v7_deb_log_nb(deb_m, deb_c, deb_mw, bg_v)
        llr_c = _gmm(lc_bg)
        llr_m = _gmm(lm_bg)
        llr_01 = _gmm(l01_bg)
        llr_dm = _gmm(l_dm_in)
        llr_dc = _gmm(l_dc_in)
        llr_dmw = _gmm(l_dmw_in)
        llr_12_35 = _gmm(l12_35)
        del l_dm_in, l_dc_in, l_dmw_in, lc_bg, lm_bg, l01_bg, l12_35

        off_m1 = llr_dmw < -1.0
        p_on1 = (1.0 / (1.0 + np.exp(-np.clip(llr_dmw, -15.0, 15.0)))).astype(np.float32)
        if k12 > 0 and n_beads >= 200:
            dcm = np.maximum(p_on1 * np.maximum(deb_mw, 0.0), 0.0)
            dcc = np.maximum(p_on1 * exc_c, 0.0)
            deb_m_2p, bl_m_2p, _ = _debleed_nb(
                exc_m,
                _hnb.nbr_sum_exp_nb(dcm, ni16, nd16, k12),
                eff_grid,
                cell_groups,
                off_mask=off_m1,
            )
            deb_c_2p, bl_c_2p, _ = _debleed_nb(
                exc_c,
                _hnb.nbr_sum_exp_nb(dcc, ni16, nd16, k12),
                eff_grid,
                cell_groups,
                off_mask=off_m1,
            )
            del dcm, dcc
        else:
            deb_m_2p = exc_m
            bl_m_2p = np.zeros(n_beads, dtype=np.float32)
            deb_c_2p = exc_c
            bl_c_2p = np.zeros(n_beads, dtype=np.float32)
        del off_m1, deb_mw

        (
            s_dm_2p, s_dc_2p, s_snr_c, s_snr_m,
            slope_lin, slope_log, bowl_23, bowl_35, bowl_rel,
            surv_m, surv_c, bleed_frac_m, bleed_frac_c, sat_self, sat_frac,
        ) = _v7_p2_prep_nb(
            bg_v, v_c, v_min3, v_max3, l_bg, l_c, l_min3, l_max3, l_23, l_35,
            exc_c, exc_m, deb_c_2p, bl_c_2p, deb_m_2p, bl_m_2p,
        )
        del deb_m_2p, bl_m_2p, deb_c_2p, bl_c_2p, v_min3, v_max3, l_23, exc_m

        llr_dm_2p, z_dm_2p = _gmm_full(s_dm_2p)
        llr_dc_2p, _ = _gmm_full(s_dc_2p)
        llr_snr_c = _gmm(s_snr_c)
        llr_snr_m = _gmm(s_snr_m)
        del s_snr_c, s_snr_m

        if k6 > 0:
            grad_br, l_away = _hnb.grad_br_away_lean_nb(
                raw_plane, xy32, xi, yi, p_on1, exc_c, ni16, nd16, k6, gx, gy, bg_v, l_bg, _LOG1P_U16, is_u16
            )
        else:
            grad_br = np.zeros(n_beads, dtype=np.float32)
            l_away = (l_c - l_bg).astype(np.float32)
        del gx, gy, p_on1
        if k12 > 0:
            sat_nbr, sat_nbr_exc, nbr_sum_c, sat_any_nbr = _hnb.fused_nbr_sums_sat_lean_nb(
                sat_self, sat_frac, exc_c, ni16, nd16, k12, k6
            )
            log_nbr_bg = np.log1p(np.maximum(nbr_sum_c / bg_v, 0.0)).astype(np.float32)
            del nbr_sum_c
        else:
            sat_nbr = np.zeros(n_beads, dtype=np.float32)
            sat_nbr_exc = np.zeros(n_beads, dtype=np.float32)
            sat_any_nbr = np.zeros(n_beads, dtype=np.float32)
            log_nbr_bg = np.zeros(n_beads, dtype=np.float32)
        del exc_c
        llr_away = _gmm(l_away)

        luts, luts_r2, tile_id, _, exc_all, k30, k55, k70 = _build_local_k_luts(
            raw_plane, bg_g, bg_v, xy32, xi, yi, ni16, tile_size=2000, tile_cache=tile_cache, pl_c_pre=v_c
        )
        del v_c
        w_nbr = _build_w_nbr_nb(nd16, luts, tile_id)
        del luts
        y_pos = np.ascontiguousarray(np.maximum(exc_all, 0.0), dtype=np.float32)
        del exc_all
        a0 = y_pos.copy()
        a1 = np.empty_like(a0)
        for _ in range(12):
            _deconv_iter_nb(a0, a1, y_pos, ni16, w_nbr, 0.65)
            a0, a1 = a1, a0
        y_sat, sat_ratio, is_sat_arr = _recover_saturated_donors_nb(
            raw_plane, bg_v, xy32, ni16, a0, y_pos, luts_r2, tile_id,
            np.float32(61500.0), np.float32(59500.0), np.float32(165000.0), _WX12, _WY12,
        )
        del y_pos, a0
        sat_rat_l = np.log1p(np.maximum(sat_ratio - 1.0, 0.0)).astype(np.float32)
        del sat_ratio
        a_sol = y_sat.copy()
        for _ in range(14):
            _deconv_iter_nb(a_sol, a1, y_sat, ni16, w_nbr, 0.65)
            a_sol, a1 = a1, a_sol
        step_g = max(n_beads // 12000, 1)
        p60 = float(np.percentile(a_sol[::step_g], 60))
        p80 = float(np.percentile(a_sol[::step_g], 80))
        bg_med = float(np.median(bg_v[::step_g]))
        g_thr = np.float32(max(0.5 * (p60 + p80), bg_med * 0.5))
        g_scl = np.float32(max((p80 - p60) * 0.35, bg_med * 0.3))
        a_soft = y_sat.copy()
        a_gated = np.empty_like(a_soft)
        for _ in range(14):
            _precompute_gated_nb(a_soft, a_gated, g_thr, g_scl)
            _deconv_iter_gated_nb(a_soft, a_gated, a1, y_sat, ni16, w_nbr, 0.65)
            a_soft, a1 = a1, a_soft
        del a_gated, a1, y_sat

        step_gmm = max(n_beads // 12000, 1)
        n_gmm_sub = (n_beads + step_gmm - 1) // step_gmm
        ek_mat_gmm = _fused_disk29_physics_nb(
            raw_plane, bg_v, xy32, ni16, w_nbr, a_sol, a_soft, is_sat_arr,
            luts_r2, tile_id, _DX29, _DY29, _IDX_3X3, _HX8, _HY8,
            0, step_gmm, n_gmm_sub,
        )
        ek_s_gmm = _ek2_asinh_batch_nb(ek_mat_gmm, bg_v[::step_gmm])
        del ek_mat_gmm

        ek_gmm_p = np.zeros((17, 5), dtype=np.float32)
        for gi, r_idx in enumerate(ek_gmm_rows):
            gp = _fit_gmm_params(ek_s_gmm[r_idx], prior_on=prior_on, already_strided=True)
            if gp is not None:
                ek_gmm_p[gi, 0] = gp[0]
                ek_gmm_p[gi, 1] = gp[1]
                ek_gmm_p[gi, 2] = gp[2]
                ek_gmm_p[gi, 3] = gp[3]
                ek_gmm_p[gi, 4] = gp[4]
        del ek_s_gmm

        step_q = max(n_beads // 8000, 1)
        n_q_sub = (n_beads + step_q - 1) // step_q
        ek_mat_q = _fused_disk29_physics_nb(
            raw_plane, bg_v, xy32, ni16, w_nbr, a_sol, a_soft, is_sat_arr,
            luts_r2, tile_id, _DX29, _DY29, _IDX_3X3, _HX8, _HY8,
            0, step_q, n_q_sub,
        )
        ek_s_q = _ek2_asinh_batch_nb(ek_mat_q, bg_v[::step_q])
        del ek_mat_q

        qn_p = np.empty((27, 2), dtype=np.float32)
        v7_q_slices = (
            l_c[::step_q] - l_bg[::step_q],
            l_min3[::step_q] - l_bg[::step_q],
            l_min3_x[::step_q] - l_bg[::step_q],
            l_01[::step_q] - l_bg[::step_q],
            l_12[::step_q] - l_bg[::step_q],
            l_max3[::step_q] - l_bg[::step_q],
            np.log1p(np.maximum(deb_c[::step_q], 0.0)),
            np.log1p(np.maximum(deb_m[::step_q], 0.0)),
            l_c[::step_q] - l_35[::step_q],
            l_min3[::step_q] - l_35[::step_q],
            l_01[::step_q] - l_35[::step_q],
            l_max3[::step_q] - l_min3[::step_q],
            l_12[::step_q] - l_01[::step_q],
            s_dm_2p[::step_q],
            s_dc_2p[::step_q],
            l_away[::step_q],
        )
        for qi, sl_arr in enumerate(v7_q_slices):
            lo, hi = np.percentile(sl_arr, (15.0, 88.0))
            qn_p[qi, 0] = lo
            qn_p[qi, 1] = 1.0 / max(float(hi - lo), 1e-6)
        for qi, r_idx in enumerate(ek_qn_rows):
            lo, hi = np.percentile(ek_s_q[r_idx], (15.0, 88.0))
            qn_p[16 + qi, 0] = lo
            qn_p[16 + qi, 1] = 1.0 / max(float(hi - lo), 1e-6)
        del ek_s_q

        score_chunk = 32_768
        for b0 in range(0, n_beads, score_chunk):
            b1 = min(n_beads, b0 + score_chunk)
            ek_mat_c = _fused_disk29_physics_nb(
                raw_plane, bg_v, xy32, ni16, w_nbr, a_sol, a_soft, is_sat_arr,
                luts_r2, tile_id, _DX29, _DY29, _IDX_3X3, _HX8, _HY8,
                b0, 1, b1 - b0,
            )
            ek_s_c = _ek2_asinh_batch_nb(ek_mat_c, bg_v[b0:b1])
            unc_slice = unc_all[b0:b1] if return_unc else unc_all
            _fused_score_v8_inline_nb(
                logits[b0:b1], r_sum[b0:b1], top1[b0:b1], top2[b0:b1], arg1[b0:b1],
                unc_slice, bool(return_unc), dmw_nc[b0:b1], q12_nc[b0:b1], temp_ctx_nc8[b0:b1],
                ch_idx, n_channels, w_base, w_rel, w_marg, key_idx, unc_idx, np.float32(b_val),
                llr_c[b0:b1], llr_m[b0:b1], llr_01[b0:b1], llr_dm[b0:b1], llr_dc[b0:b1], llr_dmw[b0:b1], llr_12_35[b0:b1],
                llr_dm_2p[b0:b1], llr_dc_2p[b0:b1], z_dm_2p[b0:b1],
                surv_m[b0:b1], surv_c[b0:b1], bleed_frac_m[b0:b1], bleed_frac_c[b0:b1], llr_snr_c[b0:b1], llr_snr_m[b0:b1],
                grad_nn[b0:b1], grad_br[b0:b1], d1[b0:b1], beta_xy[b0:b1], sharp[b0:b1],
                slope_lin[b0:b1], slope_log[b0:b1], bowl_23[b0:b1], bowl_35[b0:b1], bowl_rel[b0:b1],
                llr_away[b0:b1],
                sat_self[b0:b1], sat_nbr[b0:b1], sat_nbr_exc[b0:b1], sat_any_nbr[b0:b1], log_nbr_bg[b0:b1], sat_frac[b0:b1],
                l_bg[b0:b1], l_c[b0:b1], l_min3[b0:b1], l_min3_x[b0:b1], l_01[b0:b1], l_12[b0:b1],
                l_max3[b0:b1], l_35[b0:b1], deb_c[b0:b1], deb_m[b0:b1], s_dm_2p[b0:b1], s_dc_2p[b0:b1], l_away[b0:b1],
                ek_s_c, ek_gmm_p, qn_p, ek_mat_c, sat_rat_l[b0:b1], k30[b0:b1], k55[b0:b1], k70[b0:b1],
            )
            del ek_mat_c, ek_s_c
        del w_nbr, a_sol, a_soft, is_sat_arr, luts_r2, tile_id, raw_plane

    if not store_in_cache:
        del xy32, xi, yi, ni16, nd16, ux, uy, d1, cell_groups, tile_cache

    _finalize_rel_marg_temp_nb(
        logits, r_sum, top1, top2, arg1, w_marg, dmw_nc, q12_nc, temp_ctx_nc8, w_temp
    )
    del r_sum, top1, top2, arg1, dmw_nc, q12_nc, temp_ctx_nc8

    unc_out = None
    if return_unc:
        u1, u2 = _gather_unc_top12_nb(logits, unc_all, want_top2)
        unc_out = (u1, u2) if want_top2 else u1

    del unc_all
    dead_mask = zero_ch_count >= max(1, n_channels // 2)
    if not return_dead_mask and np.any(dead_mask):
        logits[dead_mask] = -30.0
    out = [logits]
    if return_dead_mask:
        out.append(dead_mask)
    if return_unc:
        out.append(unc_out)
    return tuple(out) if len(out) > 1 else logits


def score_cycle_v8_logits(
    planes: Sequence[np.ndarray],
    xy: np.ndarray,
    grid_n: int | None = None,
    return_dead_mask: bool = False,
    return_unc: bool = False,
    geom_cache: dict | None = None,
    version: str = "lr_v8",
):
    n_channels = len(planes)
    n_beads = len(xy)
    if n_channels == 0 or n_beads == 0:
        return _score_cycle_v8_logits_core(
            planes, xy, grid_n=grid_n, return_dead_mask=return_dead_mask,
            return_unc=return_unc, geom_cache=geom_cache, version=version,
        )

    h, w = planes[0].shape[:2]
    model = load_v8_model(version)
    n_key = model["n_key"]
    n_unc = model["n_unc"]
    want_top2 = model["abstain_type"] == "logistic_regression_oof_v9"

    per_bead_work = (
        n_key * (2 + 2 + 1)
        + (n_channels * n_unc * 2 if return_unc else 0)
        + n_channels * (8 * 2 + 12)
        + 320
    )
    headroom = _available_headroom_bytes()
    output_reserve = n_beads * (n_channels * 4 + (n_unc * 8 if return_unc else 0)) + 256 * 1024 * 1024
    dynamic_cap = int(max(0, headroom - output_reserve) * 0.45)
    min_floor = 256 * 1024 * 1024 if headroom >= 512 * 1024 * 1024 else max(65536, int(headroom * 0.25))
    strip_budget = max(min_floor, dynamic_cap)

    if n_beads <= 512 or h <= 2560 or (n_beads * per_bead_work <= strip_budget):
        store_geom = geom_cache is not None and headroom > int(6.0 * 1024 * 1024 * 1024)
        return _score_cycle_v8_logits_core(
            planes,
            xy,
            grid_n=grid_n,
            return_dead_mask=return_dead_mask,
            return_unc=return_unc,
            geom_cache=geom_cache,
            store_in_cache=store_geom,
            version=version,
        )

    n_strips = max(2, min(16, int(math.ceil((n_beads * per_bead_work) / float(strip_budget)))))
    raw_strip_h = int(math.ceil(h / float(n_strips)))
    strip_h = max(1024, ((raw_strip_h + 127) // 128) * 128)
    n_strips = (h + strip_h - 1) // strip_h
    halo = 128
    eff_grid_nx = _v4s_grid_size(h, w, grid_n=grid_n)

    raw_planes = list(planes)
    st = max(min(h, w) // 128, 1)
    zero_borders = [
        bool(
            float(pl[0, ::st].min()) <= 0.0
            or float(pl[h - 1, ::st].min()) <= 0.0
            or float(pl[::st, 0].min()) <= 0.0
            or float(pl[::st, w - 1].min()) <= 0.0
        )
        for pl in raw_planes
    ]

    part_key = ("v8_dyn_strips", h, w, n_beads, strip_h, halo)
    if geom_cache is not None and part_key in geom_cache:
        strip_specs = geom_cache[part_key]
    else:
        y_vals = xy[:, 1]
        strip_specs = []
        for s_idx in range(n_strips):
            core_y0 = s_idx * strip_h
            core_y1 = min(h, (s_idx + 1) * strip_h)
            if core_y0 >= h:
                break
            y_lo = max(0, ((core_y0 - halo) // 128) * 128)
            y_hi = min(h, ((core_y1 + halo + 127) // 128) * 128)
            if y_hi >= h:
                in_strip = (y_vals >= y_lo) & (y_vals <= h)
            else:
                in_strip = (y_vals >= y_lo) & (y_vals < y_hi)
            s_beads = np.flatnonzero(in_strip).astype(np.int32)
            sy = y_vals[s_beads]
            if core_y1 >= h:
                is_core = (sy >= core_y0) & (sy <= h)
            else:
                is_core = (sy >= core_y0) & (sy < core_y1)
            core_global = s_beads[is_core]
            strip_specs.append((s_idx, y_lo, y_hi, s_beads, is_core, core_global))
        if geom_cache is not None:
            geom_cache[part_key] = strip_specs

    cache_strip_geom = geom_cache is not None and headroom > int(8.0 * 1024 * 1024 * 1024)

    logits_full = np.empty((n_beads, n_channels), dtype=np.float32)
    dead_full = np.zeros(n_beads, dtype=bool)
    u1_full = np.empty((n_beads, n_unc), dtype=np.float32) if return_unc else None
    u2_full = (
        np.empty((n_beads, n_unc), dtype=np.float32)
        if (return_unc and want_top2)
        else None
    )

    for s_idx, y_lo, y_hi, s_beads, is_core, core_global in strip_specs:
        if core_global.size == 0:
            continue
        sh = y_hi - y_lo
        eff_grid_ny = max(2, int(round(sh / max(h / float(eff_grid_nx), 1.0))))
        xy_s = np.empty((s_beads.size, 2), dtype=xy.dtype)
        xy_s[:, 0] = xy[s_beads, 0]
        xy_s[:, 1] = xy[s_beads, 1] - float(y_lo)

        pad_top = min(4, y_lo)
        pad_bot = min(4, h - y_hi)

        class _LazyStripChannelSeq:
            def __init__(self) -> None:
                self._cur_idx = -1
                self._cur_buf: np.ndarray | None = None

            def __len__(self) -> int:
                return n_channels

            def _ensure(self, idx: int) -> np.ndarray:
                if self._cur_idx != idx or self._cur_buf is None:
                    self._cur_buf = np.ascontiguousarray(
                        raw_planes[idx][y_lo - pad_top : y_hi + pad_bot, :]
                    )
                    self._cur_idx = idx
                return self._cur_buf

            def __getitem__(self, idx: int) -> np.ndarray:
                if idx == 0 and self._cur_buf is None:
                    return raw_planes[0][y_lo:y_hi, :]
                buf = self._ensure(idx)
                return buf[pad_top : pad_top + sh, :]

            def __iter__(self):
                for c_i in range(n_channels):
                    buf = self._ensure(c_i)
                    yield buf[pad_top : pad_top + sh, :]
                    self._cur_buf = None
                    self._cur_idx = -1

        class _LazyStripPadSeq:
            def __init__(self, seq: _LazyStripChannelSeq) -> None:
                self._seq = seq

            def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
                return self._seq._ensure(idx), pad_top

        lazy_s_planes = _LazyStripChannelSeq()
        lazy_s_pads = _LazyStripPadSeq(lazy_s_planes)

        s_key = ("v8_strip_geom", h, w, n_beads, s_idx, y_lo, y_hi)
        s_res = _score_cycle_v8_logits_core(
            lazy_s_planes,
            xy_s,
            grid_n=eff_grid_nx,
            grid_ny=eff_grid_ny,
            return_dead_mask=True,
            return_unc=return_unc,
            geom_cache=geom_cache,
            cache_key=s_key,
            store_in_cache=cache_strip_geom,
            version=version,
            zero_borders=zero_borders,
            pad_planes=lazy_s_pads,
        )
        del lazy_s_planes, lazy_s_pads
        if return_unc:
            s_logits, s_dead, s_unc = s_res
            if want_top2:
                u1_full[core_global] = s_unc[0][is_core]
                u2_full[core_global] = s_unc[1][is_core]
            else:
                u1_full[core_global] = s_unc[is_core]
        else:
            s_logits, s_dead = s_res
        logits_full[core_global] = s_logits[is_core]
        dead_full[core_global] = s_dead[is_core]
        del s_res, s_logits, s_dead, xy_s

    del raw_planes
    if not return_dead_mask and np.any(dead_full):
        logits_full[dead_full] = -30.0
    out = [logits_full]
    if return_dead_mask:
        out.append(dead_full)
    if return_unc:
        out.append((u1_full, u2_full) if want_top2 else u1_full)
    return tuple(out) if len(out) > 1 else logits_full


def score_cycle_v9_logits(
    planes: Sequence[np.ndarray],
    xy: np.ndarray,
    grid_n: int | None = None,
    return_dead_mask: bool = False,
    return_unc: bool = False,
    geom_cache: dict | None = None,
):
    return score_cycle_v8_logits(
        planes, xy, grid_n=grid_n, return_dead_mask=return_dead_mask,
        return_unc=return_unc, geom_cache=geom_cache, version="lr_v9",
    )


@njit(parallel=True, cache=True)
def _score_abstain_v8_nb(logits_tnc, u1_tnu, inv_sd_w, b_adj):
    n_cyc, n_beads, n_c = logits_tnc.shape
    n_unc = u1_tnu.shape[2]
    scale = 2.0 / float(n_cyc)
    inv_t = 1.0 / float(n_cyc)
    log_eps = math.log(1e-6)
    out = np.empty(n_beads, dtype=np.float32)
    for i in prange(n_beads):
        sum_lp = 0.0
        min_lp = 1e30
        sum_l1mp = 0.0
        min_mg = 1e30
        sum_mg = 0.0
        sum_ent = 0.0
        s_buf = np.empty(n_c, dtype=np.float64)
        for t in range(n_cyc):
            for c in range(n_c):
                s_buf[c] = float(logits_tnc[t, i, c])
            for p in range(1, n_c):
                key = s_buf[p]
                q = p - 1
                while q >= 0 and s_buf[q] > key:
                    s_buf[q + 1] = s_buf[q]
                    q -= 1
                s_buf[q + 1] = key
            mx = s_buf[n_c - 1]
            esum = 0.0
            for c in range(n_c):
                dv = s_buf[c] - mx
                if dv < -50.0:
                    dv = -50.0
                esum += math.exp(dv)
            lse_all = mx + math.log(esum)
            lp = mx - lse_all
            if lp < log_eps:
                lp = log_eps
            if n_c >= 2:
                mg = mx - s_buf[n_c - 2]
                mx_o = s_buf[n_c - 2]
                esum_o = 0.0
                for c in range(n_c - 1):
                    dv = s_buf[c] - mx_o
                    if dv < -50.0:
                        dv = -50.0
                    esum_o += math.exp(dv)
                l1mp = (mx_o + math.log(esum_o)) - lse_all
                if l1mp < log_eps:
                    l1mp = log_eps
            else:
                mg = 25.0
                l1mp = log_eps
            ent = 0.0
            for c in range(n_c):
                dv = s_buf[c] - lse_all
                if dv < -50.0:
                    dv = -50.0
                pr = math.exp(dv)
                ent -= pr * math.log(pr if pr > 1e-12 else 1e-12)
            sum_lp += lp
            if lp < min_lp:
                min_lp = lp
            sum_l1mp += l1mp
            if mg < min_mg:
                min_mg = mg
            sum_mg += mg
            sum_ent += ent

        acc = b_adj
        acc += inv_sd_w[0] * (sum_lp * scale)
        acc += inv_sd_w[1] * min_lp
        acc += inv_sd_w[2] * (sum_l1mp * scale)
        acc += inv_sd_w[3] * min_mg
        acc += inv_sd_w[4] * (sum_mg * scale)
        acc += inv_sd_w[5] * (sum_ent * scale)
        for j in range(n_unc):
            u0 = float(u1_tnu[0, i, j])
            u_mx = u0
            u_mn = u0
            u_sm = u0
            for t in range(1, n_cyc):
                uc = float(u1_tnu[t, i, j])
                if uc > u_mx:
                    u_mx = uc
                if uc < u_mn:
                    u_mn = uc
                u_sm += uc
            base = 6 + 3 * j
            acc += inv_sd_w[base] * u_mx
            acc += inv_sd_w[base + 1] * u_mn
            acc += inv_sd_w[base + 2] * (u_sm * inv_t)
        out[i] = np.float32(acc)
    return out


@njit(parallel=True, cache=True)
def _score_abstain_v9_nb(logits_tnc, u1_tnu, u2_tnu, t2_idx, wcyc_idx, wcyc_sign, inv_sd_w, b_adj):
    """Exact float64 parallel Stage-2 abstain_v9 (144f bounded + top2 + worst-cycle, arbitrary C & T)."""
    n_cyc, n_beads, n_c = logits_tnc.shape
    n_unc = u1_tnu.shape[2]
    n_t2 = len(t2_idx)
    n_wc = len(wcyc_idx)
    scale = 2.0 / float(n_cyc)
    inv_t = 1.0 / float(n_cyc)
    log_eps = math.log(1e-6)
    out = np.empty(n_beads, dtype=np.float32)

    for i in prange(n_beads):
        sum_lp = 0.0
        min_lp = 1e30
        sum_l1mp = 0.0
        max_l1mp = -1e30
        min_mg = 1e30
        max_mg = -1e30
        sum_mg = 0.0
        sum_ent = 0.0
        max_ent = -1e30
        sum_t2_mg = 0.0
        min_mg23 = 1e30
        max_mg23 = -1e30
        wcyc = 0

        s_buf = np.empty(n_c, dtype=np.float64)
        for t in range(n_cyc):
            for c in range(n_c):
                s_buf[c] = float(logits_tnc[t, i, c])
            for p in range(1, n_c):
                key = s_buf[p]
                q = p - 1
                while q >= 0 and s_buf[q] > key:
                    s_buf[q + 1] = s_buf[q]
                    q -= 1
                s_buf[q + 1] = key
            mx = s_buf[n_c - 1]
            esum = 0.0
            for c in range(n_c):
                dv = s_buf[c] - mx
                if dv < -50.0:
                    dv = -50.0
                esum += math.exp(dv)
            lse_all = mx + math.log(esum)
            lp = mx - lse_all
            if lp < log_eps:
                lp = log_eps
            if n_c >= 2:
                mg = mx - s_buf[n_c - 2]
                mx_o = s_buf[n_c - 2]
                esum_o = 0.0
                for c in range(n_c - 1):
                    dv = s_buf[c] - mx_o
                    if dv < -50.0:
                        dv = -50.0
                    esum_o += math.exp(dv)
                l1mp = (mx_o + math.log(esum_o)) - lse_all
                if l1mp < log_eps:
                    l1mp = log_eps
            else:
                mg = 25.0
                l1mp = log_eps
            mg23 = (s_buf[n_c - 2] - s_buf[n_c - 3]) if n_c >= 3 else 0.0
            ent = 0.0
            for c in range(n_c):
                dv = s_buf[c] - lse_all
                if dv < -50.0:
                    dv = -50.0
                pr = math.exp(dv)
                ent -= pr * math.log(pr if pr > 1e-12 else 1e-12)

            sum_lp += lp
            if lp < min_lp:
                min_lp = lp
            sum_l1mp += l1mp
            if l1mp > max_l1mp:
                max_l1mp = l1mp
            if mg < min_mg:
                min_mg = mg
                wcyc = t
            if mg > max_mg:
                max_mg = mg
            sum_mg += mg
            sum_ent += ent
            if ent > max_ent:
                max_ent = ent
            sum_t2_mg += math.tanh(mg * 0.5)
            if mg23 < min_mg23:
                min_mg23 = mg23
            if mg23 > max_mg23:
                max_mg23 = mg23

        prod_p = math.exp(sum_lp * scale)
        min_pm = math.exp(min_lp)
        acc = b_adj
        acc += inv_sd_w[0] * (sum_lp * scale)
        acc += inv_sd_w[1] * min_lp
        acc += inv_sd_w[2] * (sum_l1mp * scale)
        acc += inv_sd_w[3] * min_mg
        acc += inv_sd_w[4] * (sum_mg * scale)
        acc += inv_sd_w[5] * (sum_ent * scale)
        # 15 bounded score features (indices 6..20)
        acc += inv_sd_w[6] * max_l1mp
        acc += inv_sd_w[7] * max_ent
        acc += inv_sd_w[8] * prod_p
        acc += inv_sd_w[9] * min_pm
        acc += inv_sd_w[10] * (sum_t2_mg * scale)
        acc += inv_sd_w[11] * math.tanh(min_mg * 0.5)
        acc += inv_sd_w[12] * math.tanh(min_mg * 0.25)
        acc += inv_sd_w[13] * (3.0 - min_mg if min_mg < 3.0 else 0.0)
        acc += inv_sd_w[14] * (2.0 - min_mg if min_mg < 2.0 else 0.0)
        acc += inv_sd_w[15] * (0.90 - prod_p if prod_p < 0.90 else 0.0)
        acc += inv_sd_w[16] * (0.85 - prod_p if prod_p < 0.85 else 0.0)
        one_mp = 1.0 - prod_p
        acc += inv_sd_w[17] * math.log(one_mp if one_mp > 1e-6 else 1e-6)
        acc += inv_sd_w[18] * (max_mg - min_mg)
        acc += inv_sd_w[19] * min_mg23
        acc += inv_sd_w[20] * max_mg23

        pos = 21
        for j in range(n_unc):
            u0 = float(u1_tnu[0, i, j])
            u_mx = u0
            u_mn = u0
            u_sm = u0
            for t in range(1, n_cyc):
                uc = float(u1_tnu[t, i, j])
                if uc > u_mx:
                    u_mx = uc
                if uc < u_mn:
                    u_mn = uc
                u_sm += uc
            acc += inv_sd_w[pos] * u_mx
            acc += inv_sd_w[pos + 1] * u_mn
            acc += inv_sd_w[pos + 2] * (u_sm * inv_t)
            pos += 3

        for k in range(n_t2):
            j = t2_idx[k]
            v2_0 = float(u2_tnu[0, i, j])
            d0 = float(u1_tnu[0, i, j]) - v2_0
            t2_mx = v2_0
            t2_mn = v2_0
            d_mn = d0
            d_mx = d0
            for t in range(1, n_cyc):
                v2_t = float(u2_tnu[t, i, j])
                dt = float(u1_tnu[t, i, j]) - v2_t
                if v2_t > t2_mx:
                    t2_mx = v2_t
                if v2_t < t2_mn:
                    t2_mn = v2_t
                if dt < d_mn:
                    d_mn = dt
                if dt > d_mx:
                    d_mx = dt
            acc += inv_sd_w[pos] * t2_mx
            acc += inv_sd_w[pos + 1] * t2_mn
            acc += inv_sd_w[pos + 2] * d_mn
            acc += inv_sd_w[pos + 3] * d_mx
            pos += 4

        low_c = 4.0 - min_mg if min_mg < 4.0 else 0.0
        for k in range(n_wc):
            j = wcyc_idx[k]
            sgn = wcyc_sign[k]
            u0 = float(u1_tnu[0, i, j])
            u_bad = u0
            for t in range(1, n_cyc):
                uc = float(u1_tnu[t, i, j])
                if sgn < 0.0:
                    if uc < u_bad:
                        u_bad = uc
                else:
                    if uc > u_bad:
                        u_bad = uc
            w_u = float(u1_tnu[wcyc, i, j])
            acc += inv_sd_w[pos] * (low_c * u_bad)
            acc += inv_sd_w[pos + 1] * w_u
            acc += inv_sd_w[pos + 2] * (low_c * w_u)
            pos += 3

        out[i] = np.float32(acc)
    return out


def score_abstain_v8(
    logits_list: Sequence[np.ndarray],
    unc_list: Sequence,
    version: str = "lr_v8",
) -> np.ndarray:
    """Cycle- & channel-count-agnostic Stage-2 abstention score (exact float64 logsumexp, Numba parallel)."""
    model = load_v8_model(version)
    n_cycles = len(logits_list)
    if n_cycles == 0:
        return np.zeros((0,), dtype=np.float32)
    n_beads = logits_list[0].shape[0]
    if n_beads == 0:
        return np.zeros((0,), dtype=np.float32)

    logits_tnc = np.ascontiguousarray(np.stack(logits_list, axis=0), dtype=np.float32)
    if model["abstain_type"] == "logistic_regression_oof_v9":
        u1_tnu = np.ascontiguousarray(np.stack([u[0] for u in unc_list], axis=0), dtype=np.float32)
        u2_tnu = np.ascontiguousarray(np.stack([u[1] for u in unc_list], axis=0), dtype=np.float32)
        return _score_abstain_v9_nb(
            logits_tnc, u1_tnu, u2_tnu,
            model["t2_idx"], model["wcyc_idx"], model["wcyc_sign"],
            model["abstain_inv_sd_w"], model["abstain_b_adj"],
        )
    u1_tnu = np.ascontiguousarray(
        np.stack([u[0] if isinstance(u, tuple) else u for u in unc_list], axis=0),
        dtype=np.float32,
    )
    return _score_abstain_v8_nb(
        logits_tnc, u1_tnu, model["abstain_inv_sd_w"], model["abstain_b_adj"]
    )


def score_abstain_v9(logits_list: Sequence[np.ndarray], unc_list: Sequence) -> np.ndarray:
    return score_abstain_v8(logits_list, unc_list, version="lr_v9")
