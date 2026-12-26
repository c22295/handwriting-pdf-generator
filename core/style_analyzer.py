"""Generic reference image analyzer: detects paper region, ruled lines, ink color/width/slant,
reconstructs clean blank paper with matching grain, and saves preview overlays.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import find_peaks

from .font_manager import get_font_manager
from .utils import (
    bgr_to_rgb,
    load_image_rgb,
    rgb_to_bgr,
    rgb_to_hex,
    rgb_to_lab,
    save_image_rgb,
    write_json,
)


@dataclass
class StyleProfile:
    # Paper & background geometry
    ref_image_path: str
    clean_paper_path: str
    overlay_preview_path: str
    ref_width: int
    ref_height: int
    paper_width: int
    paper_height: int
    has_background: bool
    paper_quad: Optional[List[List[float]]] = None  # 4x2 in ref image coords (TL, TR, BR, BL)
    H_img_to_paper: Optional[List[List[float]]] = None
    H_paper_to_img: Optional[List[List[float]]] = None

    # Paper appearance
    paper_color_rgb: List[int] = field(default_factory=lambda: [232, 228, 220])
    paper_noise_std: float = 2.0
    has_ruled_lines: bool = False
    ruled_spacing_px: float = 0.0
    ruled_first_y: float = 0.0

    # Ink appearance
    ink_color_rgb: List[int] = field(default_factory=lambda: [35, 34, 38])
    ink_color_hex: str = "#232226"
    ink_opacity: float = 0.88
    stroke_width_px: float = 2.6
    stroke_ratio: float = 0.08
    ink_blur_sigma: float = 0.45

    # Writing layout metrics (in upright paper coordinates)
    font_size_px: float = 40.0
    line_spacing_px: float = 64.0
    margin_left_px: float = 80.0
    margin_right_px: float = 70.0
    margin_top_px: float = 80.0
    margin_bottom_px: float = 90.0
    slant_deg: float = 0.0
    messiness: float = 0.65
    cursiveness: float = 0.6
    char_aspect_x: float = 1.0
    letter_spacing_ratio: float = -0.10

    # Interactive dual-box region settings
    writing_box_norm: List[float] = field(default_factory=lambda: [0.08, 0.08, 0.92, 0.92])
    preserve_outside_writing_box: bool = True
    ruled_mode: str = "auto"  # "auto" | "force" | "none"
    ruled_style: str = "none"  # "none" | "solid" | "dotted"

    # Auto-matched font
    font_id: str = ""
    font_name: str = ""

    # Summary tags for UI display
    summary_tags: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "StyleProfile":
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _quad_opposite_skew_deg(quad: np.ndarray) -> Tuple[float, float]:
    """Measure angle divergence (in degrees) between opposite edges of [TL, TR, BR, BL]."""
    q = quad.astype(np.float32)
    ang_top = float(np.degrees(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])))
    ang_bot = float(np.degrees(np.arctan2(q[2, 1] - q[3, 1], q[2, 0] - q[3, 0])))
    ang_left = float(np.degrees(np.arctan2(q[3, 0] - q[0, 0], q[3, 1] - q[0, 1])))
    ang_right = float(np.degrees(np.arctan2(q[2, 0] - q[1, 0], q[2, 1] - q[1, 1])))
    return abs(ang_top - ang_bot), abs(ang_left - ang_right)


def _repair_shadow_clipped_corner(
    quad: np.ndarray,
    lab_img: np.ndarray,
    ref_lab: np.ndarray,
    w: int,
    h: int,
) -> np.ndarray:
    """Restore a single paper corner clipped diagonally by a dark corner shadow."""
    q = _order_quad_points(quad)
    cur_h_skew, cur_v_skew = _quad_opposite_skew_deg(q)
    cur_max_skew = max(cur_h_skew, cur_v_skew)
    if cur_max_skew <= 3.5:
        return q

    cur_area = abs(cv2.contourArea(q))
    ref_L, ref_a, ref_b = float(ref_lab[0]), float(ref_lab[1]), float(ref_lab[2])
    orig_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(orig_mask, np.int32(q), 255)

    best_q = q
    best_skew = cur_max_skew
    for i in range(4):
        p_prev = q[(i - 1) % 4]
        p_next = q[(i + 1) % 4]
        p_opp = q[(i + 2) % 4]
        pred = p_prev + p_next - p_opp
        pred[0] = float(np.clip(pred[0], 0, w - 1))
        pred[1] = float(np.clip(pred[1], 0, h - 1))

        cand_q = q.copy()
        cand_q[i] = pred
        cand_q = _order_quad_points(cand_q)
        if not cv2.isContourConvex(cand_q.reshape(-1, 1, 2)):
            continue
        cand_area = abs(cv2.contourArea(cand_q))
        if cand_area <= cur_area * 1.01:
            continue

        cand_skew = max(_quad_opposite_skew_deg(cand_q))
        if not (cand_skew <= 2.5 or cand_skew <= cur_max_skew - 3.0):
            continue

        cand_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(cand_mask, np.int32(cand_q), 255)
        added_mask = (cand_mask > 0) & (orig_mask == 0)
        if np.count_nonzero(added_mask) < 50:
            continue
        added_px = lab_img[added_mask]
        med_L = float(np.median(added_px[:, 0]))
        chroma_d = np.hypot(added_px[:, 1] - ref_a, added_px[:, 2] - ref_b)
        med_chroma = float(np.median(chroma_d))
        if (
            med_chroma <= 9.5
            and med_L >= max(35.0, ref_L - 82.0)
            and med_L <= min(250.0, ref_L + 35.0)
        ):
            if cand_skew < best_skew:
                best_skew = cand_skew
                best_q = cand_q

    return _order_quad_points(best_q)


def _is_well_formed_quad(quad: np.ndarray, w: int, h: int) -> bool:
    """Validate convexity, minimum edge lengths, and reasonable corner angles."""
    quad = quad.astype(np.float32)
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return False
    area = abs(cv2.contourArea(quad))
    area_ratio = area / float(w * h)
    if area_ratio < 0.22 or area_ratio > 0.955:
        return False
    edges = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    min_dim = min(w, h)
    if min(edges) < 0.25 * min_dim:
        return False
    # Check interior angles are between 45 and 135 degrees
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle = np.degrees(np.arccos(cos_a))
        if angle < 45.0 or angle > 135.0:
            return False
    return True


def _quad_from_contour(contour: np.ndarray) -> np.ndarray:
    """Approximate a contour to a clean 4-corner convex quadrilateral."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    # Try multiple epsilon values to land on exactly 4 vertices
    for eps_frac in (0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
        if len(approx) == 4:
            return _order_quad_points(approx.reshape(4, 2))
    # Fallback: pick extremal points along diagonals
    pts = hull.reshape(-1, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    diag_quad = np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )
    if len(np.unique(diag_quad, axis=0)) == 4:
        return _order_quad_points(diag_quad)
    rect = cv2.minAreaRect(hull)
    return _order_quad_points(cv2.boxPoints(rect))


def detect_paper_quad(rgb: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
    """Detect whether the image shows a sheet of paper against a background.

    Returns (has_background, quad_4x2_in_original_coords).
    """
    h, w = rgb.shape[:2]
    max_side = 1000.0
    scale = min(1.0, max_side / max(h, w))
    sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    lab = rgb_to_lab(small).astype(np.float32)
    # Sample center 35%x35% (brightest 75th percentile L pixels to ignore dark ink strokes)
    cy0, cy1 = int(sh * 0.325), int(sh * 0.675)
    cx0, cx1 = int(sw * 0.325), int(sw * 0.675)
    center_lab = lab[cy0:cy1, cx0:cx1].reshape(-1, 3)
    l_thresh = np.percentile(center_lab[:, 0], 60)
    bright_px = center_lab[center_lab[:, 0] >= l_thresh]
    if len(bright_px) < 50:
        bright_px = center_lab
    paper_ref = np.median(bright_px, axis=0)

    # Also measure central paper color spread so textured/cream/shadowed paper adapts automatically
    ref_L, ref_a, ref_b = paper_ref
    dL = lab[:, :, 0] - ref_L
    da = lab[:, :, 1] - ref_a
    db = lab[:, :, 2] - ref_b
    # Weight chroma more strongly than lightness so paper shadows stay inside the paper mask
    # while distinct background sheets (different tone/brightness) stay cleanly separated
    chroma_dist = np.sqrt(da * da + db * db)
    light_dist_dark = np.maximum(0.0, -dL)  # shadow darker than center
    light_dist_bright = np.maximum(0.0, dL)  # highlight brighter than center
    dist = np.sqrt((chroma_dist * 3.1) ** 2 + (light_dist_dark * 0.62) ** 2 + (light_dist_bright * 0.85) ** 2)

    # Estimate central background noise / variance (ignore ink by using lower-middle quantiles)
    center_dist = dist[cy0:cy1, cx0:cx1]
    spread = float(np.percentile(center_dist, 65))
    thr = float(np.clip(spread * 2.3 + 16.0, 20.0, 44.0))

    # Candidate paper mask
    mask = (dist <= thr).astype(np.uint8) * 255
    # Reject obviously darker regions compared to paper reference (desks, dark background sheets)
    dark_cut = max(25.0, ref_L - 52.0)
    mask[lab[:, :, 0] < dark_cut] = 0

    # Subtract strong sheet-edge gradients lightly only if they are darker than paper center
    # Fill handwritten strokes inside paper via morphological close (moderate kernel to avoid bridging sheets)
    k_close = max(9, int(round(min(sw, sh) * 0.019)) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Break thin bridges to background papers using a clean opening
    k_open = max(7, int(round(min(sw, sh) * 0.022)) | 1)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    # Keep the connected component covering the center (or largest overlapping center box)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return False, None

    center_labels = labels[cy0:cy1, cx0:cx1]
    best_label = -1
    best_count = 0
    for lbl in range(1, num_labels):
        cnt = int(np.count_nonzero(center_labels == lbl))
        if cnt > best_count:
            best_count = cnt
            best_label = lbl
    if best_label == -1 or best_count < 0.05 * center_labels.size:
        best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    comp = (labels == best_label).astype(np.uint8) * 255
    comp_area_ratio = float(np.count_nonzero(comp)) / float(sw * sh)
    # If component already covers nearly the whole frame, treat as full-bleed paper
    if comp_area_ratio > 0.965 or comp_area_ratio < 0.18:
        return False, None

    # Fill internal holes (e.g. dense math formula blocks)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, None
    largest = max(contours, key=cv2.contourArea)

    # Refine edges against strong color/lightness gradients: test direct quad approximation
    quad_small = _quad_from_contour(largest)
    if not _is_well_formed_quad(quad_small, sw, sh):
        return False, None

    # Restore a single corner clipped diagonally by a heavy corner shadow
    quad_small = _repair_shadow_clipped_corner(quad_small, lab, paper_ref, sw, sh)

    # Slightly verify that pixels just outside the quad actually differ from paper (real background exists)
    quad_mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillConvexPoly(quad_mask, np.int32(quad_small), 255)
    # Erode a tiny bit so edges don't include desk shadows/halos
    quad_area_ratio = float(np.count_nonzero(quad_mask)) / float(sw * sh)
    # If the quad leaves significant margin on at least 2 edges or total outside area >= 7%
    outside_ratio = 1.0 - quad_area_ratio
    if outside_ratio < 0.045:
        return False, None

    # Check contrast between paper interior and exterior region
    exterior_mask = (quad_mask == 0)
    if np.count_nonzero(exterior_mask) > 100:
        ext_dist_med = float(np.median(dist[exterior_mask]))
        int_dist_med = float(np.median(dist[quad_mask > 0]))
        if ext_dist_med < int_dist_med + 10.0:
            # Exterior looks almost identical to paper (no real background)
            return False, None
        ext_L = lab[:, :, 0][exterior_mask]
        ext_L_med = float(np.median(ext_L))
        ext_chroma_med = float(np.median(chroma_dist[exterior_mask]))
        if (
            outside_ratio < 0.12
            and ext_chroma_med < 3.0
            and (ref_L - ext_L_med) < 38.0
            and float(np.percentile(ext_L, 85)) <= min(246.0, ref_L + 24.0)
        ):
            # Exterior is just shadowed/curved edges of the same full-page sheet
            return False, None

    # Refine edges: ensure no corner accidentally lands inside a much darker background region
    quad_orig = quad_small / scale
    quad_orig[:, 0] = np.clip(quad_orig[:, 0], 0, w - 1)
    quad_orig[:, 1] = np.clip(quad_orig[:, 1], 0, h - 1)
    # Ink-immune local bright-pixel paper stats (ignores dark handwritten strokes right near paper edge)
    def _patch_paper_stats(sx: float, sy: float, half: int = 7) -> Optional[Tuple[float, float]]:
        ix, iy = int(round(sx)), int(round(sy))
        x0, x1 = max(0, ix - half), min(w, ix + half + 1)
        y0, y1 = max(0, iy - half), min(h, iy + half + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        patch = lab_full[y0:y1, x0:x1].reshape(-1, 3)
        l_cut = float(np.percentile(patch[:, 0], 70))
        bright = patch[patch[:, 0] >= l_cut]
        if len(bright) < 5:
            bright = patch
        bright_L = float(np.median(bright[:, 0]))
        med_a = float(np.median(bright[:, 1]))
        med_b = float(np.median(bright[:, 2]))
        chroma_err = float(np.hypot(med_a - ref_a, med_b - ref_b))
        return bright_L, chroma_err

    # Trim protruding corner spikes into dark/chromatic background while keeping shadowed paper edges
    lab_full = rgb_to_lab(rgb).astype(np.float32)
    quad_refined = quad_orig.copy()
    for idx in range(4):
        cx, cy = quad_refined[idx]
        st = _patch_paper_stats(cx, cy, half=8)
        if st is not None:
            mean_L, chroma_err = st
            if mean_L < ref_L - 78.0 or chroma_err > 8.5 or (mean_L < ref_L - 50.0 and chroma_err > 4.5):
                center_pt = quad_refined.mean(axis=0)
                for t in np.linspace(0.03, 0.22, 10):
                    cand = quad_refined[idx] * (1.0 - t) + center_pt * t
                    cst = _patch_paper_stats(cand[0], cand[1], half=6)
                    if cst is not None and cst[0] >= ref_L - 54.0 and cst[1] <= 7.0:
                        quad_refined[idx] = cand
                        break

    # 4-edge ink-immune outward expansion (uniform shift + independent endpoint tilt)
    # Captures shadowed top-right and right edges flush to true paper border without pulling in desk/background
    init_skew = max(*_quad_opposite_skew_deg(quad_refined))
    skew_limit = max(6.5, min(8.0, init_skew + 1.5))

    def _quad_angles_ok(q: np.ndarray, max_opp_skew: float = skew_limit) -> bool:
        if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
            return False
        for k in range(4):
            v1 = q[(k - 1) % 4] - q[k]
            v2 = q[(k + 1) % 4] - q[k]
            denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
            ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))
            if ang < 50.0 or ang > 130.0:
                return False
        h_sk, v_sk = _quad_opposite_skew_deg(q)
        if max(h_sk, v_sk) > max_opp_skew:
            return False
        return True

    def _edge_strip_ok(
        p_a: np.ndarray,
        p_b: np.ndarray,
        ts: np.ndarray,
        min_pass_ratio: float,
        max_chroma: float,
        ref_in_L: Optional[float] = None,
        ref_in_ch: Optional[float] = None,
    ) -> bool:
        ok_cnt = 0
        valid_cnt = 0
        for t in ts:
            pt = p_a * (1.0 - t) + p_b * t
            sx, sy = float(pt[0]), float(pt[1])
            if sx < 1.0 or sx >= w - 1.0 or sy < 1.0 or sy >= h - 1.0:
                continue
            st = _patch_paper_stats(sx, sy, half=7)
            if st is None:
                continue
            valid_cnt += 1
            local_ok = True
            if ref_in_L is not None and ref_in_ch is not None:
                if st[0] < ref_in_L - 26.0 or st[1] > max(2.8, ref_in_ch + 2.2):
                    local_ok = False
            if local_ok and st[0] >= ref_L - 62.0 and st[1] <= max_chroma:
                ok_cnt += 1
        return valid_cnt >= 4 and ok_cnt >= int(np.ceil(valid_cnt * min_pass_ratio))

    edges_order = [(0, 1), (1, 2), (2, 3), (3, 0)]  # top, right, bottom, left
    for edge_idx, (i1, i2) in enumerate(edges_order):
        is_top = (edge_idx == 0)
        max_ch = 4.0 if is_top else 6.2
        centroid = quad_refined.mean(axis=0)
        p1 = quad_refined[i1].copy()
        p2 = quad_refined[i2].copy()
        edge_vec = p2 - p1
        elen = float(np.linalg.norm(edge_vec)) + 1e-6
        n_out = np.array([-edge_vec[1] / elen, edge_vec[0] / elen], dtype=np.float32)
        mid = 0.5 * (p1 + p2)
        if float(np.dot(n_out, mid - centroid)) < 0.0:
            n_out = -n_out

        # Sample paper's local interior reference 14px inward along this edge
        ts_full = np.linspace(0.08, 0.92, 13)
        in_Ls: List[float] = []
        in_chs: List[float] = []
        for t in ts_full:
            pt_in = p1 * (1.0 - t) + p2 * t - n_out * 14.0
            sx_in, sy_in = float(pt_in[0]), float(pt_in[1])
            if 1.0 <= sx_in < w - 1.0 and 1.0 <= sy_in < h - 1.0:
                st_in = _patch_paper_stats(sx_in, sy_in, half=7)
                if st_in is not None:
                    in_Ls.append(st_in[0])
                    in_chs.append(st_in[1])
        ref_in_L = float(np.median(in_Ls)) if in_Ls else None
        ref_in_ch = float(np.median(in_chs)) if in_chs else None

        # Phase A: uniform outward shift
        best_shift = 0.0
        for shift in range(4, 97, 4):
            cand_p1 = np.array([np.clip(p1[0] + n_out[0] * shift, 0, w - 1), np.clip(p1[1] + n_out[1] * shift, 0, h - 1)], dtype=np.float32)
            cand_p2 = np.array([np.clip(p2[0] + n_out[0] * shift, 0, w - 1), np.clip(p2[1] + n_out[1] * shift, 0, h - 1)], dtype=np.float32)
            cand_q = quad_refined.copy()
            cand_q[i1], cand_q[i2] = cand_p1, cand_p2
            if _quad_angles_ok(cand_q) and _edge_strip_ok(
                cand_p1, cand_p2, ts_full, 0.68, max_ch, ref_in_L=ref_in_L, ref_in_ch=ref_in_ch
            ):
                best_shift = float(shift)
            else:
                break
        if best_shift > 0.0:
            quad_refined[i1] = np.array([np.clip(p1[0] + n_out[0] * best_shift, 0, w - 1), np.clip(p1[1] + n_out[1] * best_shift, 0, h - 1)], dtype=np.float32)
            quad_refined[i2] = np.array([np.clip(p2[0] + n_out[0] * best_shift, 0, w - 1), np.clip(p2[1] + n_out[1] * best_shift, 0, h - 1)], dtype=np.float32)

        # Phase B: independent single-endpoint outward tilt (lets shadowed TR corner climb cleanly)
        for end_idx, other_idx, ts_half in (
            (i1, i2, np.linspace(0.06, 0.48, 7)),
            (i2, i1, np.linspace(0.52, 0.94, 7)),
        ):
            base_pt = quad_refined[end_idx].copy()
            other_pt = quad_refined[other_idx].copy()
            best_end_shift = 0.0
            for shift in range(4, 97, 4):
                cand_end = np.array(
                    [np.clip(base_pt[0] + n_out[0] * shift, 0, w - 1), np.clip(base_pt[1] + n_out[1] * shift, 0, h - 1)],
                    dtype=np.float32,
                )
                cand_q = quad_refined.copy()
                cand_q[end_idx] = cand_end
                pa, pb = (cand_end, other_pt) if end_idx == i1 else (other_pt, cand_end)
                if _quad_angles_ok(cand_q) and _edge_strip_ok(
                    pa, pb, ts_half, 0.72, max_ch, ref_in_L=ref_in_L, ref_in_ch=ref_in_ch
                ):
                    best_end_shift = float(shift)
                else:
                    break
            if best_end_shift > 0.0:
                quad_refined[end_idx] = np.array(
                    [np.clip(base_pt[0] + n_out[0] * best_end_shift, 0, w - 1), np.clip(base_pt[1] + n_out[1] * best_end_shift, 0, h - 1)],
                    dtype=np.float32,
                )

    quad_refined = _order_quad_points(quad_refined)
    if max(*_quad_opposite_skew_deg(quad_refined)) > 3.5:
        quad_refined = _repair_shadow_clipped_corner(quad_refined, lab_full, paper_ref, w, h)
    if abs(cv2.contourArea(quad_refined)) / float(w * h) >= 0.96:
        return False, None
    return True, quad_refined


def _find_periodic_rows(
    mask: np.ndarray,
    h: int,
    w: int,
    cov_ratio: float,
    ruled_mode: str,
) -> Optional[Tuple[float, List[float]]]:
    """Find consistent periodic horizontal line rows from a binary line mask."""
    x0_s, x1_s = int(round(w * 0.16)), int(round(w * 0.84))
    strip_w = max(1, x1_s - x0_s)
    proj = (mask[:, x0_s:x1_s] > 0).sum(axis=1).astype(np.float32)
    border_y = max(4, int(h * 0.02))
    proj[:border_y] = 0
    proj[-border_y:] = 0

    min_row_coverage = strip_w * cov_ratio
    if float(np.mean(proj >= min_row_coverage)) > 0.45:
        return None
    min_dist = max(16, int(h * 0.014))
    peaks, _ = find_peaks(proj, height=min_row_coverage, distance=min_dist)
    if len(peaks) < 5 or (peaks[-1] - peaks[0]) < h * 0.30:
        return None

    diffs = np.diff(peaks).astype(np.float32)
    med_spacing = float(np.median(diffs))
    if med_spacing < 16.0 or med_spacing > h * 0.15:
        return None

    consistent = []
    for d in diffs:
        ratio = d / med_spacing
        nearest_int = max(1, round(ratio))
        if abs(ratio - nearest_int) < 0.15:
            consistent.append(d / nearest_int)
    min_consistent = 3 if ruled_mode == "force" else max(4, int(len(diffs) * 0.65))

    spacing = 0.0
    if len(consistent) >= min_consistent:
        sp_cand = float(np.median(consistent))
        std_ratio = float(np.std(consistent) / max(sp_cand, 1.0))
        if std_ratio <= (0.16 if ruled_mode == "force" else 0.12):
            spacing = sp_cand

    if spacing <= 0.0:
        # Fallback: autocorrelation period finder (handles multi-scale dot grids & masked rows)
        p_z = proj - float(proj.mean())
        acf = np.correlate(p_z, p_z, mode="full")[len(p_z) - 1 :]
        acf = acf / (float(acf[0]) + 1e-6)
        lo_lag = max(18, int(h * 0.018))
        hi_lag = min(len(acf) - 1, int(h * 0.12))
        if hi_lag <= lo_lag:
            return None
        acf_peaks, _ = find_peaks(acf[lo_lag:hi_lag], height=0.25, distance=12)
        if len(acf_peaks) == 0:
            return None
        cand_lags = [(int(lg + lo_lag), float(acf[lg + lo_lag])) for lg in acf_peaks]
        cand_lags.sort(key=lambda x: (x[1] + (0.04 if x[0] >= 30 else 0.0)), reverse=True)
        spacing = float(cand_lags[0][0])

    # Align a complete regular periodic grid covering all rows
    phases = [float(y) % spacing for y in peaks]
    ang = np.array(phases) / spacing * (2.0 * np.pi)
    mean_ang = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))) % (2.0 * np.pi)
    phase = mean_ang / (2.0 * np.pi) * spacing
    y_start_min = max(border_y, int(peaks[0]) - int(spacing * 0.25))
    y_end_max = min(h - border_y, int(peaks[-1]) + int(spacing * 0.25))
    k0 = int(np.floor((y_start_min - phase) / spacing))
    ruled_ys: List[float] = []
    yk = phase + k0 * spacing
    while yk <= y_end_max:
        if border_y <= yk <= h - border_y:
            ruled_ys.append(float(yk))
        yk += spacing
    if len(ruled_ys) < 5:
        return None
    return spacing, ruled_ys


def _detect_ruled_lines(
    paper_rgb: np.ndarray,
    ruled_mode: str = "auto",
) -> Tuple[bool, float, float, np.ndarray, List[float], str]:
    """Detect periodic horizontal solid OR dotted/dashed ruled lines on upright paper.

    Checks solid lines first (immune to handwriting), then extracts isolated tiny printed dots
    to detect dotted/dashed notebooks without ever falsely triggering on blank handwritten sheets.
    """
    h, w = paper_rgb.shape[:2]
    empty_mask = np.zeros((h, w), dtype=np.uint8)
    if ruled_mode == "none":
        return False, 0.0, 0.0, empty_mask, [], "none"

    gray = cv2.cvtColor(paper_rgb, cv2.COLOR_RGB2GRAY)
    k_bg_h = max(11, int(round(h * 0.015)) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, k_bg_h)))
    diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0, 255).astype(np.uint8)

    # Path A: Solid continuous horizontal lines (short height=2 kernel tolerates 1.5-2.5 deg manual tilt)
    horiz_w = max(55, int(round(w * 0.09)))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_w, 2))
    diff_norm = (diff >= 6).astype(np.uint8) * 255
    horiz_lines = cv2.morphologyEx(diff_norm, cv2.MORPH_OPEN, horiz_kernel)

    lab = rgb_to_lab(paper_rgb).astype(np.float32)
    b_ch = lab[:, :, 2]
    a_ch = lab[:, :, 1]
    k_ch = max(15, int(round(h * 0.02)) | 1)
    b_bg = cv2.GaussianBlur(b_ch, (1, k_ch), 0)
    a_bg = cv2.GaussianBlur(a_ch, (1, k_ch), 0)
    chroma_line = ((np.abs(b_ch - b_bg) >= 6.0) | (np.abs(a_ch - a_bg) >= 6.0)).astype(np.uint8) * 255
    horiz_chroma = cv2.morphologyEx(chroma_line, cv2.MORPH_OPEN, horiz_kernel)
    solid_mask = cv2.bitwise_or(horiz_lines, horiz_chroma)

    solid_res = _find_periodic_rows(
        solid_mask, h, w, cov_ratio=(0.24 if ruled_mode == "force" else 0.34), ruled_mode=ruled_mode
    )
    if solid_res is not None:
        spacing, ruled_ys = solid_res
        ruled_style = "solid"
        line_mask_used = solid_mask
    else:
        # Path B: Dotted / dashed horizontal lines — keep ONLY tiny isolated printed dots!
        # Threshold >= 10 rejects random paper grain noise; area/size cap rejects all handwriting strokes
        dot_raw = ((diff >= 10) & (diff <= 130)).astype(np.uint8) * 255
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(dot_raw, connectivity=8)
        tiny_dots = np.zeros_like(dot_raw)
        for lbl in range(1, num_cc):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if 2 <= area <= 80 and cw <= 14 and ch <= 8:
                tiny_dots[labels == lbl] = 255

        # Bridge dot gaps horizontally (height=3 survives mild page curve without merging ~50px rows)
        bridge_w = max(15, int(round(w * 0.028)) | 1)
        dot_bridged = cv2.morphologyEx(
            tiny_dots, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_w, 3))
        )
        dot_open_w = max(56, int(round(w * 0.09)))
        dotted_mask = cv2.morphologyEx(
            dot_bridged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (dot_open_w, 1))
        )
        dotted_res = _find_periodic_rows(
            dotted_mask, h, w, cov_ratio=(0.16 if ruled_mode == "force" else 0.22), ruled_mode=ruled_mode
        )
        if dotted_res is None:
            return False, 0.0, 0.0, empty_mask, [], "none"
        spacing, ruled_ys = dotted_res
        ruled_style = "dotted"
        line_mask_used = dotted_mask

    # Build protection mask covering faint dots/lines on every periodic grid row
    band_mask = np.zeros((h, w), dtype=np.uint8)
    half_band = max(2, int(round(spacing * 0.09)))
    for y_r in ruled_ys:
        y0 = max(0, int(round(y_r)) - half_band)
        y1 = min(h, int(round(y_r)) + half_band + 1)
        band_mask[y0:y1, :] = 255
    faint_features = ((diff >= 5) & (diff <= 110)).astype(np.uint8) * 255 if ruled_style == "dotted" else ((diff >= 5) & (diff <= 75)).astype(np.uint8) * 255
    combined_dil = cv2.dilate(line_mask_used, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    feature_union = cv2.bitwise_or(combined_dil, faint_features)
    protected = cv2.bitwise_and(band_mask, feature_union)

    first_y = float(ruled_ys[0])
    return True, spacing, first_y, protected, ruled_ys, ruled_style


def _repair_ruled_lines(
    clean_rgb: np.ndarray,
    orig_paper_rgb: np.ndarray,
    inpaint_mask: np.ndarray,
    ruled_ys: List[float],
    spacing: float,
) -> np.ndarray:
    """Restore dotted/solid ruled lines where old handwriting was erased & inpainted."""
    if not ruled_ys or spacing < 12.0:
        return clean_rgb
    h, w = clean_rgb.shape[:2]
    out = clean_rgb.astype(np.float32)
    orig_f = orig_paper_rgb.astype(np.float32)
    half_b = max(2, int(round(spacing * 0.08)))
    x_lo, x_hi = max(0, int(round(w * 0.06))), min(w, int(round(w * 0.94)))

    # Collect clean residual samples (line/dots minus local smooth paper background) per row
    row_residuals: List[Optional[np.ndarray]] = []
    k_bg_h = max(11, int(round(h * 0.015)) | 1)
    se_v = cv2.getStructuringElement(cv2.MORPH_RECT, (5, k_bg_h))
    orig_bg = cv2.morphologyEx(orig_paper_rgb, cv2.MORPH_CLOSE, se_v).astype(np.float32)

    for y_r in ruled_ys:
        yc = int(round(y_r))
        y0, y1 = max(0, yc - half_b), min(h, yc + half_b + 1)
        if y1 - y0 < 3:
            row_residuals.append(None)
            continue
        strip_mask = inpaint_mask[y0:y1, x_lo:x_hi]
        clean_cols = np.where((strip_mask > 0).sum(axis=0) == 0)[0]
        if len(clean_cols) >= 70:
            res_strip = np.clip(orig_f[y0:y1, x_lo:x_hi] - orig_bg[y0:y1, x_lo:x_hi], -55.0, 2.0)
            # Keep longest contiguous clean horizontal run when possible for natural dot rhythm
            splits = np.where(np.diff(clean_cols) > 1)[0] + 1
            runs = np.split(clean_cols, splits)
            best_run = max(runs, key=len)
            if len(best_run) >= 48:
                row_residuals.append(res_strip[:, best_run, :])
            else:
                row_residuals.append(res_strip[:, clean_cols[: min(len(clean_cols), 160)], :])
        else:
            row_residuals.append(None)

    # Fallback residual from cleanest row on the sheet
    fallback_res = None
    valid_res = [r for r in row_residuals if r is not None]
    if valid_res:
        fallback_res = max(valid_res, key=lambda a: a.shape[1])

    for i_r, y_r in enumerate(ruled_ys):
        res = row_residuals[i_r] if row_residuals[i_r] is not None else fallback_res
        if res is None or res.shape[1] < 24:
            continue
        yc = int(round(y_r))
        y0, y1 = max(0, yc - half_b), min(h, yc + half_b + 1)
        strip_h = y1 - y0
        if res.shape[0] != strip_h:
            res_use = cv2.resize(res, (res.shape[1], strip_h), interpolation=cv2.INTER_LINEAR)
        else:
            res_use = res
        # Tile horizontally to full paper width
        reps = int(np.ceil(w / float(res_use.shape[1]))) + 1
        tiled = np.tile(res_use, (1, reps, 1))[:, :w, :]
        # Soft feather mask restricted strictly to inpainted columns along this ruled row
        m_strip = (inpaint_mask[y0:y1, :] > 0).astype(np.float32)
        if m_strip.max() <= 0:
            continue
        m_soft = cv2.GaussianBlur(m_strip, (5, 3), 0)[:, :, None]
        out[y0:y1, :, :] = np.clip(out[y0:y1, :, :] + tiled * m_soft, 0.0, 255.0)

    return np.clip(out, 0, 255).astype(np.uint8)


def _extract_ink_and_clean_paper(
    paper_rgb: np.ndarray,
    ruled_lines_mask: np.ndarray,
    writing_box_px: Optional[Tuple[int, int, int, int]] = None,
    preserve_outside: bool = True,
    ruled_ys: Optional[List[float]] = None,
    ruled_spacing: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, float, List[int]]:
    """Segment fine handwriting ink via hysteresis thresholding, preserve headers outside ROI,
    inpaint erased strokes, and seamlessly restore dotted/solid ruled lines.
    """
    h, w = paper_rgb.shape[:2]
    # Tighter illumination closing kernel handles curved notebook pages & spine shadows cleanly
    k_bg = max(17, min(31, int(round(min(w, h) * 0.024)) | 1))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    bg_rgb = cv2.morphologyEx(paper_rgb, cv2.MORPH_CLOSE, se)
    bg_smooth = cv2.GaussianBlur(bg_rgb, (0, 0), sigmaX=max(1.8, k_bg * 0.13))

    # Darkness difference (handles black/gray/pencil/dark blue ink on any light paper)
    diff_rgb = np.maximum(0.0, bg_smooth.astype(np.float32) - paper_rgb.astype(np.float32))
    diff_max = diff_rgb.max(axis=2)
    diff_mean = diff_rgb.mean(axis=2)

    # Chroma difference (handles vibrant blue/red/green ink even if lightness diff is modest)
    lab = rgb_to_lab(paper_rgb).astype(np.float32)
    bg_lab = rgb_to_lab(bg_smooth).astype(np.float32)
    chroma_diff = np.sqrt((lab[:, :, 1] - bg_lab[:, :, 1]) ** 2 + (lab[:, :, 2] - bg_lab[:, :, 2]) ** 2)

    score = np.maximum(0.5 * diff_max + 0.5 * diff_mean, chroma_diff * 1.65)

    # Compute ROI mask strictly inside writing_box_px so headers/spines never skew Otsu threshold
    roi_mask = np.ones((h, w), dtype=bool)
    if writing_box_px is not None:
        bx0, by0, bx1, by1 = writing_box_px
        bx0 = max(0, min(w - 2, int(round(bx0))))
        by0 = max(0, min(h - 2, int(round(by0))))
        bx1 = max(bx0 + 2, min(w, int(round(bx1))))
        by1 = max(by0 + 2, min(h, int(round(by1))))
        roi_mask[:, :] = False
        roi_mask[by0:by1, bx0:bx1] = True

    score_u8 = np.clip(score, 0, 255).astype(np.uint8)
    roi_scores = score_u8[roi_mask]
    if roi_scores.size > 100:
        otsu_thr, _ = cv2.threshold(roi_scores.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        otsu_thr, _ = cv2.threshold(score_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Two-stage hysteresis thresholding catches thin/light gel-pen strokes without picking up dot grids
    high_thr = float(np.clip(otsu_thr * 0.72, 20.0, 44.0))
    low_thr = float(max(11.0, high_thr * 0.48))

    seed_mask = (score >= high_thr)
    cand_mask = (score >= low_thr)

    if np.count_nonzero(ruled_lines_mask) > 0:
        # Exclude pure ruled/dotted pixels unless strong dark ink crosses right through the line
        strong_cross = (score >= max(high_thr * 1.15, 30.0))
        line_only = (ruled_lines_mask > 0) & (~strong_cross)
        seed_mask = seed_mask & (~line_only)
        cand_mask = cand_mask & (~line_only)

    # Top-only header guard: preserve printed header above blue box (y < by0),
    # while erasing ALL old handwriting across the rest of the green paper sheet
    erase_mask = np.ones((h, w), dtype=bool)
    if preserve_outside and writing_box_px is not None:
        _, by0_g, _, _ = writing_box_px
        by0_g = max(0, min(h - 2, int(round(by0_g))))
        erase_mask[:by0_g, :] = False
        seed_mask = seed_mask & erase_mask
        cand_mask = cand_mask & erase_mask

    # Connected-component hysteresis growth: keep weak stroke tails attached to strong ink seeds
    cand_u8 = cand_mask.astype(np.uint8) * 255
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
    ink_mask = np.zeros_like(cand_u8)
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        comp_bool = (labels == lbl)
        if np.any(seed_mask[comp_bool]):
            ink_mask[comp_bool] = 255
        elif area >= 12 and float(score[comp_bool].max()) >= high_thr * 0.85:
            ink_mask[comp_bool] = 255

    # Estimate paper color and high-frequency grain from clean non-ink, non-line pixels (inside ROI if set)
    clean_zone = (cv2.dilate(ink_mask, np.ones((9, 9), np.uint8)) == 0) & (ruled_lines_mask == 0)
    if np.count_nonzero(clean_zone & roi_mask) > 200:
        clean_zone = clean_zone & roi_mask
    if np.count_nonzero(clean_zone) > 200:
        paper_pixels = paper_rgb[clean_zone]
        paper_color_rgb = [int(round(c)) for c in np.median(paper_pixels, axis=0)]
        gray_paper = cv2.cvtColor(paper_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp = gray_paper - cv2.GaussianBlur(gray_paper, (0, 0), sigmaX=1.8)
        paper_noise_std = float(np.clip(np.std(hp[clean_zone]), 0.8, 7.0))
    else:
        paper_color_rgb = [int(round(c)) for c in np.median(paper_rgb.reshape(-1, 3), axis=0)]
        paper_noise_std = 2.0

    # Dilate ink mask to cover anti-aliased fringes; dilate slightly wider on outer 12px border
    inpaint_mask = cv2.dilate(ink_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    inpaint_border = cv2.dilate(ink_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    b_pad = 12
    border_zone = np.zeros((h, w), dtype=bool)
    border_zone[:b_pad, :] = True
    border_zone[-b_pad:, :] = True
    border_zone[:, :b_pad] = True
    border_zone[:, -b_pad:] = True
    inpaint_mask[border_zone] = inpaint_border[border_zone]

    # Strictly guard ONLY the top header strip above writing_box_px (y < by0)
    if preserve_outside and writing_box_px is not None:
        inpaint_mask[~erase_mask] = 0

    paper_bgr = rgb_to_bgr(paper_rgb)
    if np.count_nonzero(inpaint_mask) > 0:
        clean_bgr = cv2.inpaint(paper_bgr, inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        clean_rgb = bgr_to_rgb(clean_bgr)
        # Re-add matching subtle paper grain inside inpainted regions so they don't look plastic
        rng = np.random.default_rng(42)
        grain = rng.normal(0.0, paper_noise_std * 0.92, size=(h, w, 1)).astype(np.float32)
        grain_rgb = np.repeat(grain, 3, axis=2)
        feather = cv2.GaussianBlur(inpaint_mask.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]
        clean_rgb = np.clip(clean_rgb.astype(np.float32) + grain_rgb * feather, 0, 255).astype(np.uint8)
        # Restore dotted or solid ruled lines over inpainted regions
        if ruled_ys and ruled_spacing >= 12.0:
            clean_rgb = _repair_ruled_lines(clean_rgb, paper_rgb, inpaint_mask, ruled_ys, ruled_spacing)
    else:
        clean_rgb = paper_rgb.copy()

    return ink_mask, clean_rgb, paper_noise_std, paper_color_rgb


def _measure_handwriting_metrics(
    paper_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    ink_mask: np.ndarray,
    has_ruled_lines: bool,
    ruled_spacing_px: float,
) -> dict:
    """Measure ink color, opacity, stroke width, line pitch, margins, slant, and blur sigma."""
    h, w = paper_rgb.shape[:2]
    ink_count = int(np.count_nonzero(ink_mask))

    # Fallback defaults for nearly blank reference sheets
    if ink_count < 80:
        fs = float(np.clip(w / 24.0, 26.0, 58.0))
        ls = float(ruled_spacing_px) if has_ruled_lines else fs * 1.55
        return {
            "ink_color_rgb": [32, 32, 38],
            "ink_opacity": 0.88,
            "stroke_width_px": 2.4,
            "font_size_px": fs,
            "line_spacing_px": ls,
            "margin_left_px": float(w * 0.08),
            "margin_right_px": float(w * 0.07),
            "margin_top_px": float(h * 0.07),
            "margin_bottom_px": float(h * 0.08),
            "slant_deg": 0.0,
            "ink_blur_sigma": 0.35,
            "messiness": 0.62,
            "cursiveness": 0.55,
            "char_aspect_x": 1.0,
            "letter_spacing_ratio": -0.10,
        }

    # 1. Core ink color (erode mask to avoid anti-aliased gray/paper edge mixing)
    core_mask = cv2.erode(ink_mask, np.ones((3, 3), np.uint8))
    sample_mask = core_mask if np.count_nonzero(core_mask) >= 60 else ink_mask
    ink_px = paper_rgb[sample_mask > 0].astype(np.float32)
    lum = 0.299 * ink_px[:, 0] + 0.587 * ink_px[:, 1] + 0.114 * ink_px[:, 2]
    # Take the darkest 35% of core ink pixels to represent true ink pigment without paper bleed
    lum_cut = np.percentile(lum, 35)
    dark_px = ink_px[lum <= lum_cut]
    if len(dark_px) < 15:
        dark_px = ink_px
    ink_color_rgb = [int(round(np.clip(c, 5, 210))) for c in np.median(dark_px, axis=0)]

    # 2. Ink opacity (rich natural pigment matching real pen contrast on paper)
    clean_px = clean_rgb[sample_mask > 0].astype(np.float32)
    paper_lum = float(np.median(0.299 * clean_px[:, 0] + 0.587 * clean_px[:, 1] + 0.114 * clean_px[:, 2]))
    ink_lum = float(np.median(0.299 * dark_px[:, 0] + 0.587 * dark_px[:, 1] + 0.114 * dark_px[:, 2]))
    contrast = max(0.0, (paper_lum - ink_lum) / max(paper_lum, 1.0))
    ink_opacity = float(np.clip(0.82 + 0.14 * contrast, 0.84, 0.94))

    # 3. Continuous sub-pixel stroke width via mean ridge distance inside central paper region
    y0_c, y1_c = int(h * 0.10), int(h * 0.90)
    x0_c, x1_c = int(w * 0.08), int(w * 0.92)
    ink_core_crop = (ink_mask[y0_c:y1_c, x0_c:x1_c] > 0).astype(np.uint8)
    dist_src = ink_core_crop if np.count_nonzero(ink_core_crop) > 80 else (ink_mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(dist_src, cv2.DIST_L2, 5)
    dil = cv2.dilate(dist, np.ones((3, 3), np.uint8))
    ridge = dist[(dist >= dil) & (dist >= 0.75)]
    if len(ridge) > 0:
        # Use trimmed mean (15th-85th percentile) for smooth, non-quantized fine-pen width
        lo_r, hi_r = np.percentile(ridge, [15, 85])
        trimmed = ridge[(ridge >= lo_r) & (ridge <= hi_r)]
        mean_r = float(trimmed.mean()) if len(trimmed) > 0 else float(ridge.mean())
        stroke_width_px = float(np.clip(1.22 * (mean_r - 0.45), 1.65, 3.4))
    else:
        stroke_width_px = 1.95

    # 4. Writing margins (robust 3rd-97th percentiles to ignore tiny stray ink specks)
    ys, xs = np.nonzero(ink_mask > 0)
    x_lo, x_hi = np.percentile(xs, [3, 97])
    y_lo, y_hi = np.percentile(ys, [3, 97])
    margin_left_px = float(np.clip(x_lo, w * 0.04, w * 0.10))
    margin_right_px = float(np.clip(w - x_hi, w * 0.045, w * 0.09))
    margin_top_px = float(np.clip(y_lo, h * 0.035, h * 0.09))
    margin_bottom_px = float(np.clip(h - y_hi, h * 0.04, h * 0.075))

    # 5. Line spacing and font size from horizontal projection
    row_proj = (ink_mask > 0).sum(axis=1).astype(np.float32)
    smooth_sigma = max(2.5, h * 0.004)
    ksize = int(smooth_sigma * 6) | 1
    row_smooth = cv2.GaussianBlur(row_proj.reshape(-1, 1), (1, ksize), smooth_sigma).ravel()
    row_thr = max(float(np.percentile(row_smooth, 50)) * 0.6, float(row_smooth.max()) * 0.10, 4.0)

    # Find text line bands
    in_band = row_smooth >= row_thr
    bands: List[Tuple[int, int]] = []
    start = None
    for y_idx, val in enumerate(in_band):
        if val and start is None:
            start = y_idx
        elif not val and start is not None:
            if y_idx - start >= max(8, int(h * 0.007)):
                bands.append((start, y_idx))
            start = None
    if start is not None and len(in_band) - start >= max(8, int(h * 0.007)):
        bands.append((start, len(in_band)))

    if has_ruled_lines and ruled_spacing_px >= 14.0:
        line_spacing_px = float(ruled_spacing_px)
        font_size_px = float(np.clip(ruled_spacing_px * 0.72, w / 36.0, w / 16.0))
    else:
        band_heights = [b[1] - b[0] for b in bands]
        band_centers = [0.5 * (b[0] + b[1]) for b in bands]
        med_band_h = float(np.median(band_heights)) if band_heights else h * 0.025
        # Derive font size from median text-line height (clamped for natural dense handwriting)
        est_fs = med_band_h * 0.90
        font_size_px = float(np.clip(est_fs, w / 32.0, w / 25.0))
        if len(band_centers) >= 3:
            pitches = np.diff(band_centers)
            valid_pitches = pitches[(pitches >= font_size_px * 1.1) & (pitches <= font_size_px * 2.6)]
            if len(valid_pitches) > 0:
                # 35th percentile reflects continuous prose density instead of tall formula gaps
                line_spacing_px = float(np.percentile(valid_pitches, 35))
            else:
                line_spacing_px = font_size_px * 1.38
        else:
            line_spacing_px = font_size_px * 1.38
        line_spacing_px = float(np.clip(line_spacing_px, font_size_px * 1.24, font_size_px * 1.58))

    # 6. Slant angle via Sobel gradient orientation on ink strokes
    gx = cv2.Sobel(ink_mask.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ink_mask.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    # Near-vertical stroke edges have large |gx| relative to |gy|
    vert_mask = (mag > 80.0) & (np.abs(gx) > np.abs(gy) * 1.5)
    if np.count_nonzero(vert_mask) > 100:
        # Angle of stroke direction away from vertical: atan2(gy, gx)
        angles = np.degrees(np.arctan2(gy[vert_mask], gx[vert_mask]))
        # Fold angles into [-45, 45] (edge normal is perpendicular to stroke)
        folded = ((angles + 90.0) % 180.0) - 90.0
        folded = folded[np.abs(folded) <= 22.0]
        if len(folded) > 50:
            # Weighted average leaning right = positive slant
            slant_deg = float(np.clip(np.median(folded) * 0.55, -10.0, 10.0))
        else:
            slant_deg = 0.0
    else:
        slant_deg = 0.0

    # 7. Camera focus softness (estimate blur sigma from gradient transition width at ink boundary)
    gray_paper = cv2.cvtColor(paper_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge_ring = cv2.dilate(ink_mask, np.ones((3, 3), np.uint8)) - cv2.erode(ink_mask, np.ones((3, 3), np.uint8))
    egx = cv2.Sobel(gray_paper, cv2.CV_32F, 1, 0, ksize=3)
    egy = cv2.Sobel(gray_paper, cv2.CV_32F, 0, 1, ksize=3)
    emag = np.sqrt(egx * egx + egy * egy)
    if np.count_nonzero(edge_ring > 0) > 50:
        med_grad = float(np.median(emag[edge_ring > 0]))
        expected_step = max(25.0, paper_lum - ink_lum) * 2.5
        sharpness = np.clip(med_grad / max(expected_step, 1.0), 0.1, 1.5)
        ink_blur_sigma = float(np.clip(0.48 - 0.30 * sharpness, 0.12, 0.42))
    else:
        ink_blur_sigma = 0.28

    # 8. Estimate cursiveness, aspect ratio, tight letter spacing, and natural messiness
    cv_h = 0.25
    if len(bands) >= 3:
        bh = np.array([b[1] - b[0] for b in bands], dtype=np.float32)
        iqr = float(np.percentile(bh, 75) - np.percentile(bh, 25))
        cv_h = iqr / max(float(np.median(bh)), 1.0)

    num_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats((ink_mask > 0).astype(np.uint8), connectivity=8)
    valid_aspects = []
    wide_cnt = 0
    for lbl in range(1, num_cc):
        area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
        cw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 18 or ch < 6 or cw < 4 or ch > font_size_px * 2.2:
            continue
        aspect = cw / float(ch)
        valid_aspects.append(aspect)
        if aspect > 1.35:
            wide_cnt += 1
    wide_blob_ratio = (wide_cnt / len(valid_aspects)) if valid_aspects else 0.18
    cursiveness = float(np.clip(0.35 + 1.4 * wide_blob_ratio + abs(slant_deg) * 0.03, 0.30, 0.92))
    messiness = float(np.clip(0.45 + 0.45 * cursiveness + cv_h * 0.25, 0.42, 0.85))
    letter_spacing_ratio = float(np.clip(-0.04 - 0.14 * cursiveness, -0.18, -0.02))
    char_aspect_x = float(np.clip(0.96 + 0.14 * wide_blob_ratio, 0.92, 1.12))

    return {
        "ink_color_rgb": ink_color_rgb,
        "ink_opacity": round(ink_opacity, 3),
        "stroke_width_px": round(stroke_width_px, 2),
        "font_size_px": round(font_size_px, 1),
        "line_spacing_px": round(line_spacing_px, 1),
        "margin_left_px": round(margin_left_px, 1),
        "margin_right_px": round(margin_right_px, 1),
        "margin_top_px": round(margin_top_px, 1),
        "margin_bottom_px": round(margin_bottom_px, 1),
        "slant_deg": round(slant_deg, 2),
        "ink_blur_sigma": round(ink_blur_sigma, 2),
        "messiness": round(messiness, 2),
        "cursiveness": round(cursiveness, 2),
        "char_aspect_x": round(char_aspect_x, 3),
        "letter_spacing_ratio": round(letter_spacing_ratio, 3),
    }


def _build_overlay_preview(
    ref_rgb: np.ndarray,
    has_background: bool,
    quad: Optional[np.ndarray],
    paper_w: int,
    paper_h: int,
    H_paper_to_img: Optional[np.ndarray],
    metrics: dict,
    has_ruled_lines: bool,
) -> np.ndarray:
    """Create an annotated preview image showing detected paper quad and writing area."""
    overlay = ref_rgb.copy()
    h, w = overlay.shape[:2]
    thickness = max(3, int(round(min(w, h) * 0.004)))

    # Draw writing area rectangle mapped back to reference photo coordinates
    ml = metrics["margin_left_px"]
    mr = metrics["margin_right_px"]
    mt = metrics["margin_top_px"]
    mb = metrics["margin_bottom_px"]
    inner_pts = np.array(
        [[ml, mt], [paper_w - mr, mt], [paper_w - mr, paper_h - mb], [ml, paper_h - mb]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)

    if has_background and quad is not None and H_paper_to_img is not None:
        # Lightly dim outside background region for visual clarity
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.int32(quad), 255)
        dim = (overlay.astype(np.float32) * 0.58).astype(np.uint8)
        overlay[mask == 0] = dim[mask == 0]
        # Draw paper quad boundary (emerald green)
        cv2.polylines(overlay, [np.int32(quad)], True, (16, 185, 129), thickness)
        for pt in quad:
            cv2.circle(overlay, (int(pt[0]), int(pt[1])), thickness * 2, (16, 185, 129), -1)
        inner_mapped = cv2.perspectiveTransform(inner_pts, H_paper_to_img).reshape(-1, 2)
    else:
        scale_x = w / max(paper_w, 1)
        scale_y = h / max(paper_h, 1)
        inner_mapped = inner_pts.reshape(-1, 2) * np.array([scale_x, scale_y], dtype=np.float32)

    # Writing area boundary (sky blue)
    cv2.polylines(overlay, [np.int32(inner_mapped)], True, (59, 130, 246), max(2, thickness - 1))
    return overlay


def _describe_ink_color(rgb: List[int]) -> str:
    r, g, b = rgb
    max_c, min_c = max(rgb), min(rgb)
    sat = max_c - min_c
    if sat < 26:
        if max_c < 75:
            return "黑色中性笔"
        if max_c < 135:
            return "深灰/铅笔"
        return "浅灰铅笔"
    if b > r + 28 and b >= g:
        return "蓝色墨水"
    if r > b + 30 and r > g + 25:
        return "红色墨水"
    if g > r + 20 and g > b + 15:
        return "绿色墨水"
    return "深色墨水"


def analyze_reference_image(
    image_path: str | Path,
    work_dir: str | Path,
    manual_paper_quad: Optional[List[List[float]]] = None,
    manual_writing_box: Optional[List[float]] = None,
    has_background_override: Optional[bool] = None,
    preserve_outside_writing_box: bool = True,
    ruled_mode: str = "auto",
) -> StyleProfile:
    """Analyze ANY reference handwriting photo and build a reusable StyleProfile.

    Optionally accepts user-adjusted `manual_paper_quad` (4x2 image coords) and
    `manual_writing_box` ([x0, y0, x1, y1] normalized in upright paper [0, 1]).
    """
    src_path = Path(image_path)
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_rgb = load_image_rgb(src_path)
    ref_h, ref_w = ref_rgb.shape[:2]

    # Save a normalized copy inside work_dir (EXIF orientation already applied)
    ref_copy_path = out_dir / "reference.png"
    save_image_rgb(ref_copy_path, ref_rgb)

    if ruled_mode not in {"auto", "force", "none"}:
        ruled_mode = "auto"

    if manual_paper_quad is not None and len(manual_paper_quad) == 4:
        if has_background_override is False:
            has_bg = False
            quad = None
        else:
            raw_q = np.asarray(manual_paper_quad, dtype=np.float32).reshape(4, 2)
            raw_q[:, 0] = np.clip(raw_q[:, 0], 0, ref_w - 1)
            raw_q[:, 1] = np.clip(raw_q[:, 1], 0, ref_h - 1)
            quad = _order_quad_points(raw_q)
            if cv2.isContourConvex(quad.reshape(-1, 1, 2)) and abs(cv2.contourArea(quad)) > 1000.0:
                if has_background_override is None:
                    area_ratio = abs(cv2.contourArea(quad)) / float(ref_w * ref_h)
                    h_sk, v_sk = _quad_opposite_skew_deg(quad)
                    ang_top = abs(float(np.degrees(np.arctan2(quad[1, 1] - quad[0, 1], quad[1, 0] - quad[0, 0]))))
                    ang_left = abs(float(np.degrees(np.arctan2(quad[3, 0] - quad[0, 0], quad[3, 1] - quad[0, 1]))))
                    if area_ratio >= 0.955 and max(h_sk, v_sk) <= 2.5 and max(ang_top, ang_left) <= 2.5:
                        has_bg = False
                        quad = None
                    else:
                        has_bg = True
                else:
                    has_bg = bool(has_background_override)
            else:
                has_bg, quad = detect_paper_quad(ref_rgb)
    else:
        has_bg, quad = detect_paper_quad(ref_rgb)
        if has_background_override is not None:
            has_bg = bool(has_background_override) and (quad is not None)

    H_img_to_paper = None
    H_paper_to_img = None
    if has_bg and quad is not None:
        top_w = float(np.linalg.norm(quad[1] - quad[0]))
        bot_w = float(np.linalg.norm(quad[2] - quad[3]))
        left_h = float(np.linalg.norm(quad[3] - quad[0]))
        right_h = float(np.linalg.norm(quad[2] - quad[1]))
        raw_w = 0.5 * (top_w + bot_w)
        raw_h = 0.5 * (left_h + right_h)
        target_scale = 1.0
        if max(raw_w, raw_h) > 1800.0:
            target_scale = 1800.0 / max(raw_w, raw_h)
        elif raw_w < 900.0:
            target_scale = 900.0 / max(raw_w, 1.0)
        paper_w = max(500, int(round(raw_w * target_scale)))
        paper_h = max(500, int(round(raw_h * target_scale)))
        dst_pts = np.array(
            [[0, 0], [paper_w - 1, 0], [paper_w - 1, paper_h - 1], [0, paper_h - 1]],
            dtype=np.float32,
        )
        H_i2p = cv2.getPerspectiveTransform(quad.astype(np.float32), dst_pts)
        H_p2i = cv2.getPerspectiveTransform(dst_pts, quad.astype(np.float32))
        paper_rgb = cv2.warpPerspective(
            ref_rgb, H_i2p, (paper_w, paper_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        H_img_to_paper = H_i2p.tolist()
        H_paper_to_img = H_p2i.tolist()
    else:
        scale = min(1.0, 1800.0 / max(ref_w, ref_h))
        if ref_w * scale < 900.0 and ref_w < 900:
            scale = 900.0 / max(ref_w, 1)
        paper_w = max(500, int(round(ref_w * scale)))
        paper_h = max(500, int(round(ref_h * scale)))
        if (paper_w, paper_h) != (ref_w, ref_h):
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            paper_rgb = cv2.resize(ref_rgb, (paper_w, paper_h), interpolation=interp)
        else:
            paper_rgb = ref_rgb.copy()

    # Convert optional manual writing box [x0, y0, x1, y1] in [0, 1] to pixel coords
    writing_box_px: Optional[Tuple[int, int, int, int]] = None
    norm_box_out: Optional[List[float]] = None
    if manual_writing_box is not None and len(manual_writing_box) == 4:
        nx0, ny0, nx1, ny1 = (float(np.clip(v, 0.0, 1.0)) for v in manual_writing_box)
        if nx1 < nx0:
            nx0, nx1 = nx1, nx0
        if ny1 < ny0:
            ny0, ny1 = ny1, ny0
        if nx1 - nx0 >= 0.08 and ny1 - ny0 >= 0.08:
            norm_box_out = [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)]
            writing_box_px = (
                int(round(nx0 * paper_w)),
                int(round(ny0 * paper_h)),
                int(round(nx1 * paper_w)),
                int(round(ny1 * paper_h)),
            )

    # Detect solid OR dotted/dashed ruled lines before ink segmentation
    has_ruled, ruled_spacing, ruled_first_y, ruled_mask, ruled_ys, ruled_style = _detect_ruled_lines(
        paper_rgb, ruled_mode=ruled_mode
    )

    # Extract fine ink via hysteresis thresholding and repair ruled/dotted lines on clean blank paper
    ink_mask, clean_rgb, paper_noise_std, paper_color_rgb = _extract_ink_and_clean_paper(
        paper_rgb,
        ruled_mask,
        writing_box_px=writing_box_px,
        preserve_outside=preserve_outside_writing_box,
        ruled_ys=ruled_ys if has_ruled else None,
        ruled_spacing=ruled_spacing if has_ruled else 0.0,
    )

    # Measure handwriting characteristics (strictly inside writing_box_px if specified)
    metrics = _measure_handwriting_metrics(
        paper_rgb, clean_rgb, ink_mask, has_ruled, ruled_spacing
    )

    # If user explicitly drew the blue writing box, honor its exact margins!
    if writing_box_px is not None:
        bx0, by0, bx1, by1 = writing_box_px
        metrics["margin_left_px"] = round(float(bx0), 1)
        metrics["margin_top_px"] = round(float(by0), 1)
        metrics["margin_right_px"] = round(float(paper_w - bx1), 1)
        metrics["margin_bottom_px"] = round(float(paper_h - by1), 1)
    else:
        norm_box_out = [
            round(float(np.clip(metrics["margin_left_px"] / max(paper_w, 1), 0.01, 0.45)), 4),
            round(float(np.clip(metrics["margin_top_px"] / max(paper_h, 1), 0.01, 0.45)), 4),
            round(float(np.clip(1.0 - metrics["margin_right_px"] / max(paper_w, 1), 0.55, 0.99)), 4),
            round(float(np.clip(1.0 - metrics["margin_bottom_px"] / max(paper_h, 1), 0.55, 0.99)), 4),
        ]

    # Auto-match best handwriting font
    stroke_ratio = float(metrics["stroke_width_px"] / max(metrics["font_size_px"], 1.0))
    fm = get_font_manager()
    matched_font = fm.auto_match_font(
        stroke_ratio=stroke_ratio,
        slant_deg=metrics["slant_deg"],
        messiness=metrics["messiness"],
        cursiveness=metrics["cursiveness"],
    )

    # Save clean blank paper & annotated preview overlay
    clean_paper_path = out_dir / "clean_paper.png"
    save_image_rgb(clean_paper_path, clean_rgb)

    overlay_rgb = _build_overlay_preview(
        ref_rgb,
        has_bg,
        quad,
        paper_w,
        paper_h,
        np.array(H_paper_to_img, dtype=np.float32) if H_paper_to_img is not None else None,
        metrics,
        has_ruled,
    )
    overlay_path = out_dir / "debug_overlay.png"
    save_image_rgb(overlay_path, overlay_rgb)

    # Friendly summary tags for UI
    if has_ruled and ruled_style == "dotted":
        paper_tag = "点阵横线本"
    elif has_ruled:
        paper_tag = "横线本纸张"
    else:
        paper_tag = "空白纸张"
    tags = [
        _describe_ink_color(metrics["ink_color_rgb"]),
        f"笔画约 {metrics['stroke_width_px']:.1f}px",
        paper_tag,
        "已保留实拍背景" if has_bg else "纯纸面模式",
    ]

    profile = StyleProfile(
        ref_image_path=str(ref_copy_path),
        clean_paper_path=str(clean_paper_path),
        overlay_preview_path=str(overlay_path),
        ref_width=ref_w,
        ref_height=ref_h,
        paper_width=paper_w,
        paper_height=paper_h,
        has_background=has_bg,
        paper_quad=quad.tolist() if quad is not None else None,
        H_img_to_paper=H_img_to_paper,
        H_paper_to_img=H_paper_to_img,
        paper_color_rgb=paper_color_rgb,
        paper_noise_std=round(paper_noise_std, 2),
        has_ruled_lines=has_ruled,
        ruled_spacing_px=round(ruled_spacing, 2),
        ruled_first_y=round(ruled_first_y, 2),
        ink_color_rgb=metrics["ink_color_rgb"],
        ink_color_hex=rgb_to_hex(metrics["ink_color_rgb"]),
        ink_opacity=metrics["ink_opacity"],
        stroke_width_px=metrics["stroke_width_px"],
        stroke_ratio=round(stroke_ratio, 4),
        ink_blur_sigma=metrics["ink_blur_sigma"],
        font_size_px=metrics["font_size_px"],
        line_spacing_px=metrics["line_spacing_px"],
        margin_left_px=metrics["margin_left_px"],
        margin_right_px=metrics["margin_right_px"],
        margin_top_px=metrics["margin_top_px"],
        margin_bottom_px=metrics["margin_bottom_px"],
        slant_deg=metrics["slant_deg"],
        messiness=metrics["messiness"],
        cursiveness=metrics["cursiveness"],
        char_aspect_x=metrics["char_aspect_x"],
        letter_spacing_ratio=metrics["letter_spacing_ratio"],
        writing_box_norm=norm_box_out,
        preserve_outside_writing_box=bool(preserve_outside_writing_box),
        ruled_mode=ruled_mode,
        ruled_style=ruled_style,
        font_id=matched_font.id,
        font_name=matched_font.name,
        summary_tags=tags,
    )

    write_json(out_dir / "style_profile.json", profile.to_dict())
    return profile
