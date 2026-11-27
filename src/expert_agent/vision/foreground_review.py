from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from .display_orientation import match_rgb_to_native
from .preprocess import ImageData, PreprocessedImage


@dataclass(frozen=True)
class ForegroundOverride:
    center_xy: tuple[float, float]
    foreground_seed: np.ndarray
    fit_exclude: np.ndarray
    input_sha256: str
    source_json: Path | None = None
    analysis_exclude: np.ndarray | None = None


def _native_to_fits_display(array: np.ndarray) -> np.ndarray:
    """Show native FITS row 0 at the bottom, matching diagnostic origin='lower'."""
    return np.flip(np.asarray(array), axis=0)


def _native_y_to_display(y: float, height: int) -> float:
    return float(height - 1) - float(y)


def _display_y_to_native(y: float, height: int) -> float:
    return float(height - 1) - float(y)


def _conservative_core_seed(
    prep: PreprocessedImage, candidate: dict
) -> np.ndarray:
    """Return a compact core seed, never the candidate's whole SEP island."""
    from scipy import ndimage

    label = int(candidate["sep_label"])
    selected = np.asarray(prep.segmentation) == label
    cx, cy = map(float, candidate["centroid_xy"])
    yy, xx = np.indices(selected.shape)
    a = max(float(candidate.get("a_px") or 7.0), 3.0)
    b = max(float(candidate.get("b_px") or a), 3.0)
    theta = float(candidate.get("theta_rad") or 0.0)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dx, dy = xx - cx, yy - cy
    xrot = dx * cos_t + dy * sin_t
    yrot = -dx * sin_t + dy * cos_t
    # SEP a/b are second-moment scales.  A 0.9-scale ellipse deliberately
    # selects a high-surface-brightness initialization core rather than
    # claiming that the full low-threshold island is foreground light.
    compact = selected & ((xrot / a) ** 2 + (yrot / b) ** 2 <= 0.9**2)
    compact = ndimage.binary_closing(compact, iterations=1)
    compact = ndimage.binary_fill_holes(compact)
    labels, count = ndimage.label(compact)
    if count:
        nearest_y = int(np.clip(round(cy), 0, compact.shape[0] - 1))
        nearest_x = int(np.clip(round(cx), 0, compact.shape[1] - 1))
        chosen = int(labels[nearest_y, nearest_x])
        if chosen == 0:
            ids = np.arange(1, count + 1)
            centroids = ndimage.center_of_mass(compact, labels, ids)
            chosen = int(ids[np.argmin([
                (px - cx) ** 2 + (py - cy) ** 2 for py, px in centroids
            ])])
        compact = labels == chosen
    if int(compact.sum()) < 12:
        compact = selected & (np.hypot(xx - cx, yy - cy) <= max(4.0, min(a, b)))
    return np.asarray(compact, dtype=bool)


def _refine_center_from_seed(
    prep: PreprocessedImage,
    seed: np.ndarray,
    annotated_xy: tuple[float, float],
    max_shift_px: float = 3.0,
) -> tuple[float, float]:
    """Refine an approximate human point using only the bright seed core."""
    cx0, cy0 = map(float, annotated_xy)
    yy, xx = np.indices(seed.shape)
    radius = np.hypot(xx - cx0, yy - cy0)
    positive = np.clip(
        np.asarray(prep.image.data, float) - float(prep.background_median),
        0.0,
        None,
    )
    local = np.asarray(seed, bool) & (radius <= 8.0) & np.isfinite(positive)
    values = positive[local]
    if values.size < 6 or not np.any(values > 0):
        return cx0, cy0
    threshold = float(np.percentile(values[values > 0], 55.0))
    weights = np.where(local & (positive >= threshold), positive, 0.0)
    total = float(weights.sum())
    if total <= 0:
        return cx0, cy0
    cx = float(np.sum(weights * xx) / total)
    cy = float(np.sum(weights * yy) / total)
    shift = float(np.hypot(cx - cx0, cy - cy0))
    if shift > max_shift_px:
        scale = max_shift_px / shift
        cx = cx0 + (cx - cx0) * scale
        cy = cy0 + (cy - cy0) * scale
    return cx, cy


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_foreground_override(
    path: str | Path,
    image: ImageData,
    center_xy: tuple[float, float],
    foreground_seed: np.ndarray,
    fit_exclude: np.ndarray,
    analysis_exclude: np.ndarray | None = None,
) -> ForegroundOverride:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = np.asarray(foreground_seed, dtype=bool)
    excluded = np.asarray(fit_exclude, dtype=bool)
    analysis_excluded = (
        np.zeros_like(seed, dtype=bool)
        if analysis_exclude is None
        else np.asarray(analysis_exclude, dtype=bool)
    )
    if (
        seed.shape != image.data.shape
        or excluded.shape != image.data.shape
        or analysis_excluded.shape != image.data.shape
    ):
        raise ValueError("Human foreground masks must match the native image shape")
    cx, cy = map(float, center_xy)
    if not (0 <= cx < image.data.shape[1] and 0 <= cy < image.data.shape[0]):
        raise ValueError("Human foreground centre lies outside the native image")
    if not seed.any():
        raise ValueError("Human foreground seed mask is empty")
    header = image.wcs.to_header() if image.wcs is not None else fits.Header()
    mask_path = path.with_name(path.stem + "_masks.fits")
    fits.HDUList([
        fits.PrimaryHDU(header=header),
        fits.ImageHDU(seed.astype(np.uint8), name="FOREGROUND"),
        fits.ImageHDU(excluded.astype(np.uint8), name="FITEXCL"),
        fits.ImageHDU(analysis_excluded.astype(np.uint8), name="ANALYSIS_EXCLUDE"),
    ]).writeto(mask_path, overwrite=True)
    input_hash = _file_sha256(image.path)
    payload = {
        "format_version": 2,
        "object_id": image.object_id,
        "input_path": str(image.path),
        "band": image.band,
        "input_sha256": input_hash,
        "coordinate_system": "native_numpy_pixels_zero_based_xy",
        "center_xy": [cx, cy],
        "masks_fits": mask_path.name,
        "foreground_hdu": "FOREGROUND",
        "fit_exclude_hdu": "FITEXCL",
        "analysis_exclude_hdu": "ANALYSIS_EXCLUDE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": "human_in_the_loop_foreground_selection",
        "grading_effect": "none_direct; full_pipeline_rerun_required",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return ForegroundOverride(
        (cx, cy), seed, excluded, input_hash, path, analysis_excluded
    )


def load_foreground_override(
    path: str | Path, image: ImageData
) -> ForegroundOverride:
    path = Path(path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("format_version", 0)) not in {1, 2}:
        raise ValueError("Unsupported foreground override format")
    expected_hash = _file_sha256(image.path)
    if payload.get("input_sha256") != expected_hash:
        raise ValueError("Foreground override belongs to a different input FITS/PNG")
    mask_path = Path(payload["masks_fits"])
    if not mask_path.is_absolute():
        mask_path = path.parent / mask_path
    with fits.open(mask_path, memmap=False) as hdul:
        seed = np.asarray(hdul[payload.get("foreground_hdu", "FOREGROUND")].data, dtype=bool)
        excluded = np.asarray(hdul[payload.get("fit_exclude_hdu", "FITEXCL")].data, dtype=bool)
        analysis_hdu = payload.get("analysis_exclude_hdu", "ANALYSIS_EXCLUDE")
        analysis_excluded = (
            np.asarray(hdul[analysis_hdu].data, dtype=bool)
            if analysis_hdu in hdul
            else np.zeros_like(seed, dtype=bool)
        )
    if (
        seed.shape != image.data.shape
        or excluded.shape != image.data.shape
        or analysis_excluded.shape != image.data.shape
    ):
        raise ValueError("Foreground override mask shape does not match the input")
    cx, cy = map(float, payload["center_xy"])
    return ForegroundOverride(
        (cx, cy), seed, excluded, expected_hash, path, analysis_excluded
    )


def _manual_detection_source_mask(
    prep: PreprocessedImage,
    segmentation: np.ndarray,
    seed: np.ndarray,
    analysis_excluded: np.ndarray,
    center_xy: tuple[float, float],
    manual_label: int,
    ring_outer_px: float,
) -> tuple[np.ndarray, dict]:
    """Keep a shared SEP island from vetoing the human-selected environment.

    This is detection routing, not deblending or a physical source identity.
    Only an external island touching the local human core can be split.
    Its near-target part must also be closer to the human centre than to the
    island's external anchor. Other islands retain their full dilated veto.
    No residual, catalogue grade, or fitted model participates in this rule.
    """
    from scipy import ndimage

    if not np.isfinite(ring_outer_px) or ring_outer_px <= 0:
        raise ValueError("Detection aperture radius must be positive and finite")
    cx, cy = center_xy
    yy, xx = np.indices(seed.shape)
    radius = np.hypot(xx - cx, yy - cy)
    # Match the locality used to refine the human point. A detached painted
    # patch near another galaxy must not unlock that galaxy's segmentation.
    local_seed = seed & (radius <= min(8.0, ring_outer_px))
    local_boundary = ndimage.binary_dilation(local_seed, iterations=1)
    shared_labels = set(int(v) for v in np.unique(segmentation[local_boundary])
                        if v > 0 and v != manual_label)
    candidates = {
        int(item["sep_label"]): item
        for item in prep.center_selection.get("candidates", [])
        if isinstance(item.get("sep_label"), int)
    }
    old_components = np.zeros_like(seed, dtype=bool)
    source_mask = np.zeros_like(seed, dtype=bool)
    splits = []
    for label in np.unique(segmentation):
        if label <= 0 or label == manual_label:
            continue
        component = segmentation == label
        component_y, component_x = np.where(component)
        centroid = (float(component_x.mean()), float(component_y.mean()))
        separation = float(np.hypot(centroid[0] - cx, centroid[1] - cy))
        if separation <= ring_outer_px:
            continue
        old_components |= component
        veto = ndimage.binary_dilation(component, iterations=3)
        if int(label) in shared_labels:
            anchor = candidates.get(int(label), {}).get("centroid_xy", centroid)
            ax, ay = map(float, anchor)
            anchor_basis = "automatic_SEP_centroid"
            if (not np.isfinite([ax, ay]).all()
                    or np.hypot(ax - cx, ay - cy) <= ring_outer_px):
                ax, ay = centroid
                anchor_basis = "external_island_pixel_centroid"
            elif int(label) not in candidates:
                anchor_basis = "external_island_pixel_centroid"
            target_owned = (radius <= ring_outer_px) & (radius < np.hypot(xx - ax, yy - ay))
            released = veto & target_owned
            veto = veto & ~target_owned
            splits.append({
                "sep_label": int(label), "island_pixels": int(component.sum()),
                "island_centroid_xy": list(centroid),
                "external_anchor_xy": [ax, ay], "anchor_basis": anchor_basis,
                "released_from_this_island_pixels": int(released.sum()),
            })
        source_mask |= veto
    # Other islands' vetoes can still cover a released pixel. Explicit human
    # analysis exclusions have final authority, including on seed overlaps.
    legacy_mask = ndimage.binary_dilation(old_components, iterations=3)
    legacy_mask[seed] = False
    legacy_mask |= analysis_excluded
    source_mask[seed] = False
    source_mask |= analysis_excluded
    audit = {
        "policy": "manual_shared_island_local_ownership_v1",
        "aperture_radius_px": float(ring_outer_px),
        "local_seed_pixels": int(local_seed.sum()),
        "core_contact_dilation_px": 1,
        "shared_external_islands": splits,
        "released_pixels_after_other_vetoes": int(np.count_nonzero(legacy_mask & ~source_mask)),
        "uses_residual_or_catalogue_grade": False,
        "physical_identity_confirmed": False,
        "explicit_analysis_exclusion_has_priority": True,
    }
    return source_mask, audit


def apply_foreground_override(
    prep: PreprocessedImage,
    override: ForegroundOverride,
    *,
    ring_outer_px: float = 25.0,
) -> PreprocessedImage:
    seed = np.asarray(override.foreground_seed, dtype=bool)
    excluded = np.asarray(override.fit_exclude, dtype=bool)
    analysis_excluded = (
        np.zeros_like(seed, dtype=bool)
        if override.analysis_exclude is None
        else np.asarray(override.analysis_exclude, dtype=bool)
    )
    if (
        seed.shape != prep.image.data.shape
        or excluded.shape != prep.image.data.shape
        or analysis_excluded.shape != prep.image.data.shape
    ):
        raise ValueError("Foreground override mask shape does not match preprocessing")
    annotated_cx, annotated_cy = map(float, override.center_xy)
    cx, cy = _refine_center_from_seed(
        prep, seed, (annotated_cx, annotated_cy)
    )
    segmentation = np.asarray(prep.segmentation, dtype=np.int32).copy()
    manual_label = int(segmentation.max()) + 1
    segmentation[seed] = manual_label
    # Every automatic mask was built around the former automatic target.  It
    # must be rebuilt after a human changes the target; carrying it over can
    # silently hide the newly selected lens environment from all detectors.
    from scipy import ndimage

    non_foreground = (segmentation != 0) & (segmentation != manual_label)
    fit_mask = ndimage.binary_dilation(non_foreground, iterations=3)
    fit_mask[seed] = False
    fit_mask[excluded] = True
    fit_mask[analysis_excluded] = True

    yy, xx = np.indices(seed.shape)
    usable_seed = seed & ~excluded
    values = np.clip(
        np.asarray(prep.image.data, float) - float(prep.background_median),
        0.0,
        None,
    )
    values = np.where(usable_seed, values, 0.0)
    total = float(values.sum())
    ellipticity = prep.foreground_ellipticity
    axis_ratio = prep.foreground_axis_ratio
    position_angle = prep.foreground_position_angle_deg
    seed_a = seed_b = None
    if total > 0 and int(usable_seed.sum()) >= 6:
        dx, dy = xx - cx, yy - cy
        covariance = np.array([
            [np.sum(values * dx * dx), np.sum(values * dx * dy)],
            [np.sum(values * dx * dy), np.sum(values * dy * dy)],
        ]) / total
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        major = max(float(eigenvalues[order[0]]), 1e-8)
        minor = max(float(eigenvalues[order[1]]), 1e-8)
        vector = eigenvectors[:, order[0]]
        q = float(np.clip(np.sqrt(minor / major), 0.20, 1.0))
        axis_ratio = 1.0 / q
        ellipticity = 1.0 - q
        position_angle = float(np.degrees(np.arctan2(vector[1], vector[0])) % 180.0)
        seed_a, seed_b = float(np.sqrt(major)), float(np.sqrt(minor))
    else:
        # No measurable moments for this target: do not borrow the previous
        # automatic target's shape. The fitter will use its ordinary defaults.
        ellipticity, axis_ratio, position_angle = 0.2, 1.25, 0.0

    selection = {
        **prep.center_selection,
        "status": "selected",
        "selected_sep_label": manual_label,
        "selected_xy": [int(round(cx)), int(round(cy))],
        "selected_centroid_xy": [cx, cy],
        "selection_basis": "human_in_the_loop_native_pixel_annotation",
        "reason": "human_foreground_override",
        "routing_only": True,
        "affects_grading": False,
        "human_override": {
            "source_json": str(override.source_json) if override.source_json else None,
            "input_sha256": override.input_sha256,
            "foreground_seed_pixel_count": int(seed.sum()),
            "fit_exclude_pixel_count": int(excluded.sum()),
            "analysis_exclude_pixel_count": int(analysis_excluded.sum()),
            "annotated_center_xy": [annotated_cx, annotated_cy],
            "refined_center_xy": [cx, cy],
            "center_refinement_shift_px": float(
                np.hypot(cx - annotated_cx, cy - annotated_cy)
            ),
            "foreground_seed_role": "conservative_initialization_not_full_extent",
            "seed_second_moment_a_px": seed_a,
            "seed_second_moment_b_px": seed_b,
        },
    }
    ix = int(np.clip(round(cx), 0, prep.image.data.shape[1] - 1))
    iy = int(np.clip(round(cy), 0, prep.image.data.shape[0] - 1))
    source_mask, mask_audit = _manual_detection_source_mask(
        prep, segmentation, seed, analysis_excluded,
        (cx, cy), manual_label, float(ring_outer_px),
    )
    selection["human_override"]["detection_mask_rebuild"] = mask_audit
    override_flags = [*prep.flags, "human_foreground_override"]
    if analysis_excluded.any():
        override_flags.append("human_analysis_exclude")
    return replace(
        prep,
        segmentation=segmentation,
        fit_mask=fit_mask,
        source_mask=source_mask,
        nucleus_yx=(iy, ix),
        foreground_detected=True,
        foreground_peak_value=float(prep.image.data[iy, ix]),
        foreground_integrated_flux=total,
        foreground_ellipticity=ellipticity,
        foreground_position_angle_deg=position_angle,
        foreground_axis_ratio=axis_ratio,
        foreground_reliability=1.0,
        center_selection=selection,
        flags=override_flags,
        human_foreground_seed=seed,
        human_fit_exclude=excluded,
        human_analysis_exclude=analysis_excluded,
    )


def _create_napari_viewer(napari_module, *, title: str, ui_theme: str):
    """Create a hidden viewer so partially populated layers never flash onscreen."""
    viewer = napari_module.Viewer(title=title, show=False)
    try:
        viewer.theme = ui_theme
    except (AttributeError, TypeError, ValueError):
        # Older releases may expose only an application-wide theme.  The
        # editor remains usable with Napari's current default in that case.
        pass
    return viewer


def _add_colored_labels(viewer, data, *, name: str, opacity: float, color: str):
    """Add a one-label mask using the current Napari colormap API."""
    try:
        from napari.utils.colormaps import direct_colormap

        colormap = direct_colormap({0: "transparent", 1: color, None: "transparent"})
        return viewer.add_labels(
            data, name=name, opacity=opacity, colormap=colormap
        )
    except ImportError:
        # Compatibility with Napari releases predating DirectLabelColormap.
        return viewer.add_labels(
            data, name=name, opacity=opacity, color={1: color}
        )


_MANUAL_UI_TEXT = {
    "zh": {
        "title": "SL-agent 人工前景校正 — {object_id}",
        "full_layer": "完整 {band}_FLUX 线性图（{width}×{height}）",
        "rgb_layer": "RGB 定位图（仅显示；映射={mapping}，r={correlation:.2f}）",
        "model_layer": "自动前景光模型",
        "residual_layer": "自动残差信噪比",
        "candidates_layer": "自动筛选的 2–4 个候选",
        "center_layer": "1 前景中心（拖动此点）",
        "foreground_layer": "2 前景范围（可选：涂抹/擦除）",
        "protect_layer": "3 不参与拟合：弧/源像（可选）",
        "ignore_layer": "4 忽略无关区域（可选）",
        "instructions": (
            "当前显示完整 {width}×{height} {band}_FLUX（线性 1%–99.7%），没有裁剪。\n"
            "最简操作：拖动绿色点到正确星系附近，再按“按绿色点选择最近对象”。\n"
            "一般不需要手工抠图；需要时才编辑第 2 层前景范围，\n"
            "第 3 层保护弧、环和源像；第 4 层屏蔽亮星等无关区域。RGB 层仅供定位。"
        ),
        "status_initial": "绿色点初始坐标 x={x:.1f}, y={y:.1f}；可直接拖动后选择最近对象。",
        "reset": "回到完整 FITS 视野（{width}×{height}）",
        "toggle_markers": "显示/隐藏绿色与黄色定位圈",
        "fill": "按绿色点选择最近对象并生成第 2 层保守核心",
        "accept": "接受人工前景并继续完整重跑",
        "language_tip": "切换为英文界面",
        "status_no_candidate": "需要恰好一个绿色点，并且图中必须有自动候选。",
        "status_filled": "已用 SEP {label} 生成保守核心；绿色点 x={x:.1f}, y={y:.1f} 保持不变。定位圈已隐藏，现在可直接涂抹第 2 层。",
        "status_reset": "已回到完整 {width}×{height} 视野；绿色点 x={x:.1f}, y={y:.1f}。",
        "status_markers_shown": "绿色与黄色定位圈已显示；这不会改变任何掩膜。",
        "status_markers_hidden": "绿色与黄色定位圈已隐藏；这不会改变任何掩膜。",
        "status_bad_center": "不能接受：绿色中心点必须恰好有一个。",
        "status_empty_seed": "不能接受：青色前景范围不能为空。",
        "dock": "SL-agent 操作说明",
    },
    "en": {
        "title": "SL-agent foreground correction — {object_id}",
        "full_layer": "Full {band}_FLUX linear image ({width}×{height})",
        "rgb_layer": "RGB locator (display only; mapping={mapping}, r={correlation:.2f})",
        "model_layer": "Automatic foreground-light model",
        "residual_layer": "Automatic residual S/N",
        "candidates_layer": "Automatic 2–4 candidates",
        "center_layer": "1 Foreground centre (drag this point)",
        "foreground_layer": "2 Foreground area (optional paint/erase)",
        "protect_layer": "3 Exclude from fit: arcs/source images (optional)",
        "ignore_layer": "4 Ignore unrelated regions (optional)",
        "instructions": (
            "The complete {width}×{height} {band}_FLUX image is shown with a linear 1%–99.7% stretch; it is not cropped.\n"
            "Quick workflow: drag the green point near the correct galaxy, then click “Select nearest object”.\n"
            "Manual masking is usually unnecessary. Edit layer 2 only when needed;\n"
            "layer 3 protects arcs, rings, and source images; layer 4 masks unrelated bright sources. The RGB layer is for location only."
        ),
        "status_initial": "Initial green-point position: x={x:.1f}, y={y:.1f}. Drag it, then select the nearest object.",
        "reset": "Return to full FITS view ({width}×{height})",
        "toggle_markers": "Show/hide green and yellow locator rings",
        "fill": "Select nearest object and generate a conservative layer-2 core",
        "accept": "Accept foreground annotation and run the full pipeline",
        "language_tip": "Switch to Chinese interface",
        "status_no_candidate": "Exactly one green point and at least one automatic candidate are required.",
        "status_filled": "Generated a conservative core from SEP {label}; the green point remains at x={x:.1f}, y={y:.1f}. Locator rings are hidden; layer 2 is ready for painting.",
        "status_reset": "Returned to the complete {width}×{height} view; green point x={x:.1f}, y={y:.1f}.",
        "status_markers_shown": "Green and yellow locator rings are now visible; no mask was changed.",
        "status_markers_hidden": "Green and yellow locator rings are now hidden; no mask was changed.",
        "status_bad_center": "Cannot accept: exactly one green centre point is required.",
        "status_empty_seed": "Cannot accept: the cyan foreground area cannot be empty.",
        "dock": "SL-agent instructions",
    },
}


def _manual_text(language: str, key: str, **values) -> str:
    language = language if language in _MANUAL_UI_TEXT else "zh"
    return _MANUAL_UI_TEXT[language][key].format(**values)


def review_foreground_with_napari(
    image: ImageData,
    prep: PreprocessedImage,
    output_json: str | Path,
    existing: ForegroundOverride | None = None,
    ui_theme: str = "dark",
    ui_language: str = "zh",
    *,
    viewer=None,
    on_finished=None,
    on_draft=None,
) -> ForegroundOverride | None:
    """Open the optional native-pixel editor and return an accepted override."""
    try:
        import napari
        from qtpy.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget
    except ImportError as exc:
        raise RuntimeError(
            'Interactive foreground review requires napari and Qt; install the "ui" optional dependency'
        ) from exc

    candidate_records = [
        item for item in prep.center_selection.get("candidates", [])
        if isinstance(item.get("sep_label"), int)
    ]
    selected_label = prep.center_selection.get("selected_sep_label")
    selected_record = next(
        (
            item for item in candidate_records
            if item["sep_label"] == selected_label
        ),
        None,
    )
    suggested_seed = (
        _conservative_core_seed(prep, selected_record)
        if selected_record is not None
        else np.zeros_like(image.data, dtype=bool)
    )
    if not suggested_seed.any():
        cy0, cx0 = prep.nucleus_yx
        yy, xx = np.indices(image.data.shape)
        suggested_seed = np.hypot(xx - cx0, yy - cy0) <= 6.0
    if existing is None:
        center_xy = tuple(map(float, prep.center_selection.get(
            "selected_centroid_xy", [prep.nucleus_yx[1], prep.nucleus_yx[0]]
        )))
        foreground_seed = suggested_seed
        fit_exclude = np.zeros_like(image.data, dtype=bool)
        analysis_exclude = np.zeros_like(image.data, dtype=bool)
    else:
        center_xy = existing.center_xy
        foreground_seed = existing.foreground_seed
        fit_exclude = existing.fit_exclude
        analysis_exclude = (
            np.zeros_like(image.data, dtype=bool)
            if existing.analysis_exclude is None
            else existing.analysis_exclude
        )

    ui_language = ui_language if ui_language in {"zh", "en"} else "zh"
    state: dict[str, object] = {
        "accepted": False,
        "language": ui_language,
        "status_key": "status_initial",
        "status_values": {"x": center_xy[0], "y": center_xy[1]},
    }
    managed = on_finished is not None
    if viewer is None:
        viewer = _create_napari_viewer(
            napari,
            title=_manual_text(ui_language, "title", object_id=image.object_id),
            ui_theme=ui_theme,
        )
    else:
        viewer.layers.clear()
        old_dock = getattr(viewer, "_sl_review_dock", None)
        if old_dock is not None:
            old_panel = old_dock.widget()
            viewer.window.remove_dock_widget(old_dock)
            if old_panel is not None:
                old_panel.deleteLater()
            viewer._sl_review_dock = None
        viewer.theme = ui_theme
        viewer.title = _manual_text(ui_language, "title", object_id=image.object_id)
    height, width = image.data.shape
    finite = image.data[np.isfinite(image.data)]
    low, high = np.percentile(finite, [1.0, 99.7])
    full_layer = viewer.add_image(
        _native_to_fits_display(image.data),
        name=_manual_text(
            ui_language, "full_layer", band=image.band, width=width, height=height
        ),
        colormap="gray", contrast_limits=(float(low), float(high)),
    )
    rgb_layer = None
    rgb_mapping = ""
    rgb_correlation = 0.0
    rgb_path = image.path.with_name("rgb_0.png")
    if rgb_path.exists():
        try:
            from PIL import Image

            rgb_context = np.asarray(Image.open(rgb_path).convert("RGB"))
            matched = match_rgb_to_native(rgb_context, image.data)
            if matched is not None:
                rgb_native, mapping, correlation = matched
                rgb_mapping = mapping
                rgb_correlation = correlation
                rgb_layer = viewer.add_image(
                    _native_to_fits_display(rgb_native),
                    name=_manual_text(
                        ui_language,
                        "rgb_layer",
                        mapping=mapping,
                        correlation=correlation,
                    ),
                    rgb=True, visible=False,
                )
        except (OSError, ValueError):
            pass
    model_layer = viewer.add_image(
        _native_to_fits_display(prep.model),
        name=_manual_text(ui_language, "model_layer"), colormap="gray", visible=False
    )
    residual_layer = viewer.add_image(
        _native_to_fits_display(prep.residual_snr),
        name=_manual_text(ui_language, "residual_layer"), colormap="coolwarm",
        contrast_limits=(-5.0, 5.0), visible=False,
    )
    candidates = [
        [_native_y_to_display(item["centroid_xy"][1], height), item["centroid_xy"][0]]
        for item in candidate_records
    ]
    if candidates:
        candidate_layer = viewer.add_points(
            np.asarray(candidates), name=_manual_text(ui_language, "candidates_layer"),
            symbol="ring", face_color="yellow", border_color="yellow",
            size=9, opacity=0.70,
        )
    else:
        candidate_layer = None
    center_layer = viewer.add_points(
        np.asarray([[_native_y_to_display(center_xy[1], height), center_xy[0]]]),
        name=_manual_text(ui_language, "center_layer"),
        symbol="ring", face_color="lime", border_color="lime",
        size=12, opacity=0.75,
    )
    foreground_layer = _add_colored_labels(
        viewer,
        _native_to_fits_display(foreground_seed).astype(np.uint8),
        name=_manual_text(ui_language, "foreground_layer"), opacity=0.40,
        color="#4FB1B2",
    )
    foreground_layer.selected_label = 1
    foreground_layer.brush_size = 5
    exclude_layer = _add_colored_labels(
        viewer,
        _native_to_fits_display(fit_exclude).astype(np.uint8),
        name=_manual_text(ui_language, "protect_layer"), opacity=0.45,
        color="#71b0fd",
    )
    exclude_layer.selected_label = 1
    exclude_layer.brush_size = 4
    analysis_exclude_layer = _add_colored_labels(
        viewer,
        _native_to_fits_display(analysis_exclude).astype(np.uint8),
        name=_manual_text(ui_language, "ignore_layer"), opacity=0.38,
        color="#fdc0e1",
    )
    analysis_exclude_layer.selected_label = 1
    analysis_exclude_layer.brush_size = 8

    # Optional annotation-controller callback. Native arrays are copied; the
    # existing scientific override format and fitting path remain unchanged.
    draft_timer = None
    if on_draft is not None:
        from qtpy.QtCore import QTimer
        def snapshot_draft():
            points = np.asarray(center_layer.data, dtype=float)
            if points.shape == (1, 2):
                on_draft((float(points[0, 1]), _display_y_to_native(float(points[0, 0]), height)),
                    _native_to_fits_display(np.asarray(foreground_layer.data, bool)).copy(),
                    _native_to_fits_display(np.asarray(exclude_layer.data, bool)).copy(),
                    _native_to_fits_display(np.asarray(analysis_exclude_layer.data, bool)).copy())
        draft_timer = QTimer(viewer.window._qt_window)
        draft_timer.setInterval(1200)
        draft_timer.timeout.connect(snapshot_draft)
        draft_timer.start()

    panel = QWidget()
    layout = QVBoxLayout(panel)
    language_toggle = QPushButton("英" if ui_language == "zh" else "中")
    layout.addWidget(language_toggle)
    instructions = QLabel()
    layout.addWidget(instructions)
    status = QLabel()
    layout.addWidget(status)
    reset_full = QPushButton()
    layout.addWidget(reset_full)
    toggle_markers = QPushButton()
    layout.addWidget(toggle_markers)
    fill_nearest = QPushButton()
    layout.addWidget(fill_nearest)
    accept = QPushButton()
    layout.addWidget(accept)

    def set_status(key: str, **values) -> None:
        state["status_key"] = key
        state["status_values"] = values
        status.setText(_manual_text(str(state["language"]), key, **values))

    dock = None

    def apply_language(language: str) -> None:
        state["language"] = language
        viewer.title = _manual_text(language, "title", object_id=image.object_id)
        full_layer.name = _manual_text(
            language, "full_layer", band=image.band, width=width, height=height
        )
        if rgb_layer is not None:
            rgb_layer.name = _manual_text(
                language,
                "rgb_layer",
                mapping=rgb_mapping,
                correlation=rgb_correlation,
            )
        model_layer.name = _manual_text(language, "model_layer")
        residual_layer.name = _manual_text(language, "residual_layer")
        if candidate_layer is not None:
            candidate_layer.name = _manual_text(language, "candidates_layer")
        center_layer.name = _manual_text(language, "center_layer")
        foreground_layer.name = _manual_text(language, "foreground_layer")
        exclude_layer.name = _manual_text(language, "protect_layer")
        analysis_exclude_layer.name = _manual_text(language, "ignore_layer")
        instructions.setText(
            _manual_text(
                language, "instructions", width=width, height=height, band=image.band
            )
        )
        status.setText(
            _manual_text(
                language,
                str(state["status_key"]),
                **dict(state["status_values"]),
            )
        )
        reset_full.setText(_manual_text(language, "reset", width=width, height=height))
        toggle_markers.setText(_manual_text(language, "toggle_markers"))
        fill_nearest.setText(_manual_text(language, "fill"))
        accept.setText(
            ("提交标注并后台重跑" if language == "zh"
             else "Submit annotation for background rerun")
            if managed else _manual_text(language, "accept")
        )
        language_toggle.setText("英" if language == "zh" else "中")
        language_toggle.setToolTip(_manual_text(language, "language_tip"))
        if dock is not None:
            dock.setWindowTitle(_manual_text(language, "dock"))

    def toggle_language() -> None:
        apply_language("en" if state["language"] == "zh" else "zh")

    def fill_nearest_candidate() -> None:
        points = np.asarray(center_layer.data, dtype=float)
        if points.shape != (1, 2) or not candidate_records:
            set_status("status_no_candidate")
            return
        display_y, px = map(float, points[0])
        py = _display_y_to_native(display_y, height)
        chosen = min(
            candidate_records,
            key=lambda item: (item["centroid_xy"][0] - px) ** 2
            + (item["centroid_xy"][1] - py) ** 2,
        )
        label = int(chosen["sep_label"])
        foreground_layer.data = _native_to_fits_display(
            _conservative_core_seed(prep, chosen)
        ).astype(np.uint8)
        center_layer.visible = False
        if candidate_layer is not None:
            candidate_layer.visible = False
        viewer.layers.selection.active = foreground_layer
        foreground_layer.mode = "paint"
        set_status("status_filled", label=label, x=px, y=py)

    def reset_full_view() -> None:
        viewer.reset_view()
        points = np.asarray(center_layer.data, dtype=float)
        if points.shape == (1, 2):
            display_y, px = map(float, points[0])
            py = _display_y_to_native(display_y, height)
            set_status("status_reset", width=width, height=height, x=px, y=py)

    def toggle_marker_visibility() -> None:
        visible = not center_layer.visible
        center_layer.visible = visible
        if candidate_layer is not None:
            candidate_layer.visible = visible
        set_status("status_markers_shown" if visible else "status_markers_hidden")

    def save_accepted_annotation() -> ForegroundOverride:
        override = save_foreground_override(
            output_json, image, state["center_xy"],
            state["foreground_seed"], state["fit_exclude"], state["analysis_exclude"],
        )
        from PIL import Image

        Image.fromarray(np.asarray(state["screenshot"])).save(
            Path(output_json).with_name("foreground_review_accepted.png")
        )
        return override

    close_filter = None

    def finish_managed(accepted: bool) -> None:
        if state.get("finished"):
            return
        state["finished"] = True
        if draft_timer is not None:
            draft_timer.stop()
            draft_timer.deleteLater()
        viewer.window._qt_window.removeEventFilter(close_filter)
        close_filter.deleteLater()
        viewer._sl_review_session = None
        viewer.window._qt_window.hide()
        try:
            override = save_accepted_annotation() if accepted else None
        except Exception as exc:
            on_finished(None, str(exc))
            return
        on_finished(override, None if accepted else "cancelled")

    def accept_review() -> None:
        points = np.asarray(center_layer.data, dtype=float)
        if points.shape != (1, 2):
            set_status("status_bad_center")
            return
        seed = _native_to_fits_display(
            np.asarray(foreground_layer.data, dtype=bool)
        )
        if not seed.any():
            set_status("status_empty_seed")
            return
        state.update(
            accepted=True,
            center_xy=(
                float(points[0, 1]),
                _display_y_to_native(float(points[0, 0]), height),
            ),
            foreground_seed=seed.copy(),
            fit_exclude=_native_to_fits_display(
                np.asarray(exclude_layer.data, dtype=bool)
            ).copy(),
            analysis_exclude=_native_to_fits_display(
                np.asarray(analysis_exclude_layer.data, dtype=bool)
            ).copy(),
            screenshot=viewer.screenshot(canvas_only=False),
        )
        if managed:
            finish_managed(True)
        else:
            viewer.close()

    language_toggle.clicked.connect(toggle_language)
    reset_full.clicked.connect(reset_full_view)
    toggle_markers.clicked.connect(toggle_marker_visibility)
    fill_nearest.clicked.connect(fill_nearest_candidate)
    accept.clicked.connect(accept_review)
    dock = viewer.window.add_dock_widget(
        panel, area="right", name=_manual_text(ui_language, "dock")
    )
    if managed:
        from qtpy import QtCore

        class HideOnClose(QtCore.QObject):
            def eventFilter(self, watched, event):
                if event.type() == QtCore.QEvent.Type.Close:
                    event.ignore()
                    finish_managed(False)
                    return True
                return False

        close_filter = HideOnClose(viewer.window._qt_window)
        viewer.window._qt_window.installEventFilter(close_filter)
        viewer._sl_review_dock = dock
        viewer._sl_review_session = {
            "accept": accept_review,
            "cancel": lambda: finish_managed(False),
            "close_filter": close_filter,
        }
    apply_language(ui_language)
    viewer.layers.selection.active = center_layer
    center_layer.mode = "select"
    viewer.reset_view()
    viewer.show(block=False)
    print("MANUAL_REVIEW_WINDOW_READY", flush=True)
    if managed:
        return None
    napari.run()
    if not state["accepted"]:
        raise RuntimeError("Foreground review window closed without accepting an annotation")
    return save_accepted_annotation()
