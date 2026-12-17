"""Align annotated stair footprints to the measured stair surface in a PCD."""
import math

import numpy as np


def _geometry(stair):
    """階段の端点と幅を再生成時の比較・復元用に記録する。"""
    return {'lower_landing': [float(value) for value in stair['lower_landing']],
            'upper_landing': [float(value) for value in stair['upper_landing']],
            'width': float(stair['width'])}


def restore_stair_annotations(metadata):
    """前回の自動補正結果なら元の注釈に戻し、再補正の累積を防ぐ。"""
    for stair in metadata.get('stairs', []):
        fit = stair.get('pcd_fit', {})
        source, result = fit.get('source_geometry'), fit.get('result_geometry')
        if not source or not result:
            continue
        current = _geometry(stair)
        if (np.allclose(current['lower_landing'], result['lower_landing'], atol=1e-8)
                and np.allclose(current['upper_landing'], result['upper_landing'], atol=1e-8)
                and abs(current['width'] - result['width']) <= 1e-8):
            stair.update(_geometry(source))


def refine_stairs_from_points(points, metadata, settings):
    """継続的に観測された階段面から幅・横位置・方向を補正する。"""
    if metadata.get('stair_pcd_feedback_enabled', True) is False:
        for stair in metadata.get('stairs', []):
            stair.pop('pcd_fit', None)
        return
    cloud = np.asarray(points, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 3:
        return
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    for stair in metadata.get('stairs', []):
        stair.pop('pcd_fit', None)
        source_geometry = _geometry(stair)
        a, b = (np.asarray(stair[key], dtype=float)
                for key in ('lower_landing', 'upper_landing'))
        width = float(stair['width'])
        delta = b[:2] - a[:2]
        length = float(np.linalg.norm(delta))
        if length < .8 or b[2] <= a[2] or width <= 0:
            continue
        direction = delta / length
        lateral = np.array([-direction[1], direction[0]])
        offset = cloud[:, :2] - a[:2]
        along = offset @ direction
        across = offset @ lateral
        predicted_z = a[2] + along / length * (b[2] - a[2])
        search_half_width = min(4.5, width / 2 + max(1., .75 * width))
        tolerance = max(.22, min(.35, float(settings.floor_band)))
        interior = ((along >= .08 * length) & (along <= .92 * length)
                    & (np.abs(across) <= search_half_width)
                    & (np.abs(cloud[:, 2] - predicted_z) <= tolerance))
        if np.count_nonzero(interior) < max(50, int(5 * length)):
            continue
        t = along[interior]
        w = across[interior]
        z = cloud[interior, 2]
        step_t = max(.35, min(.6, float(settings.cell_size)))
        n_t = max(6, int(math.ceil(.84 * length / step_t)))
        t_index = np.clip(((t - .08 * length) / (.84 * length) * n_t).astype(int), 0, n_t - 1)
        step_w = max(.2, min(.3, float(settings.cell_size) / 2))
        n_w = int(math.ceil(2 * search_half_width / step_w))
        w_index = np.floor((w + search_half_width) / step_w).astype(int)
        valid = (w_index >= 0) & (w_index < n_w)
        occupied = np.zeros((n_w, n_t), dtype=bool)
        occupied[w_index[valid], t_index[valid]] = True
        coverage = occupied.mean(axis=1)
        counts = np.bincount(w_index[valid], minlength=n_w)
        supported = (coverage >= .70) & (counts >= max(8, int(.35 * n_t)))
        # A wall intersects the predicted ramp height in every longitudinal
        # slice too. Its points span a vertical band within each short slice,
        # unlike tread returns concentrated near one surface height.
        for wi in np.flatnonzero(supported):
            spreads = []
            for ti in np.flatnonzero(occupied[wi]):
                sample = z[(w_index == wi) & (t_index == ti)]
                if len(sample) >= 3:
                    spreads.append(float(np.percentile(sample, 90)
                                         - np.percentile(sample, 10)))
            if len(spreads) >= max(3, n_t // 4) and np.median(spreads) > .30:
                supported[wi] = False
        if not supported.any():
            continue
        # Keep only the contiguous band that contains the annotated axis.
        axis_bin = int(np.clip(math.floor(search_half_width / step_w), 0, n_w - 1))
        if not supported[axis_bin]:
            nearest = int(np.argmin(np.where(supported, np.abs(np.arange(n_w) - axis_bin), n_w)))
            if abs(nearest - axis_bin) * step_w > .5:
                continue
            axis_bin = nearest
        left = right = axis_bin
        while left > 0 and supported[left - 1]:
            left -= 1
        while right + 1 < n_w and supported[right + 1]:
            right += 1
        low = -search_half_width + left * step_w
        high = -search_half_width + (right + 1) * step_w
        fitted_width = high - low
        fitted_center = (low + high) / 2
        if (fitted_width < .4 or fitted_width > 4.
                or fitted_width < .5 * width or fitted_width > 2.7 * width
                or abs(fitted_center) > .75):
            continue
        # Cross sections detect a small yaw error without moving either Z end.
        section_centers = []
        for start, stop in zip(np.linspace(.08 * length, .92 * length, 6)[:-1],
                               np.linspace(.08 * length, .92 * length, 6)[1:]):
            section = (t >= start) & (t < stop) & (w >= low) & (w <= high)
            if np.count_nonzero(section) >= 12:
                section_centers.append(((start + stop) / 2, float(np.median(w[section]))))
        tilt = 0.
        if len(section_centers) >= 4:
            section_centers = np.asarray(section_centers)
            tilt = float(np.polyfit(section_centers[:, 0], section_centers[:, 1], 1)[0])
            tilt = float(np.clip(tilt, -math.tan(math.radians(5)), math.tan(math.radians(5))))
        lower_shift = fitted_center - tilt * length / 2
        upper_shift = fitted_center + tilt * length / 2
        if max(abs(lower_shift), abs(upper_shift)) > .75:
            continue
        stair['lower_landing'] = [float(value) for value in a[:2] + lower_shift * lateral] + [float(a[2])]
        stair['upper_landing'] = [float(value) for value in b[:2] + upper_shift * lateral] + [float(b[2])]
        stair['width'] = float(fitted_width)
        if 'region' in stair:
            stair['region'].update(lower_edge_center=stair['lower_landing'][:],
                                   upper_edge_center=stair['upper_landing'][:],
                                   width=stair['width'])
        stair['pcd_fit'] = {'observed_points': int(np.count_nonzero(interior)),
                            'along_coverage': float(np.mean(coverage[left:right + 1])),
                            'lateral_shift_m': float(fitted_center),
                            'width_before_m': width,
                            'width_after_m': stair['width'],
                            'source_geometry': source_geometry}
