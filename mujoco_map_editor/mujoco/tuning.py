"""Deterministic, bounded point-cloud heuristics for editable starting values."""
from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree


def auto_tune(points, metadata, current):
    """点群密度・床ノイズ・壁方向から再構成パラメータの推奨値を推定する。"""
    current.validate()
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('XYZ点群が必要です')
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 32:
        raise ValueError('自動調整には32点以上の有限な点が必要です')
    rng = np.random.default_rng(0)
    # Use the full cloud for neighbours so sampling does not inflate spacing.
    tree = cKDTree(points)
    sample = points[rng.choice(len(points), min(len(points), 6000), replace=False)]
    distances, neighbors = tree.query(sample, k=min(16, len(points)))
    positive = np.where(distances[:, 1:] > 1e-8, distances[:, 1:], np.inf).min(axis=1)
    positive = positive[np.isfinite(positive)]
    if not len(positive):
        raise ValueError('同じ座標の点だけでは自動調整できません')
    spacing = float(np.median(positive))
    cell = float(np.clip(np.ceil(2.5*spacing*100)/100, .05, .6))
    if current.reconstruction_mode == 'architectural':
        cell = max(.20, cell)
    neighborhoods = points[neighbors]
    centered = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered)/neighbors.shape[1]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]
    planar = (eigenvalues[:, 1] > 1e-10) & (eigenvalues[:, 0] < .15*eigenvalues[:, 1])
    walls = planar & (np.abs(normals[:, 2]) < .25)
    yaw = current.yaw_degrees
    confidence = 0.
    if walls.sum() >= 30:
        angles = np.arctan2(normals[walls, 1], normals[walls, 0])
        vector = np.mean(np.exp(4j*angles))
        confidence = float(abs(vector))
        if confidence >= .4:
            yaw = float(round(np.degrees(np.angle(vector))/4))
    # Ensure the grid allocation is bounded even for large, sparse maps.
    angle = np.radians(yaw)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    extent = np.ptp(points[:, :2] @ rot, axis=0)
    while np.prod(np.ceil(extent/cell)+2) > 3_500_000 and cell < 2:
        cell = round(min(2., cell+.01), 2)
    if np.prod(np.ceil(extent/cell)+2) > 3_500_000:
        raise ValueError('範囲が広すぎます。点群を切り出してください')
    floors = np.sort([float(f['elevation']) for f in metadata.get('floors', [])])
    if not len(floors) or not np.isfinite(floors).all() or np.any(np.diff(floors) <= 0):
        raise ValueError('重複のない有限な床高さを指定してください')
    residuals, deviations = [], []
    for height in floors:
        near = sample[(np.abs(sample[:, 2]-height) < .4) & planar & (np.abs(normals[:, 2]) > .85)]
        if len(near) < 20:
            continue
        design = np.c_[near[:, :2]-near[:, :2].mean(axis=0), np.ones(len(near))]
        keep = np.ones(len(near), dtype=bool)
        for _ in range(3):
            coef = np.linalg.lstsq(design[keep], near[keep, 2], rcond=None)[0]
            error = near[:, 2]-design@coef
            sigma = max(.005, 1.4826*np.median(np.abs(error-np.median(error))))
            keep = np.abs(error-np.median(error)) <= 3*sigma
        residuals.extend(error[keep])
        deviations.extend(np.abs(near[keep, 2]-height))
    notes = []
    if residuals:
        noise = float(1.4826*np.median(np.abs(residuals-np.median(residuals))))
        limit = min(.6, .45*float(np.diff(floors).min())) if len(floors)>1 else .6
        band = float(round(np.clip(np.percentile(deviations, 95)+.02, .02, max(.02, limit)), 2))
        smoothing = float(round(np.clip(3*noise/cell, 0., 3.), 1))
        if current.reconstruction_mode == 'architectural':
            band = max(.22, band)
            smoothing = max(1., smoothing)
        # A single-cell closing is only suggested for appreciable scan noise.
        wall = int(noise > .2*cell)
    else:
        noise = None
        band, smoothing, wall = current.floor_band, current.floor_smoothing, current.wall_smoothing
        notes.append('床の支持点が不足：床抽出幅・平滑化・壁補完は現在値を維持')
    if confidence < .4:
        notes.append('壁方向の確信度が低いため格子角度は現在値を維持')
    tuned = replace(current, cell_size=cell, floor_band=band, floor_smoothing=smoothing,
                    wall_smoothing=wall, yaw_degrees=yaw)
    tuned.validate()
    report = {'sample_count': len(sample), 'spacing_m': spacing, 'floor_noise_m': noise,
              'wall_direction_confidence': confidence, 'notes': notes}
    return tuned, report
