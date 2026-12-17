"""Sample the shared reconstruction floor surfaces for navigation NPZ files."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
import stat
from pathlib import Path
import tempfile

import numpy as np
import yaml
from scipy.spatial import cKDTree

from .mujoco.model import Settings, navigation_support, reconstruct, settings_from_metadata
from .mujoco.tuning import auto_tune


def observed_support(voxels, floors):
    rows = []
    for i, floor in enumerate(sorted(floors, key=lambda f: f['elevation'])):
        tolerance = min(.18, max(.08, float(floor.get('height_tolerance', .25))))
        nearby = voxels[np.abs(voxels[:, 2] - float(floor['elevation'])) <= tolerance]
        rows.append(np.column_stack((nearby, np.full(len(nearby), i))))
    return np.concatenate(rows).astype(np.float32) if rows else np.empty((0, 4), np.float32)


def reconstructed_support(geoms, metadata, semantic, voxels, settings, *, allow_inferred=False):
    """Sample top faces in world coordinates. Never use stairs or walls as floor."""
    from .mujoco.architecture import polygon_mask
    floors = sorted(semantic['floors'], key=lambda f: float(f['elevation']))
    ids = {str(f['id']): i for i, f in enumerate(floors)}
    scene_ids = {str(f['id']) for f in metadata['floors']}
    if set(ids) != scene_ids or len(ids) != len(metadata['floors']):
        raise ValueError('意味地図とMuJoCoのFloor IDが一致しません')
    scene_heights = {str(f['id']): float(f['elevation']) for f in metadata['floors']}
    if any(abs(scene_heights[str(f['id'])] - float(f['elevation'])) > 1e-6 for f in floors):
        raise ValueError('MuJoCo側の床高さが意味地図と異なります。意味地図を修正してから再生成してください')
    voxel_size = float(semantic['voxel_size'])
    step = min(voxel_size / 2, settings.cell_size / 2, .10)
    # Preserve the observed footprint by default. Allow at most half a voxel
    # per axis around a voxel centre, in the original semantic grid frame.
    yaw = np.radians(float(semantic.get('editor_settings', {}).get('voxel_yaw_deg', 0.)))
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    trees = {}
    if not allow_inferred:
        for i, floor in enumerate(floors):
            near = voxels[np.abs(voxels[:, 2] - float(floor['elevation'])) <= settings.floor_band + voxel_size / 2]
            if len(near):
                # XY and Z together reject cells without nearby floor returns.
                scale = np.array([voxel_size / 2 + 1e-6, voxel_size / 2 + 1e-6,
                                  settings.floor_band + voxel_size / 2])
                points = np.column_stack((near[:, :2] @ rot, near[:, 2])) / scale
                trees[i] = (cKDTree(points), scale)
    surfaces = navigation_support([g for g in geoms if g['name'].startswith(('floor_', 'landing_'))], metadata)['surfaces']
    rows = []
    total = 0
    for surface in surfaces:
        i = ids[str(surface['floor'])]
        v = np.asarray(surface['vertices'], float)
        lo = np.ceil(v[:, :2].min(axis=0) / step - 1e-9).astype(int)
        hi = np.floor(v[:, :2].max(axis=0) / step + 1e-9).astype(int)
        shape = np.maximum(hi - lo + 1, 0)
        total += int(np.prod(shape))
        if total > 4_000_000:
            raise ValueError('NPZ床支持面が大きすぎます。格子寸法または対象範囲を調整してください')
        if not np.all(shape):
            continue
        xy = (np.moveaxis(np.indices(tuple(shape)), 0, -1).reshape(-1, 2) + lo) * step
        inside = polygon_mask(xy, v)
        # Keep points exactly on the boundary as well as polygon interiors.
        for a, b in zip(v[:, :2], np.roll(v[:, :2], -1, axis=0)):
            d = b - a
            if d @ d > 0:
                t = np.clip((xy-a) @ d / (d @ d), 0, 1)
                inside |= np.linalg.norm(xy-a-t[:, None]*d, axis=1) <= 1e-8
        xy = xy[inside]
        if not len(xy):
            continue
        plane = np.linalg.lstsq(np.c_[v[:, :2], np.ones(len(v))], v[:, 2], rcond=None)[0]
        xyz = np.c_[xy, xy @ plane[:2] + plane[2]]
        if not allow_inferred:
            if i not in trees:
                continue
            tree, scale = trees[i]
            queries = np.c_[xyz[:, :2] @ rot, xyz[:, 2]] / scale
            distance, _ = tree.query(queries, p=np.inf, distance_upper_bound=1.000001)
            xyz = xyz[np.isfinite(distance)]
        if len(xyz):
            rows.append(np.c_[xyz, np.full(len(xyz), i)])
    # Keep the surveyed floor footprint even when the simulation purposely
    # limits a storey to landing patches or cuts away part of a floor.  Apply
    # its fitted plane to the original observed supports, and use sampled
    # generated surfaces for additional evidence. Never discard observed XY
    # merely because a simulation slab was omitted.
    base = observed_support(voxels, floors)
    sampled = np.concatenate(rows) if rows else np.empty((0, 4))
    reports = {str(f['id']): f for f in metadata.get('reconstruction_report', {}).get('floors', [])}
    angle = np.radians(settings.yaw_degrees)
    align = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for i, floor in enumerate(floors):
        selected = np.flatnonzero(base[:, 3] == i)
        if not len(selected):
            continue
        if settings.reconstruction_mode == 'architectural' and settings.floor_smoothing > 0:
            plane = reports.get(str(floor['id']), {}).get('plane')
            if plane is not None:
                p = np.asarray(plane, float)
                z = base[selected, :2] @ align @ p[:2] + p[2]
                valid = np.abs(z - base[selected, 2]) <= settings.floor_band + voxel_size / 2
                base[selected[valid], 2] = z[valid]
        # Exact generated slab heights take precedence locally (including
        # voxel-mode Gaussian filtering); avoid extrapolating across gaps.
        candidates = sampled[sampled[:, 3] == i]
        if len(candidates):
            distance, idx = cKDTree(candidates[:, :2]).query(base[selected, :2],
                                                             distance_upper_bound=step * .75 + 1e-8)
            valid = np.isfinite(distance)
            close = selected[valid]
            z = candidates[idx[valid], 2]
            valid_z = np.abs(z - base[close, 2]) <= settings.floor_band + voxel_size / 2
            base[close[valid_z], 2] = z[valid_z]
    return np.unique(np.concatenate((base, sampled)).astype(np.float32), axis=0)


def build_floor_support(points, voxels, semantic, *, settings=None, allow_inferred=False, strength=None):
    """Use the same reconstruction code without loading MuJoCo or building wall meshes."""
    meta = deepcopy(semantic)
    if settings is None:
        stored = meta.get('mujoco_editor_settings')
        settings = settings_from_metadata(meta, cell_size=float(semantic['voxel_size']))
        if not stored:
            try:
                settings, _ = auto_tune(points, meta, settings)
            except ValueError:
                pass
    if strength is not None:
        settings = replace(settings, floor_smoothing=float(strength))
    geoms = reconstruct(points, meta, settings, floors_only=True)
    return reconstructed_support(geoms, meta, semantic, voxels, settings,
                                 allow_inferred=allow_inferred), settings


def support_fields(points, settings, allow_inferred):
    return dict(floor_support_points=points,
                floor_support_smoothed=np.bool_(True),
                floor_support_allow_inferred=np.bool_(allow_inferred),
                floor_support_settings=np.array(json.dumps(asdict(settings))))


def update_project_support(project, geoms, metadata, settings, *, allow_inferred=False):
    """Atomically update only floor-support fields in an existing project NPZ."""
    project = Path(project)
    semantic = yaml.safe_load((project/'semantic_map.yaml').read_text())
    destination = project/'voxel_map.npz'
    with np.load(destination, allow_pickle=False) as stored:
        fields = {k: stored[k] for k in stored.files}
    support = reconstructed_support(geoms, metadata, semantic, fields['points'], settings,
                                    allow_inferred=allow_inferred)
    if not len(support):
        raise ValueError('平滑化した床支持点がありません。床抽出幅・注釈を確認してください')
    fields.update(support_fields(support, settings, allow_inferred))
    with tempfile.NamedTemporaryFile(dir=project, suffix='.npz', delete=False) as stream:
        temp = Path(stream.name)
    try:
        np.savez_compressed(temp, **fields)
        os.chmod(temp, stat.S_IMODE(destination.stat().st_mode))
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return len(support)
