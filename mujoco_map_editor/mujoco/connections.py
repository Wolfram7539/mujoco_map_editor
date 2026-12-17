"""Connect flight edges to reconstructed support, without arbitrary long bridges."""
import math
import numpy as np
from .annotation_geometry import polygon_mask


def connect_stairs(geoms, metadata, floors, planes, rotation, settings):
    """階段端から既存の床支持面まで短い接続メッシュを追加し結果を報告する。"""
    reports = []
    floor_ids = [f['id'] for f in floors]
    supports = [g for g in geoms if g['name'].startswith(('floor_', 'landing_'))]
    for si, stair in enumerate(metadata.get('stairs', [])):
        a, b = (np.asarray(stair[k], float) for k in ('lower_landing', 'upper_landing'))
        direction = b[:2]-a[:2]
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        width = float(stair['width'])
        for end, point, outward, ref in (('lower', a, -direction, 'lower_floor'), ('upper', b, direction, 'upper_floor')):
            fi = floor_ids.index(stair[ref])
            plane = planes[fi]
            candidates = [g for g in supports if g['floor'] == fi]
            entry = dict(stair=stair.get('id', str(si)), end=end, floor=floor_ids[fi])
            if not candidates:
                reports.append(dict(entry, status='no_support'))
                continue
            positions = np.array([g['pos'] for g in candidates]) @ rotation
            sizes = np.array([g['size'] for g in candidates])
            polygons = [np.asarray(g['vertices'])[4:, :2]+positions[i, :2]
                        if 'vertices' in g else None for i, g in enumerate(candidates)]
            samples = np.linspace(-width/2, width/2, max(7, math.ceil(width/.05)+1))
            distance = None
            lateral = 0.
            connector_width = width
            options = [(float(d), float(t))
                       for d in np.arange(.02, settings.stair_connection_max+.001, .02)
                       for t in np.arange(-min(.5, width/2), min(.5, width/2)+.001, .05)]
            options.sort(key=lambda dt: dt[0]+2*abs(dt[1]))
            # A surveyed landing may be narrower than the PCD-fitted ramp.
            # Find a supported central strip instead of rejecting the seam.
            for trial_width in np.arange(width, max(.6, width*.4)-.001, -.1):
                samples = np.linspace(-trial_width/2, trial_width/2,
                                      max(7, math.ceil(trial_width/.05)+1))
                for offset, shift in options:
                    xy = point[:2]+offset*outward+(samples[:, None]+shift)*normal
                    local = xy @ rotation[:2, :2]
                    rel = np.abs(local[:, None, :]-positions[None, :, :2])
                    inside = (rel <= sizes[None, :, :2]+1e-9).all(axis=2)
                    for ci in np.flatnonzero(inside.any(axis=0)):
                        if polygons[ci] is not None:
                            inside[:, ci] &= polygon_mask(local, polygons[ci])
                    if inside.any(axis=1).all():
                        distance = float(offset)
                        lateral = float(shift)
                        connector_width = float(trial_width)
                        break
                if distance is not None:
                    break
            if distance is None:
                reports.append(dict(entry, status='gap_exceeds_limit'))
                continue
            # Embed the seam slightly into the stair and the existing support.
            near = point[:2]-.02*outward
            far = point[:2]+(distance+.02)*outward+lateral*normal
            xy = np.array([near-connector_width/2*normal, near+connector_width/2*normal,
                           far+connector_width/2*normal, far-connector_width/2*normal])
            z = np.array([point[2], point[2], *((xy[2:] @ rotation[:2, :2]) @ plane[:2]+plane[2])])
            # Explicit user cutouts must not be filled by connection repair.
            # Sample the whole connector at fine spacing, including its edges.
            along = np.linspace(-.02, distance+.02, max(3, math.ceil((distance+.04)/.02)+1))
            fraction = np.clip((along+.02)/(distance+.04), 0, 1)
            probe = (point[:2]+along[:, None, None]*outward+
                     (samples[None, :, None]+fraction[:, None, None]*lateral)*normal)
            height = point[2]+np.clip((along+.02)/(distance+.04), 0, 1)[:, None]*(
                (probe @ rotation[:2, :2]) @ plane[:2]+plane[2]-point[2])
            blocked = False
            config = metadata.get('reconstruction', {})
            for area in config.get('floor_cutouts', []) + config.get('voids', []):
                if area.get('floor') not in (None, floor_ids[fi]):
                    continue
                blocked |= bool(np.any(polygon_mask(probe, area['vertices']) &
                    (height >= float(area.get('z_min', -np.inf))) & (height <= float(area.get('z_max', np.inf)))))
            if blocked:
                reports.append(dict(entry, status='explicit_cutout'))
                continue
            top = np.c_[xy, z]
            bottom = top-np.array([0, 0, settings.thickness])
            center = np.mean(np.r_[bottom, top], axis=0)
            vertices = np.r_[bottom, top]-center
            color = candidates[0]['rgba']
            geoms.append(dict(name=f'connection_{si}_{end}', pos=center.tolist(),
                size=(np.ptp(vertices, axis=0)/2).tolist(), vertices=vertices.tolist(),
                rgba=color[:], floor=fi, group=0, collision=True, euler=[0., 0., 0.]))
            reports.append(dict(entry, status='connected', length=distance, width=connector_width,
                                lateral_offset=lateral))
    return reports
