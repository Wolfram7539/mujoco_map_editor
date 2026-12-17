"""Rectangular stair annotations and floor openings."""
import math
import numpy as np
from scipy.spatial import ConvexHull


STAIR_TOP_CLEARANCE = .2


def stair_upper_cutoff(top, metadata, upper_floor=None):
    """Stop an opening near the stair top, before any higher story."""
    top = float(top)
    floors = metadata.get('floors', [])
    if upper_floor is None and floors:
        upper_floor = min(floors, key=lambda floor: abs(float(floor['elevation'])-top))['id']
    higher = [float(floor['elevation']) for floor in floors
              if floor['id'] != upper_floor and float(floor['elevation']) > top + 1e-6]
    limit = top + STAIR_TOP_CLEARANCE
    if higher:
        limit = min(limit, (top + min(higher)) / 2.)
    return limit


def snap_stairs(metadata, settings):
    """階段端点と幅を指定格子に揃え、元の高さは維持する。"""
    step = settings.stair_snap_grid
    if step == 0:
        return
    grid_angle = math.radians(settings.yaw_degrees)
    for stair in metadata.get('stairs', []):
        a, b = (np.asarray(stair[key], dtype=float) for key in ('lower_landing', 'upper_landing'))
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite([*a, *b]).all():
            raise ValueError('階段端点は有限なXYZで指定してください')
        delta = b[:2] - a[:2]
        length = np.linalg.norm(delta)
        if length < .05:
            raise ValueError('階段の水平長が短すぎます')
        angle = math.atan2(delta[1], delta[0])
        aligned = grid_angle + round((angle-grid_angle)/(math.pi/2))*math.pi/2
        if abs(angle-aligned) <= math.radians(10):
            angle = aligned
        basis = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        ends = np.array([a[:2], b[:2]]) @ basis
        across = round(float(ends[:, 1].mean())/step)*step
        start, finish = np.round(ends[:, 0]/step)*step
        if finish <= start:
            finish = start + step
        raw_width = float(stair['width'])
        if not np.isfinite(raw_width) or raw_width <= 0:
            raise ValueError('階段幅は正の有限値で指定してください')
        width = max(step, round(raw_width/step)*step)
        xy = np.array([[start, across], [finish, across]]) @ basis.T
        stair['lower_landing'] = [*xy[0].tolist(), float(a[2])]
        stair['upper_landing'] = [*xy[1].tolist(), float(b[2])]
        stair['width'] = width
        if 'region' in stair:
            stair['region'].update(lower_edge_center=stair['lower_landing'][:],
                                   upper_edge_center=stair['upper_landing'][:], width=width)


def polygon_mask(xy, vertices):
    """各XY点が指定ポリゴンの内側にあるかを判定する。"""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or len(vertices) < 3 or vertices.shape[1] not in (2, 3) or not np.isfinite(vertices).all():
        raise ValueError('床削除ポリゴンは3点以上の有限なXYまたはXYZで指定してください')
    inside = np.zeros(xy.shape[:-1], dtype=bool)
    x, y = xy[..., 0], xy[..., 1]
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        if abs(b[1]-a[1]) > 1e-12:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
    return inside


def stair_pair_voids(metadata, settings):
    """Opening at the upper story of each nearby switchback pair."""
    floors = metadata.get('floors', [])
    if not floors:
        return []
    elevations = {floor['id']: float(floor['elevation']) for floor in floors}
    stairs = metadata.get('stairs', [])

    def level(stair, endpoint, reference):
        """階段端点が属する床IDを注釈または最も近い床高さから求める。"""
        floor_id = stair.get(reference)
        if floor_id in elevations:
            return floor_id
        height = float(stair[endpoint][2])
        return min(elevations, key=lambda key: abs(elevations[key]-height))

    def near_landing(point, landing, width):
        """階段端点が踊り場ポリゴンまたはその近傍にあるか調べる。"""
        polygon = np.asarray(landing['vertices'], float)[:, :2]
        point = np.asarray(point, float)[:2]
        if polygon_mask(point[None, :], polygon)[0]:
            return True
        edges = np.roll(polygon, -1, axis=0)-polygon
        lengths = np.sum(edges*edges, axis=1)
        t = np.divide(np.sum((point-polygon)*edges, axis=1), lengths,
                      out=np.zeros(len(edges)), where=lengths > 0)
        nearest = polygon+np.clip(t, 0, 1)[:, None]*edges
        return np.min(np.linalg.norm(nearest-point, axis=1)) <= max(1., float(width))

    openings = []
    for landing in metadata.get('landings', []):
        landing_id = landing.get('floor')
        if landing_id not in elevations:
            continue
        incoming = [i for i, stair in enumerate(stairs)
                    if level(stair, 'upper_landing', 'upper_floor') == landing_id
                    and float(stair['lower_landing'][2]) < elevations[landing_id]-settings.floor_band
                    and near_landing(stair['upper_landing'], landing, stair['width'])]
        outgoing = [i for i, stair in enumerate(stairs)
                    if level(stair, 'lower_landing', 'lower_floor') == landing_id
                    and float(stair['upper_landing'][2]) > elevations[landing_id]+settings.floor_band
                    and near_landing(stair['lower_landing'], landing, stair['width'])]
        candidates = []
        for i in incoming:
            for j in outgoing:
                first, second = stairs[i], stairs[j]
                a0, a1 = (np.asarray(first[k], float)[:2] for k in ('lower_landing', 'upper_landing'))
                b0, b1 = (np.asarray(second[k], float)[:2] for k in ('lower_landing', 'upper_landing'))
                da, db = a1-a0, b1-b0
                if np.linalg.norm(da) < .05 or np.linalg.norm(db) < .05:
                    continue
                # Only adjacent, opposing flights can bound one stairwell.
                if float(da@db)/(np.linalg.norm(da)*np.linalg.norm(db)) > -.8:
                    continue
                distance = float(np.linalg.norm(a1-b0))
                if distance > max(3., 2*(float(first['width'])+float(second['width']))):
                    continue
                candidates.append((distance, i, j))
        # A flight belongs to its closest partner, never every staircase on
        # the same landing level in a building with multiple stairwells.
        best_in = {i: min((c for c in candidates if c[1] == i), default=None)
                   for i in incoming}
        best_out = {j: min((c for c in candidates if c[2] == j), default=None)
                    for j in outgoing}
        for distance, i, j in candidates:
            if best_in[i] != (distance, i, j) or best_out[j] != (distance, i, j):
                continue
            corners = []
            for stair in (stairs[i], stairs[j]):
                a, b = (np.asarray(stair[k], float)[:2] for k in ('lower_landing', 'upper_landing'))
                axis = (b-a)/np.linalg.norm(b-a)
                side = np.array([-axis[1], axis[0]])*(float(stair['width'])/2+settings.floor_cut_margin)
                corners.extend((a+side, a-side, b+side, b-side))
            corners = np.asarray(corners)
            hull = corners[ConvexHull(corners).vertices]
            upper_floor = level(stairs[j], 'upper_landing', 'upper_floor')
            stair_top = max(float(first['upper_landing'][2]),
                            float(second['upper_landing'][2]))
            openings.append((upper_floor, hull, stair_upper_cutoff(stair_top, metadata, upper_floor)))
    return openings


def stair_top_floor_support(world_xy, z, floor_id, metadata, settings, observed_floor):
    """Identify scanned upper-floor cells at the end of an annotated flight."""
    supported = np.zeros(world_xy.shape[:-1], dtype=bool)
    if observed_floor is None:
        return supported
    for stair in metadata.get('stairs', []):
        if stair.get('upper_floor') != floor_id:
            continue
        a, b = (np.asarray(stair[key], float) for key in ('lower_landing', 'upper_landing'))
        d = b[:2]-a[:2]
        length = np.linalg.norm(d)
        if length < .05:
            continue
        axis = d/length
        relative = world_xy-a[:2]
        along = relative@axis
        across = np.abs(relative@np.array([-axis[1], axis[0]]))
        transition = max(.4, 2*settings.cell_size)
        supported |= (observed_floor & (np.abs(z-b[2]) <= settings.floor_band)
                      & (along >= length-transition) & (along <= length)
                      & (across <= float(stair['width'])/2))
    return supported


def floor_cut_mask(world_xy, z, floor_id, metadata, settings, observed_floor=None):
    """Cut stair openings while retaining measured floor beside each flight."""
    cut = np.zeros(world_xy.shape[:-1], dtype=bool)
    margin = settings.floor_cut_margin + settings.cell_size*math.sqrt(2)/2
    for stair in metadata.get('stairs', []):
        a, b = (np.asarray(stair[key], float) for key in ('lower_landing', 'upper_landing'))
        d = b[:2]-a[:2]
        length = np.linalg.norm(d)
        if length < .05:
            continue
        axis = d/length
        relative = world_xy-a[:2]
        along = relative@axis
        across = np.abs(relative@np.array([-axis[1], axis[0]]))
        # The lateral margin clears the ramp sides; the longitudinal cut ends
        # exactly at the annotated stair endpoints so adjacent floor survives.
        footprint = ((along >= 0.) & (along <= length)
                     & (across <= float(stair['width'])/2+margin))
        upper_limit = stair_upper_cutoff(max(a[2], b[2]), metadata,
                                         stair.get('upper_floor'))
        opening = footprint & (z >= min(a[2], b[2])-settings.stair_cut_below) & (z <= upper_limit)
        if observed_floor is not None:
            # A scan-supported floor outside the physical ramp width is not
            # part of the stair opening, even when it falls in the safety margin.
            opening &= (across <= float(stair['width'])/2) | ~observed_floor
            opening &= ~stair_top_floor_support(world_xy, z, floor_id,
                                                {'stairs': [stair]}, settings, observed_floor)
        cut |= opening
    for upper_floor, polygon, upper_limit in stair_pair_voids(metadata, settings):
        if floor_id == upper_floor:
            cut |= polygon_mask(world_xy, polygon) & (z <= upper_limit)
    # Preserve annotated landing support from automatic stair openings.
    for landing in metadata.get('landings', []):
        if landing.get('floor') == floor_id:
            cut &= ~polygon_mask(world_xy, landing['vertices'])
    for landing in metadata.get('landings', []):
        if landing.get('floor') == floor_id or settings.landing_clearance == 0:
            continue
        vertices = np.asarray(landing['vertices'], float)
        level = landing.get('elevation')
        if level is None:
            level = next((f['elevation'] for f in metadata['floors'] if f['id'] == landing.get('floor')), None)
        if level is None:
            level = float(np.median(vertices[:, 2])) if vertices.shape[1] == 3 else 0.
        upper_limit = float(level)+settings.landing_clearance
        # Landing clearance is independent of the stair-top opening: a floor
        # one story above the landing must be removable by this setting.
        cut |= polygon_mask(world_xy, vertices) & (z > float(level)+settings.thickness) & (z <= upper_limit)
    for area in metadata.get('reconstruction', {}).get('floor_cutouts', []):
        if area.get('floor') not in (None, floor_id):
            continue
        low, high = float(area.get('z_min', -np.inf)), float(area.get('z_max', np.inf))
        if np.isnan(low) or np.isnan(high) or low > high:
            raise ValueError('床削除範囲のz_min / z_maxを確認してください')
        cut |= polygon_mask(world_xy, area['vertices']) & (z >= low) & (z <= high)
    return cut
