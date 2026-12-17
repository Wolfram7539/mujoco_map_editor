"""Building reconstruction adapted from the recorded-map reconstruction pipeline.

No site-specific coordinates: repair bounds, voids and inferred walls are explicit
annotations. Slab meshes have exact planar top faces, even on tilted surveys.
"""
from copy import deepcopy
import math
import numpy as np
from scipy import ndimage
from .model import PALETTE, rectangles, reconstruct_voxels, wall_tint


def polygon_mask(xy, vertices):
    """各XY点が床・壁の指定ポリゴン内にあるかを判定する。"""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[0] < 3 or vertices.shape[1] < 2 or not np.isfinite(vertices).all():
        raise ValueError('ポリゴンには3点以上の有限な頂点が必要です')
    inside = np.zeros(xy.shape[:-1], dtype=bool)
    x, y = xy[..., 0], xy[..., 1]
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        if abs(b[1]-a[1]) < 1e-12:
            continue
        inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
    return inside


def remove_small(mask, minimum):
    """セル数が閾値未満の孤立した領域をマスクから除く。"""
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum
    keep[0] = False
    return keep[labels]


def repair_mask(mask, closing, hole_cells, minimum_cells, protected):
    """保護領域を避けつつ床の小穴を埋め、小さな床片を除く。"""
    if closing:
        # Pad so closing never erodes observations at a map boundary.
        padded = np.pad(mask, closing+1)
        filled = ndimage.binary_closing(padded, iterations=closing)
        mask = mask | filled[closing+1:-closing-1, closing+1:-closing-1]
    holes = ndimage.binary_fill_holes(mask) & ~mask
    labels, _ = ndimage.label(holes)
    sizes = np.bincount(labels.ravel())
    keep = sizes <= hole_cells
    keep[0] = False
    mask |= keep[labels]
    return remove_small(mask & ~protected, minimum_cells) & ~protected


def fit_plane(points, elevation, band, strength=1., constrained=False):
    """Robust tilted-plane fit seeded near an annotated floor, then expanded."""
    if constrained and len(points) >= 12:
        matrix = np.c_[points[:, :2], np.ones(len(points))]
        coef = np.linalg.lstsq(matrix, points[:, 2], rcond=None)[0]
        for _ in range(10):
            keep = np.abs(points[:, 2]-matrix@coef) < .12
            if keep.sum() < 12:
                break
            coef = np.linalg.lstsq(matrix[keep], points[keep, 2], rcond=None)[0]
        if np.linalg.norm(coef[:2]) <= .2:
            return coef, int(len(points))
    seed = points[np.abs(points[:, 2]-elevation) <= max(.4, band)]
    if len(seed) < 12:
        return np.array([0., 0., elevation]), 0
    rng = np.random.default_rng(0)
    seed = seed[rng.choice(len(seed), min(5000, len(seed)), replace=False)]
    design = np.c_[seed[:, :2], np.ones(len(seed))]
    tolerance = min(.18, max(.03, band/2)) * float(np.clip(strength, .5, 1.5))
    best = np.array([0., 0., elevation])
    score = 0
    for _ in range(180):
        ids = rng.choice(len(seed), 3, replace=False)
        if abs(np.linalg.det(design[ids])) < 1e-8:
            continue
        coef = np.linalg.solve(design[ids], seed[ids, 2])
        if np.linalg.norm(coef[:2]) > .2:
            continue
        count = np.count_nonzero(np.abs(design@coef-seed[:, 2]) < tolerance)
        if count > score:
            best, score = coef, count
    candidates = points[rng.choice(len(points), min(30000, len(points)), replace=False)]
    matrix = np.c_[candidates[:, :2], np.ones(len(candidates))]
    for _ in range(6):
        residual = candidates[:, 2]-matrix@best
        keep = np.abs(residual) < tolerance
        if keep.sum() < 12:
            break
        coef = np.linalg.lstsq(matrix[keep], candidates[keep, 2], rcond=None)[0]
        if np.linalg.norm(coef[:2]) > .2:
            break
        best = coef
    return best, int(score)


def reconstruct_building(points, metadata, settings, *, floors_only=False):
    """点群と注釈から平面床・壁・階段を持つ建物形状を再構成する。"""
    floors = sorted(metadata['floors'], key=lambda f: float(f['elevation']))
    heights = np.array([float(f['elevation']) for f in floors])
    if not len(floors) or not np.isfinite(heights).all() or np.any(np.diff(heights) <= 0):
        raise ValueError('重複のない有限な床高さが必要です')
    yaw = math.radians(settings.yaw_degrees)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    local = np.asarray(points, dtype=float) @ rotation
    config = metadata.get('reconstruction', {})
    bounds = config.get('aligned_bounds')
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError('aligned_boundsは[[xmin,xmax],[ymin,ymax],[zmin,zmax]]です')
        local = local[((local >= bounds[:, 0]) & (local <= bounds[:, 1])).all(axis=1)]
    if not len(local):
        raise ValueError('再構成対象の点がありません')
    cell = settings.cell_size
    # 出力格子を細かくしても入力点群の標本間隔は変わらない。
    # 点数閾値は面積比、補間距離は入力ボクセルの実寸に合わせる。
    sampling = max(cell, float(metadata.get('voxel_size', cell)))
    support_radius = max(0, int(math.ceil((sampling / cell - 1.) / 2.)))
    floor_min_points = max(1, int(math.ceil(2 * (cell / sampling)**2)))
    closing_cells = int(math.ceil(settings.floor_closing * sampling / cell))
    origin = np.floor(local[:, :2].min(axis=0)/cell)*cell - cell
    indices = np.floor((local[:, :2]-origin)/cell).astype(int)
    shape = tuple(indices.max(axis=0)+2)
    if math.prod(shape) > 4_000_000:
        raise ValueError('グリッドが大きすぎます。セル寸法を増やすかaligned_boundsを指定してください')
    centers = np.moveaxis(np.indices(shape), 0, -1)*cell + origin + cell/2
    def occupancy(selection):
        """選択された点をXY格子に集計し、各セルの点数を返す。"""
        counts = np.zeros(shape, dtype=np.int32)
        np.add.at(counts, tuple(indices[selection].T), 1)
        return counts
    def local_polygon(vertices):
        """ワールド座標のポリゴンを建物の整列座標へ回転する。"""
        v = np.asarray(vertices, dtype=float)
        if v.ndim != 2 or v.shape[1] not in (2, 3):
            raise ValueError('ポリゴンの頂点はXYまたはXYZで指定してください')
        return v[:, :2] @ rotation[:2, :2]
    def flight_mask(xy, stair, margin=0., end_margin=None):
        """階段フライトの矩形範囲と指定余白に入るXYセルを示す。"""
        a, b = [np.asarray(stair[k], dtype=float) @ rotation for k in ('lower_landing','upper_landing')]
        delta = b[:2]-a[:2]
        length = np.linalg.norm(delta)
        if length < .05 or b[2] <= a[2] or float(stair['width']) <= 0:
            raise ValueError('階段端点と幅を確認してください')
        direction = delta/length
        rel = xy-a[:2]
        along = rel@direction
        across = rel@np.array([-direction[1],direction[0]])
        if end_margin is None:
            end_margin = margin
        return (along >= -end_margin) & (along <= length+end_margin) & (np.abs(across) <= float(stair['width'])/2+margin)
    stairs = metadata.get('stairs', [])
    stair_points = np.zeros(len(local), dtype=bool)
    from .annotation_geometry import stair_upper_cutoff
    for stair in stairs:
        footprint = flight_mask(local[:, :2], stair)
        lower, upper = float(stair['lower_landing'][2]), float(stair['upper_landing'][2])
        stair_points |= footprint & (local[:, 2] >= lower-settings.floor_band) & (local[:, 2] <= upper+settings.floor_band)
    landing_ids = {v['floor'] for v in metadata.get('landings', [])}
    planes, roles, areas = [], [], []
    for floor in floors:
        options = floor.get('reconstruction', {})
        candidate = local[~stair_points]
        if 'fit_aligned_bounds' in options:
            limits = np.asarray(options['fit_aligned_bounds'], dtype=float)
            if limits.shape != (3, 2) or not np.isfinite(limits).all():
                raise ValueError('fit_aligned_boundsは3軸のmin/maxを指定してください')
            candidate = candidate[((candidate >= limits[:, 0]) & (candidate <= limits[:, 1])).all(axis=1)]
        plane, support = fit_plane(candidate, float(floor['elevation']), settings.floor_band, settings.floor_smoothing, constrained='fit_aligned_bounds' in options)
        role = options.get('role', 'auto')
        if role not in ('auto','floor','landing'):
            raise ValueError('床のroleはauto / floor / landingです')
        area = 0.
        if role == 'auto':
            # An annotated landing with little planar area is not a whole story.
            residual = local[:,2]-(local[:,:2]@plane[:2]+plane[2])
            area = np.count_nonzero(occupancy((np.abs(residual)<settings.floor_band)&~stair_points) >= floor_min_points)*cell*cell
            role = 'landing' if floor['id'] in landing_ids and area < 20 else 'floor'
        if floor['id'] in landing_ids:
            role = 'landing'
        if role == 'landing':
            plane = np.array([0.,0.,float(floor['elevation'])])
        planes.append(plane)
        roles.append(role)
        areas.append(area)
    for fi, floor in enumerate(floors):
        if (floor.get('reconstruction', {}).get('role', 'auto') == 'auto'
                and floor['id'] in landing_ids and areas[fi] < max(20., .25*max(areas))):
            roles[fi] = 'landing'
            planes[fi] = np.array([0.,0.,heights[fi]])
    # Resolve support heights before generating openings and stair geometry.
    # A landing is one shared support plane, not the median Z of noisy clicks.
    for stair in stairs:
        for end, ref in (('lower_landing', 'lower_floor'), ('upper_landing', 'upper_floor')):
            point = np.asarray(stair[end], float) @ rotation
            plane_z = np.array([point[:2] @ p[:2]+p[2] for p in planes])
            fi = int(np.argmin(np.abs(plane_z-point[2])))
            stair[end][2] = float(plane_z[fi])
            stair[ref] = floors[fi]['id']
    geoms = []
    reports = []
    def add(name, pos, size, color, fi, angles=None, vertices=None,
            group=0, collision=True):
        """整列座標の形状をワールド座標へ戻して生成結果に追加する。"""
        g = dict(name=name, pos=(np.asarray(pos)@rotation.T).tolist(), size=list(size),
                 rgba=list(color), floor=fi, group=group, collision=collision,
                 euler=[0.,0.,yaw] if angles is None else angles)
        if vertices is not None:
            g['vertices'] = vertices.tolist()
        geoms.append(g)
    def slabs(mask, plane, fi, color, prefix, observed_floor=None):
        """床開口を適用したセル群を、平面上の矩形床メッシュに変換する。"""
        from .annotation_geometry import floor_cut_mask
        removed = floor_cut_mask(centers @ rotation[:2, :2].T,
                                 centers @ plane[:2] + plane[2],
                                 floors[fi]['id'], metadata, settings, observed_floor)
        mask = mask & ~removed
        # A convex slab per rectangle; top corners are exactly on the fitted plane.
        for i,a,j,b in rectangles(mask):
            xy = origin+np.array([(i+a)/2,(j+b)/2])*cell
            sx, sy = (a-i)*cell/2, (b-j)*cell/2
            top = float(xy@plane[:2]+plane[2])
            vertices = np.array([[-sx,-sy,0],[sx,-sy,0],[sx,sy,0],[-sx,sy,0]]*2, dtype=float)
            vertices[:,2] = vertices[:,:2]@plane[:2]
            vertices[:4,2] -= settings.thickness
            add(f'{prefix}_{fi}_{len(geoms)}', [*xy,top], [sx,sy,settings.thickness/2], (*color,1.), fi, vertices=vertices)
    for fi, (floor, plane, role) in enumerate(zip(floors, planes, roles)):
        color = tuple(floor.get('color', PALETTE[fi % len(PALETTE)]))
        if len(color) != 3 or not np.isfinite(color).all() or np.any(np.array(color)<0) or np.any(np.array(color)>1):
            raise ValueError('colorは0..1のRGBです')
        residual = local[:,2]-(local[:,:2]@plane[:2]+plane[2])
        # Use a narrow height band so nearby stair treads and walls cannot
        # masquerade as horizontal floor support in the cut margin.
        floor_evidence = occupancy((np.abs(residual) < min(.08, settings.floor_band/2))
                                   & ~stair_points) >= floor_min_points
        from .annotation_geometry import stair_top_floor_support
        # Floor returns inside the upper end are excluded as stair points
        # above, so recover them separately before repairing the slab mask.
        top_evidence = occupancy(np.abs(residual) < min(.08, settings.floor_band/2)) >= floor_min_points
        top_support = stair_top_floor_support(
            centers @ rotation[:2, :2].T, centers @ plane[:2]+plane[2],
            floor['id'], metadata, settings, top_evidence)
        protected = np.zeros(shape, dtype=bool)
        for stair in stairs:
            lo, hi = float(stair['lower_landing'][2]),float(stair['upper_landing'][2])
            # Clear the flight itself, but retain the floor immediately beyond
            # each end. End padding used for connection guides gouged the floor.
            if lo-settings.floor_band <= heights[fi] <= stair_upper_cutoff(
                    hi, metadata, stair.get('upper_floor')):
                footprint = flight_mask(centers, stair, margin=cell/2, end_margin=0.)
                core = flight_mask(centers, stair, margin=0., end_margin=0.)
                protected |= footprint & (core | ~floor_evidence) & ~top_support
        for void in config.get('voids', []):
            if void.get('floor') in (None, floor['id']):
                protected |= polygon_mask(centers, local_polygon(void['vertices']))
        observations = (np.abs(residual) < settings.floor_band) & ~stair_points
        mask = occupancy(observations) >= floor_min_points
        if role == 'landing':
            mask[:] = False
        else:
            mask = repair_mask(mask, closing_cells, settings.floor_hole_area/cell**2,
                               settings.minimum_floor_area/cell**2, protected)
            mask |= top_support
        # Keep each stair flight clear of story slabs. The measured landing
        # patches below are added back at their own measured height.
        mask &= ~protected
        for patch in config.get('floor_patches', []):
            if patch['floor'] == floor['id']:
                mask |= polygon_mask(centers, local_polygon(patch['vertices'])) & ~protected
        floor_landings = [landing for landing in metadata.get('landings', [])
                          if landing.get('floor') == floor['id']]
        if floor_landings:
            # An annotated landing defines the complete retained footprint for
            # that story. Remove all surrounding floor and keep only the union
            # of its explicitly marked polygons.
            landing_area = np.zeros(shape, dtype=bool)
            for landing in floor_landings:
                landing_area |= polygon_mask(centers, local_polygon(landing['vertices']))
            mask &= landing_area
        for landing in metadata.get('landings', []):
            if landing['floor'] == floor['id']:
                # A landing is emitted as its own slab below. Removing it from
                # this floor mask prevents stacked collision surfaces when its
                # measured height differs slightly from the story plane.
                mask &= ~polygon_mask(centers, local_polygon(landing['vertices']))
        if settings.floor_smoothing > 0 or role == 'landing':
            slabs(mask, plane, fi, color, 'floor', floor_evidence | top_support)
        else:
            # Zero disables height flattening but keeps the topology repairs.
            sums = np.zeros(shape)
            np.add.at(sums, tuple(indices[observations].T), local[observations,2])
            counts = occupancy(observations)
            values = centers@plane[:2]+plane[2]
            values = np.divide(sums, counts, out=values, where=counts>0)
            levels = np.round(values/.02)*.02
            for level in np.unique(levels[mask]):
                slabs(mask & (levels==level), [0.,0.,level], fi,color,'floor', floor_evidence | top_support)
        for landing in metadata.get('landings', []):
            if landing['floor'] == floor['id']:
                patch = polygon_mask(centers, local_polygon(landing['vertices']))
                if np.any(patch):
                    measured_z = float(plane[2])
                    polygon = local_polygon(landing['vertices'])
                    edges = np.roll(polygon, -1, axis=0)-polygon
                    turns = edges[:,0]*np.roll(edges[:,1], -1)-edges[:,1]*np.roll(edges[:,0], -1)
                    from .annotation_geometry import floor_cut_mask
                    removed = floor_cut_mask(centers @ rotation[:2, :2].T,
                                             measured_z, floor['id'], metadata, settings)
                    if (len(polygon) == 4 and (np.all(turns > 0) or np.all(turns < 0))
                            and not np.any(patch & removed)
                            and not config.get('floor_cutouts')):
                        # Keep the actual convex landing boundary instead of
                        # dropping half-cells along the hand-drawn polygon.
                        xy = polygon.mean(axis=0)
                        top = np.c_[polygon-xy, np.zeros(4)]
                        bottom = top-np.array([0., 0., settings.thickness])
                        half = np.max(np.abs(polygon-xy), axis=0)
                        add(f'landing_{fi}_{len(geoms)}', [*xy, measured_z],
                            [*half, settings.thickness/2], (*color, 1.), fi,
                            vertices=np.r_[bottom, top])
                    else:
                        slabs(patch, np.array([0.,0.,measured_z]), fi, color, 'landing')
        wall_count = 0
        if not floors_only and role != 'landing':
            following = next((planes[k] for k in range(fi+1,len(floors)) if roles[k]=='floor'), None)
            top = (local[:,:2]@following[:2]+following[2]-settings.thickness) if following is not None else (local[:,:2]@plane[:2]+plane[2]+settings.wall_height)
            valid = (residual>.35) & (residual<min(settings.wall_height,2.4)) & (local[:,2]<top) & ~stair_points
            bands = np.floor(residual/.25).astype(int)
            support = np.zeros(shape, dtype=np.int16)
            for layer in np.unique(bands[valid]):
                counts = occupancy(valid & (bands==layer))
                if support_radius:
                    # 近隣の高さ支持を集約するが、壁の出力幅は膨張させない。
                    counts = ndimage.convolve(counts, np.ones(
                        (2*support_radius+1, 2*support_radius+1), dtype=np.int32),
                        mode='constant')
                minimum = max(1, int(math.ceil(settings.wall_min_points * (cell/sampling)**2)))
                support += counts >= minimum
            observed_wall = occupancy(valid) > 0
            if support_radius:
                support[~observed_wall] = 0
            wall = support>=settings.wall_support_layers
            if settings.wall_smoothing:
                # 薄い壁は2D closingだけでは点間の欠けが残る。整列した
                # 壁の方向にのみ補間して厚みを増やさず連続させる。
                span = 2*int(math.ceil(settings.wall_smoothing*sampling/cell))+1
                wall |= (ndimage.binary_closing(wall, structure=np.ones((span, 1))) |
                         ndimage.binary_closing(wall, structure=np.ones((1, span))))
                wall |= ndimage.binary_closing(wall, iterations=int(math.ceil(
                    settings.wall_smoothing * sampling / cell)))
            wall = remove_small(wall, 3)
            # Stairwell walls need not touch the remaining floor: cutting the
            # stair opening also removes that support. Keep observed vertical
            # surfaces beside flights, including switchback divider walls.
            near_floor = ndimage.binary_dilation(mask, iterations=int(math.ceil(3*sampling/cell)))
            corridor = np.zeros(shape, dtype=bool)
            beside_stairs = np.zeros(shape, dtype=bool)
            for stair in stairs:
                corridor |= flight_mask(centers, stair)
                beside_stairs |= flight_mask(centers, stair, margin=3*sampling)
            wall &= near_floor | beside_stairs
            wall &= ~corridor
            # A story wall is normally extruded directly to the next full
            # floor. In switchback stairwells that skips intermediate
            # landings, so the inner divider can continue through the
            # landing's walking space. Remove only the columns that cross an
            # intermediate landing, with enough XY clearance for the robot.
            footprint = metadata.get('robot_footprint', {})
            robot_clearance = (max(float(footprint.get('width', 0.)),
                                   float(footprint.get('length', 0.))) / 2
                               + float(footprint.get('safety_margin', 0.)))
            lower_surface = centers @ plane[:2] + plane[2]
            upper_surface = (centers @ following[:2] + following[2] - settings.thickness
                             if following is not None
                             else lower_surface + settings.wall_height)
            for landing in metadata.get('landings', []):
                landing_index = next((k for k, item in enumerate(floors)
                                      if item['id'] == landing.get('floor')), None)
                if landing_index is None or roles[landing_index] != 'landing':
                    continue
                landing_z = float(planes[landing_index][2])
                crosses_landing = ((landing_z > lower_surface + .05)
                                   & (landing_z < upper_surface - .05))
                landing_area = polygon_mask(centers, local_polygon(landing['vertices']))
                if robot_clearance > 0:
                    distance = ndimage.distance_transform_edt(~landing_area, sampling=cell)
                    landing_area |= distance <= robot_clearance
                wall &= ~(landing_area & crosses_landing)
            for void in config.get('wall_openings', []):
                if void.get('floor') in (None,floor['id']):
                    wall &= ~polygon_mask(centers, local_polygon(void['vertices']))
            for i,a,j,b in rectangles(wall):
                xy = origin+np.array([(i+a)/2,(j+b)/2])*cell
                z0 = float(xy@plane[:2]+plane[2])
                z1 = float(xy@following[:2]+following[2]-settings.thickness) if following is not None else z0+settings.wall_height
                if z1>z0:
                    add(f'wall_{fi}_{len(geoms)}', [*xy,(z0+z1)/2],[(a-i)*cell/2,(b-j)*cell/2,(z1-z0)/2],(*wall_tint(color),settings.wall_alpha),fi)
                    wall_count += 1
        reports.append(dict(id=floor['id'], role=role, plane=plane.tolist(), floor_area_m2=float(mask.sum()*cell**2), wall_geoms=wall_count))
    adapted = deepcopy(metadata)
    connections = []
    if not floors_only and metadata.get('stair_generation_enabled', True):
        geoms.extend(reconstruct_voxels(local@rotation.T, adapted, settings, stairs_only=True))
        from .connections import connect_stairs
        connections = connect_stairs(geoms, metadata, floors, planes, rotation, settings)
    for wi, wall in enumerate([] if floors_only else config.get('walls', [])):
        a,b = np.asarray(wall['start'],float),np.asarray(wall['end'],float)
        delta=b-a
        length=np.linalg.norm(delta[:2])
        bottom, top, thickness = float(wall['bottom']),float(wall['top']),float(wall.get('thickness',.12))
        if length<=0 or top<=bottom or thickness<=0 or not np.isfinite([*a,*b,bottom,top,thickness]).all():
            raise ValueError('補修壁の寸法を確認してください')
        fi = [f['id'] for f in floors].index(wall['floor'])
        position = np.array([*(a[:2]+b[:2])/2,(bottom+top)/2])@rotation
        add(f'repair_wall_{wi}',position,[length/2,thickness/2,(top-bottom)/2],(*wall_tint(PALETTE[fi%len(PALETTE)]),settings.wall_alpha),fi,
            angles=[0.,0.,math.atan2(delta[1],delta[0])])
    if not geoms and not floors_only:
        raise ValueError('支持点が不足しています。床高さ・抽出幅・最小床面積を確認してください')
    metadata['reconstruction_report'] = {'method':'architectural', 'floors':reports,
                                       'connections': connections,
                                       'geometry_count':len(geoms)}
    return geoms
