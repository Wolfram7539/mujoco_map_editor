"""File format and geometry model used by the semantic-map GUI."""
from pathlib import Path
from copy import deepcopy
import math
import json
import re
import struct
import shutil

import numpy as np
import yaml

from .point_cloud import read_point_cloud, find_cloud_reference, CLOUD_FILE_SUFFIXES


def _lzf_decompress(data, expected_size):
    """Decode the LZF stream used by PCD DATA binary_compressed."""
    source, output, index = memoryview(data), bytearray(), 0
    while index < len(source):
        control = source[index]; index += 1
        if control < 32:
            length = control + 1
            if index + length > len(source):
                raise ValueError('truncated LZF literal block')
            output.extend(source[index:index + length]); index += length
            continue
        length = control >> 5
        reference = len(output) - ((control & 0x1f) << 8) - 1
        if length == 7:
            if index >= len(source):
                raise ValueError('truncated LZF length')
            length += source[index]; index += 1
        if index >= len(source):
            raise ValueError('truncated LZF reference')
        reference -= source[index]; index += 1
        length += 2
        if reference < 0:
            raise ValueError('invalid LZF back reference')
        for _ in range(length):
            if reference >= len(output):
                raise ValueError('invalid LZF copy length')
            output.append(output[reference]); reference += 1
    if len(output) != expected_size:
        raise ValueError(f'LZF size mismatch: expected {expected_size}, got {len(output)}')
    return bytes(output)


def _pcd_dtype(fields, sizes, types, counts):
    names, formats, offsets, offset = [], [], [], 0
    for name, size, kind, count in zip(fields, sizes, types, counts):
        key = (kind.upper(), int(size))
        code = {('F', 4): '<f4', ('F', 8): '<f8', ('I', 1): 'i1',
                ('I', 2): '<i2', ('I', 4): '<i4', ('U', 1): 'u1',
                ('U', 2): '<u2', ('U', 4): '<u4'}.get(key)
        if code is None:
            raise ValueError(f'Unsupported PCD field type {key}')
        names.append(name)
        formats.append(code if int(count) == 1 else (code, int(count)))
        offsets.append(offset)
        offset += int(size) * int(count)
    return np.dtype({'names': names, 'formats': formats, 'offsets': offsets,
                     'itemsize': offset})


def read_pcd(path):
    """Read XYZ from ASCII, binary or PCL binary_compressed PCD."""
    data = Path(path).expanduser().read_bytes()
    match = re.search(br'(?mi)^DATA\s+(ascii|binary|binary_compressed)\s*\r?\n', data)
    if not match:
        raise ValueError('PCD DATA ascii/binary/binary_compressed header was not found')
    header = data[:match.start()].decode('ascii', errors='strict')
    payload = data[match.end():]
    values = {}
    for line in header.splitlines():
        parts = line.strip().split()
        if parts and not parts[0].startswith('#'):
            values[parts[0].upper()] = parts[1:]
    fields = [name.lower() for name in (values.get('FIELDS') or values.get('FIELD') or [])]
    if not fields or not {'x', 'y', 'z'} <= set(fields):
        raise ValueError('PCD must contain x, y and z fields')
    sizes = list(map(int, values.get('SIZE', ['4'] * len(fields))))
    types = values.get('TYPE', ['F'] * len(fields))
    counts = list(map(int, values.get('COUNT', ['1'] * len(fields))))
    if not (len(sizes) == len(types) == len(counts) == len(fields)):
        raise ValueError('PCD FIELDS, SIZE, TYPE and COUNT lengths do not match')
    if 'POINTS' in values:
        count = int(values['POINTS'][0])
    else:
        width = int((values.get('WIDTH') or ['0'])[0])
        height = int((values.get('HEIGHT') or ['1'])[0])
        count = width * height
    mode = match.group(1).lower()
    if mode == b'binary':
        dtype = _pcd_dtype(fields, sizes, types, counts)
        if len(payload) < count * dtype.itemsize:
            raise ValueError('PCD binary payload is shorter than its header')
        array = np.frombuffer(payload, dtype=dtype, count=count)
        points = np.column_stack([array[name] for name in ('x', 'y', 'z')])
    elif mode == b'binary_compressed':
        if len(payload) < 8:
            raise ValueError('PCD compressed-size header is truncated')
        compressed_size, uncompressed_size = struct.unpack_from('<II', payload)
        if len(payload) < 8 + compressed_size:
            raise ValueError('PCD compressed payload is shorter than its header')
        raw = _lzf_decompress(payload[8:8 + compressed_size], uncompressed_size)
        field_offset, columns = 0, {}
        for name, size, kind, field_count in zip(fields, sizes, types, counts):
            dtype = _pcd_dtype([name], [size], [kind], [1]).fields[name][0]
            byte_count = count * int(size) * int(field_count)
            if field_offset + byte_count > len(raw):
                raise ValueError(f'PCD compressed field {name} exceeds payload')
            field = np.frombuffer(raw, dtype=dtype, count=count * int(field_count),
                                  offset=field_offset).reshape(count, int(field_count))
            columns[name] = field[:, 0]
            field_offset += byte_count
        points = np.column_stack([columns[name] for name in ('x', 'y', 'z')])
    else:
        if count == 0 or not payload.strip():
            return np.empty((0, 3), dtype=np.float64)
        rows = np.loadtxt(payload.decode('ascii').splitlines(), ndmin=2)
        offsets = np.cumsum([0] + counts[:-1]).tolist()
        indices = [offsets[fields.index(name)] for name in ('x', 'y', 'z')]
        if rows.shape[1] < sum(counts):
            raise ValueError('PCD ASCII row has fewer columns than its header')
        points = rows[:, indices]
    points = np.asarray(points, dtype=np.float64)
    return points[np.isfinite(points).all(axis=1)]


def _rotate_xy(points, yaw_deg):
    """Rotate XYZ points about the world Z axis without changing Z."""
    values = np.asarray(points, dtype=np.float64)
    if not yaw_deg:
        return values.copy()
    angle = math.radians(yaw_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    rotated = values.copy()
    rotated[:, 0] = cosine * values[:, 0] - sine * values[:, 1]
    rotated[:, 1] = sine * values[:, 0] + cosine * values[:, 1]
    return rotated


def voxelize(points, size, yaw_deg=0.):
    if not np.isfinite(size) or size <= 0:
        raise ValueError('voxel size must be positive')
    if not np.isfinite(yaw_deg):
        raise ValueError('voxel yaw must be finite')
    points = np.asarray(points, dtype=np.float64)
    if not len(points):
        return np.empty((0, 3), dtype=np.float32)
    # Quantize in a grid aligned to the building, then return centres in the
    # unchanged world frame so annotations, goals and odometry still match.
    local = _rotate_xy(points, -yaw_deg)
    # Keep points which lie on a voxel boundary in that voxel.  The epsilon
    # prevents values such as 2.4 / .2 becoming 11.999999999999998.
    scaled = local / size
    keys = np.floor(scaled + 1e-9).astype(np.int64)
    unique = np.unique(keys, axis=0)
    centers = (unique.astype(np.float64) + .5) * size
    return _rotate_xy(centers, yaw_deg).astype(np.float32)


def stair_cloud_alignment_errors(points, stairs, margin=1.):
    """Detect gross coordinate-frame mismatches without rejecting sparse stair scans."""
    if not len(points):
        return []
    low, high = np.asarray(points, dtype=float).min(axis=0), np.asarray(points, dtype=float).max(axis=0)
    errors = []
    for stair in stairs:
        ends = np.asarray([stair.get('lower_landing', []),
                           stair.get('upper_landing', [])], dtype=float)
        if ends.shape != (2, 3) or not np.isfinite(ends).all():
            continue
        # A whole flight outside the scanned bounds cannot be aligned by
        # local stair fitting. Allow generous margin for missing end returns.
        if np.any(ends.min(axis=0) > high + margin) or np.any(ends.max(axis=0) < low - margin):
            errors.append(
                f"{stair.get('id', 'stair')}: 階段全体が点群範囲外です。"
                f"端点={ends.round(2).tolist()}, "
                f"点群範囲={low.round(2).tolist()} ～ {high.round(2).tolist()}。"
                "別の地図または座標系の点群が指定されていないか確認してください。")
    return errors


def detect_floor_heights(voxels, voxel_size, minimum_separation=.6, max_floors=12):
    """Find strong horizontal height layers from occupied voxel centres."""
    if not len(voxels):
        return []
    z = np.asarray(voxels)[:, 2]
    bin_size = max(float(voxel_size), .05)
    low, high = np.floor(z.min() / bin_size) * bin_size, np.ceil(z.max() / bin_size) * bin_size
    edges = np.arange(low, high + 2 * bin_size, bin_size)
    counts, edges = np.histogram(z, bins=edges)
    candidates = []
    # Full building maps contain many stair treads and horizontal wall samples.
    # A floor slab spans much more area, so keep only peaks close to the
    # strongest layer and merge its top/underside into one candidate.
    threshold = max(8, int(counts.max() * .45))
    for i, count in enumerate(counts):
        before = counts[i - 1] if i else -1
        after = counts[i + 1] if i + 1 < len(counts) else -1
        if count >= threshold and count >= before and count >= after:
            candidates.append((int(count), float((edges[i] + edges[i + 1]) / 2.)))
    clusters = []
    merge_distance = max(.55, 2.5 * bin_size)
    for count, height in sorted(candidates, key=lambda value: value[1]):
        if clusters and height - clusters[-1][-1][1] <= merge_distance:
            clusters[-1].append((count, height))
        else:
            clusters.append([(count, height)])
    # The uppermost strong surface in each slab cluster is its walkable face.
    ranked = [(max(value[0] for value in cluster), max(value[1] for value in cluster))
              for cluster in clusters]
    selected = []
    for count, height in sorted(ranked, reverse=True):
        if all(abs(height - other[1]) >= minimum_separation for other in selected):
            selected.append((count, height))
        if len(selected) >= max_floors:
            break
    return [height for _, height in sorted(selected, key=lambda item: item[1])]


def detect_landing_heights(voxels, voxel_size, floor_heights, voxel_yaw_deg=0.):
    """Find smaller horizontal platforms between adjacent main floor slabs.

    A wide connected 2-D interior distinguishes a landing from a narrow stair
    tread or a vertical wall.  One strongest platform is returned per gap.
    """
    if len(floor_heights) < 2 or not len(voxels):
        return []
    from scipy import ndimage

    size = float(voxel_size)
    aligned = _rotate_xy(voxels, -voxel_yaw_deg)
    keys = np.rint(aligned / size - .5).astype(np.int32)
    xy = keys[:, :2] - keys[:, :2].min(axis=0)
    shape = tuple((xy.max(axis=0) + 1).tolist())
    if shape[0] * shape[1] > 5_000_000:
        raise ValueError('floor detection XY grid is too large')
    scores = {}
    kernel = np.ones((3, 3), dtype=np.uint8)
    for level in range(int(keys[:, 2].min()), int(keys[:, 2].max()) + 1):
        height = (float(level) + .5) * size
        if not any(lower + .6 < height < upper - .6
                   for lower, upper in zip(floor_heights, floor_heights[1:])):
            continue
        plane = np.zeros(shape, dtype=bool)
        cells = xy[keys[:, 2] == level]
        if not len(cells):
            scores[height] = 0
            continue
        plane[cells[:, 0], cells[:, 1]] = True
        neighbors = ndimage.convolve(plane.astype(np.uint8), kernel, mode='constant')
        interior = plane & (neighbors >= 7)
        if not interior.any():
            scores[height] = 0
            continue
        components, _ = ndimage.label(interior, structure=kernel)
        scores[height] = int(np.bincount(components[interior]).max())

    landings = []
    min_area = max(6, int(round(.36 / size**2)))
    for lower, upper in zip(floor_heights, floor_heights[1:]):
        candidates = [(z, score) for z, score in scores.items()
                      if lower + .6 < z < upper - .6]
        if not candidates:
            continue
        best_z, best_score = max(candidates, key=lambda item: item[1])
        baseline = float(np.median([score for _, score in candidates]))
        if best_score < min_area or best_score < 1.8 * baseline:
            continue
        # The lower face of a thick landing can contain more points than its
        # walkable top; choose the upper face of the same planar cluster.
        top = max(z for z, score in candidates
                  if abs(z - best_z) <= max(.4, 2.1 * size)
                  and score >= .55 * best_score)
        landings.append(top)
    return landings


def write_xyz_pcd(path, points):
    points = np.asarray(points, dtype='<f4')
    header = ('# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\n'
              'TYPE F F F\nCOUNT 1 1 1\n'
              f'WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA binary\n').encode()
    Path(path).write_bytes(header + points.tobytes())


def normalize_map_defaults(document):
    """Migrate implicit settings from old serialized maps; new maps have none.

    The mode marker also distinguishes a deliberately omitted footprint from
    an old map that used the original implicit dimensions.
    """
    if 'mujoco_default_stair_mode' not in document:
        legacy = document.get('schema_version') == 1 or 'editor_version' in document
        document['mujoco_default_stair_mode'] = 'lidar_steps_ramp' if legacy else 'steps'
        if legacy:
            document['robot_footprint'] = {
                'width': .40, 'length': .70, 'safety_margin': .08,
                **(document.get('robot_footprint') or {})}
    return document


class SemanticMapModel:
    schema_version = 1

    def __init__(self, frame_id='map', voxel_size=.20, voxel_yaw_deg=0.):
        self.frame_id = frame_id
        self.voxel_size = float(voxel_size)
        self.voxel_yaw_deg = float(voxel_yaw_deg)
        self.source_path = None
        self.source_points = np.empty((0, 3))
        self.base_voxels = np.empty((0, 3), dtype=np.float32)
        self.voxels = np.empty((0, 3), dtype=np.float32)
        self.cleanup_radius = 1
        self.cleanup_min_neighbors = 0
        self.clip_axes = {axis: {'enabled': False, 'threshold': 0., 'hide_above': True}
                          for axis in ('x', 'y', 'z')}
        self.floors = []
        self.landing_aware_floors = False
        self.stairs = []
        self.landings = []
        self.portals = []
        self.keepout_zones = []
        # Optional navigation annotation, not a requirement for map geometry.
        self.robot_footprint_enabled = False
        self.robot_width = .50
        self.robot_length = .50
        self.safety_margin = .05
        self.static_wall_keepout_radius = 0.
        self.history = []
        self.scene_options = {'mujoco_default_stair_mode': 'steps'}
        self.floor_support_options = {}

    def load_point_cloud(self, path):
        source_path = Path(path).expanduser().resolve()
        points = read_point_cloud(source_path)
        if not len(points):
            raise ValueError('元の点群に有効なXYZ点がありません')
        voxels = voxelize(points, self.voxel_size, self.voxel_yaw_deg)
        # Old projects may reference their own preview PCD rather than the
        # full source saved in NPZ. That preview is the same world map too.
        same_cloud = any(points.shape == previous.shape
                         and np.allclose(points, previous, atol=1e-5, rtol=0)
                         for previous in (self.source_points, self.voxels))
        if not same_cloud:
            if len(self.source_points):
                # Do not carry a previous map's machine-specific settings
                # into a newly imported, independent environment.
                self.robot_footprint_enabled = False
                self.robot_width, self.robot_length, self.safety_margin = .50, .50, .05
            # Annotations are world coordinates, not properties of arbitrary
            # clouds. Never retain them when switching to a different map.
            self.floors = []
            self.stairs = []
            self.landings = []
            self.portals = []
            self.keepout_zones = []
            self.history = []
            self.scene_options = {'mujoco_default_stair_mode': 'steps'}
            self.floor_support_options = {}
        self.source_path = source_path
        self.source_points = points
        self.base_voxels = voxels
        self._apply_cleanup()
        return len(self.source_points), len(self.voxels)

    # Keep the original model API for existing callers.
    load_pcd = load_point_cloud

    def load_semantic(self, path):
        """Load a semantic editor save or import a point-cloud-linked YAML for annotation."""
        path = Path(path).expanduser().resolve()
        document = normalize_map_defaults(yaml.safe_load(path.read_text()) or {})
        self.scene_options = {key: deepcopy(document[key]) for key in (
            'mujoco_editor_settings', 'mujoco_default_stair_mode', 'reconstruction',
            'stair_generation_enabled', 'landing_generation_enabled') if key in document}
        self.frame_id = str(document.get('frame_id', 'odom'))
        self.voxel_size = float(document.get('voxel_size', self.voxel_size))
        editor = document.get('editor_settings', {})
        self.landing_aware_floors = bool(editor.get('landing_aware_floors', False))
        self.voxel_yaw_deg = float(editor.get('voxel_yaw_deg', 0.))
        voxel_path = path.parent / 'voxel_map.npz'
        self.read_floor_support_options(voxel_path)
        if document.get('schema_version') == self.schema_version and voxel_path.exists():
            with np.load(voxel_path, allow_pickle=False) as stored:
                self.voxels = np.asarray(stored['points'], dtype=np.float32)
                self.base_voxels = (np.asarray(stored['raw_points'], dtype=np.float32)
                                    if 'raw_points' in stored else self.voxels.copy())
                self.source_points = (np.asarray(stored['source_points'], dtype=np.float32)
                                      if 'source_points' in stored else self.base_voxels.copy())
        else:
            # Import legacy map/editor YAML that points at a cloud file, including
            # Mujoco editor annotations. This lets users add semantic stairs
            # without first converting the source file by hand.
            source_path = find_cloud_reference(document, path)
            if source_path is None:
                raise ValueError('YAMLが参照する点群が見つからず、voxel_map.npzもありません: ' + str(path))
            self.source_points = read_point_cloud(source_path)
            if not len(self.source_points):
                raise ValueError('元の点群に有効なXYZ点がありません')
            self.voxels = voxelize(self.source_points, self.voxel_size,
                                   self.voxel_yaw_deg)
            self.base_voxels = self.voxels.copy()
        self.frame_id = str(document.get('frame_id', 'odom'))
        self.voxel_size = float(document.get('voxel_size', .2))
        self.floors = deepcopy(document.get('floors', []))
        if not self.floors:
            self.floors = [{'id': f'floor_{i+1}', 'elevation': float(z),
                            'height_tolerance': max(.20, self.voxel_size*1.5)}
                           for i,z in enumerate(detect_floor_heights(self.voxels, self.voxel_size))]
        else:
            for floor in self.floors:
                floor.setdefault('height_tolerance', max(.20, self.voxel_size*1.5))
        floors_by_height = sorted(self.floors, key=lambda f: float(f['elevation']))
        self.stairs = []
        for index, source_stair in enumerate(document.get('stairs', [])):
            stair = deepcopy(source_stair)
            if 'lower_portal' not in stair or 'upper_portal' not in stair:
                lower = np.asarray(stair.get('lower_landing', []), dtype=float)
                upper = np.asarray(stair.get('upper_landing', []), dtype=float)
                if lower.shape != (3,) or upper.shape != (3,):
                    continue
                direction = upper[:2] - lower[:2]
                direction /= max(float(np.linalg.norm(direction)), 1e-9)
                stair.update(lower_portal=(lower - np.r_[direction*.5, 0.]).tolist(),
                             upper_portal=(upper + np.r_[direction*.5, 0.]).tolist(),
                             lower_landing=lower.tolist(), upper_landing=upper.tolist(),
                             centerline=[lower.tolist(), upper.tolist()],
                             annotation_type='stair_region')
                width = float(stair.get('width', stair.get('region', {}).get('width', 1.)))
                stair['width'] = width
                stair.setdefault('region', {'lower_edge_center': lower.tolist(),
                                             'upper_edge_center': upper.tolist(),
                                             'width': width})
                if floors_by_height:
                    stair.setdefault('lower_floor', min(floors_by_height,
                        key=lambda f: abs(float(f['elevation'])-lower[2]))['id'])
                    stair.setdefault('upper_floor', min(floors_by_height,
                        key=lambda f: abs(float(f['elevation'])-upper[2]))['id'])
            self.stairs.append(stair)
        self.landings = deepcopy(document.get('landings', []))
        for landing in self.landings:
            if 'floor' not in landing and landing.get('vertices') and floors_by_height:
                z=float(np.median(np.asarray(landing['vertices'],dtype=float)[:,2]))
                landing['floor']=min(floors_by_height,
                                     key=lambda f:abs(float(f['elevation'])-z))['id']
        self.portals = deepcopy(document.get('portals', []))
        self.keepout_zones = deepcopy(document.get('keepout_zones', []))
        footprint = document.get('robot_footprint', {})
        self.robot_footprint_enabled = bool(footprint)
        self.robot_width = float(footprint.get('width', .50))
        self.robot_length = float(footprint.get('length', .50))
        self.safety_margin = float(footprint.get('safety_margin', .05))
        self.static_wall_keepout_radius = float(
            document.get('static_wall_keepout_radius', 0.))
        editor = document.get('editor_settings', {})
        self.voxel_yaw_deg = float(editor.get('voxel_yaw_deg', 0.))
        cleanup = editor.get('cleanup', {})
        self.cleanup_radius = int(cleanup.get('radius_voxels', 1))
        self.cleanup_min_neighbors = int(cleanup.get('minimum_neighbors', 0))
        self.clip_axes = {
            axis: {'enabled': False, 'threshold': 0., 'hide_above': True}
            for axis in ('x', 'y', 'z')}
        for axis, setting in editor.get('clipping', {}).items():
            if axis in self.clip_axes:
                self.set_clip(axis, setting.get('enabled', False),
                              setting.get('threshold', 0.), setting.get('hide_above', True))
        self._apply_cleanup()
        self.history = []
        self.source_path = find_cloud_reference(document, path)
        return len(self.voxels)

    def set_voxel_yaw(self, yaw_deg):
        yaw_deg = float(yaw_deg)
        if not math.isfinite(yaw_deg) or not -180. <= yaw_deg <= 180.:
            raise ValueError('voxel yaw must be between -180 and 180 degrees')
        self.voxel_yaw_deg = yaw_deg
        self.base_voxels = voxelize(self.source_points, self.voxel_size,
                                    self.voxel_yaw_deg)
        self._apply_cleanup()

    def _apply_cleanup(self):
        if self.cleanup_min_neighbors <= 0 or not len(self.base_voxels):
            self.voxels = self.base_voxels.copy()
            return
        try:
            from scipy.spatial import cKDTree
        except ImportError as error:
            raise RuntimeError('outlier cleanup requires python3-scipy') from error
        radius = (self.cleanup_radius + .01) * self.voxel_size
        grid_points = _rotate_xy(self.base_voxels, -self.voxel_yaw_deg)
        counts = cKDTree(grid_points).query_ball_point(
            grid_points, radius, p=np.inf, return_length=True) - 1
        self.voxels = self.base_voxels[counts >= self.cleanup_min_neighbors].copy()

    def set_cleanup(self, radius_voxels, minimum_neighbors):
        self.cleanup_radius = max(1, int(radius_voxels))
        self.cleanup_min_neighbors = max(0, int(minimum_neighbors))
        before = len(self.base_voxels)
        self._apply_cleanup()
        return before - len(self.voxels)

    def set_clip(self, axis, enabled, threshold, hide_above=True):
        if axis not in self.clip_axes:
            raise ValueError(f'unknown clip axis: {axis}')
        self.clip_axes[axis] = {'enabled': bool(enabled), 'threshold': float(threshold),
                                'hide_above': bool(hide_above)}

    def visible_voxels(self):
        points = self.voxels
        if not len(points):
            return points
        mask = np.ones(len(points), dtype=bool)
        for index, axis in enumerate(('x', 'y', 'z')):
            setting = self.clip_axes[axis]
            if not setting['enabled']:
                continue
            if setting['hide_above']:
                mask &= points[:, index] < setting['threshold']
            else:
                mask &= points[:, index] > setting['threshold']
        return points[mask]

    def auto_detect_floors(self, include_landings=None):
        if include_landings is not None:
            self.landing_aware_floors = bool(include_landings)
        heights = detect_floor_heights(self.voxels, self.voxel_size)
        candidates = [(z, f'floor_{i + 1}') for i, z in enumerate(heights)]
        if self.landing_aware_floors:
            for z in detect_landing_heights(self.voxels, self.voxel_size, heights,
                                            self.voxel_yaw_deg):
                lower_index = max(i for i, floor_z in enumerate(heights) if floor_z < z)
                candidates.append((z, f'floor_{lower_index + 1}.5'))
        previous = list(self.floors)
        referenced = {item[key] for collection, keys in (
            (self.stairs, ('lower_floor', 'upper_floor')),
            (self.landings, ('floor',)), (self.portals, ('floor',)),
            (self.keepout_zones, ('floor',)))
            for item in collection for key in keys if key in item}
        used = set()
        floors = []
        for z, suggested_id in sorted(candidates):
            match = min((floor for floor in previous if floor['id'] not in used),
                        key=lambda floor: abs(float(floor['elevation']) - z), default=None)
            if match and abs(float(match['elevation']) - z) <= max(.35, self.voxel_size * 1.75):
                floor_id = match['id']
                used.add(floor_id)
            else:
                floor_id = suggested_id
                if floor_id in used or any(f['id'] == floor_id for f in previous if f['id'] in referenced):
                    floor_id += '_detected'
            used.add(floor_id)
            floors.append({'id': floor_id, 'elevation': round(float(z), 4),
                           'height_tolerance': max(.20, self.voxel_size * 1.5)})
        floors.extend(deepcopy(floor) for floor in previous
                      if floor['id'] in referenced and floor['id'] not in used)
        self.floors = sorted(floors, key=lambda floor: floor['elevation'])
        return self.floors

    def add_floor(self, floor_id, elevation, tolerance=.25):
        if any(f['id'] == floor_id for f in self.floors):
            raise ValueError(f'duplicate floor id: {floor_id}')
        self.floors.append({'id': floor_id, 'elevation': float(elevation),
                            'height_tolerance': float(tolerance)})
        self.floors.sort(key=lambda value: value['elevation'])

    def add_stair(self, stair_id, lower_floor, upper_floor, points, width=1.,
                  bidirectional=True, ascent_speed=.30, descent_speed=.15,
                  floor_keepout_lower_inset=0., floor_keepout_upper_inset=0.):
        if len(points) != 4:
            raise ValueError('a stair requires lower portal, lower landing, upper landing, upper portal')
        self._validate_stair_insets(points[1], points[2],
                                    floor_keepout_lower_inset,
                                    floor_keepout_upper_inset)
        item = {'id': stair_id, 'lower_floor': lower_floor, 'upper_floor': upper_floor,
                'annotation_type': 'stair_region',
                'floor_keepout_lower_inset': float(floor_keepout_lower_inset),
                'floor_keepout_upper_inset': float(floor_keepout_upper_inset),
                'lower_portal': list(map(float, points[0])),
                'lower_landing': list(map(float, points[1])),
                'upper_landing': list(map(float, points[2])),
                'upper_portal': list(map(float, points[3])),
                'centerline': [list(map(float, points[1])), list(map(float, points[2]))],
                'region': {'lower_edge_center': list(map(float, points[1])),
                           'upper_edge_center': list(map(float, points[2])),
                           'width': float(width)},
                'width': float(width), 'bidirectional': bool(bidirectional),
                'ascent_speed': float(ascent_speed), 'descent_speed': float(descent_speed)}
        self.stairs.append(item)
        self.history.append(('stairs', item))
        return item

    @staticmethod
    def _validate_stair_insets(lower, upper, lower_inset, upper_inset):
        lower_inset, upper_inset = float(lower_inset), float(upper_inset)
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        length = float(np.linalg.norm(upper[:2] - lower[:2]))
        if (not math.isfinite(length) or length <= 0. or
                not all(math.isfinite(value) and value >= 0.
                        for value in (lower_inset, upper_inset)) or
                lower_inset + upper_inset >= length):
            raise ValueError('階段の平坦部余白は0以上で、合計を階段の水平長より短くしてください')

    def set_stair_floor_keepout(self, stair_id, lower_inset, upper_inset):
        stair = next((item for item in self.stairs if item['id'] == stair_id), None)
        if stair is None:
            raise ValueError(f'階段が見つかりません: {stair_id}')
        region = stair.get('region', {})
        self._validate_stair_insets(
            region.get('lower_edge_center', stair['lower_landing']),
            region.get('upper_edge_center', stair['upper_landing']),
            lower_inset, upper_inset)
        stair['floor_keepout_lower_inset'] = float(lower_inset)
        stair['floor_keepout_upper_inset'] = float(upper_inset)

    def set_static_wall_keepout_radius(self, radius):
        radius = float(radius)
        if not math.isfinite(radius) or not 0. <= radius <= 2.:
            raise ValueError('壁の回避距離は0～2 mで指定してください')
        self.static_wall_keepout_radius = radius

    def add_landing(self, landing_id, floor_id, vertices):
        if len(vertices) < 3:
            raise ValueError('a landing polygon requires at least three points')
        item = {'id': landing_id, 'floor': floor_id,
                'vertices': [list(map(float, point)) for point in vertices]}
        self.landings.append(item)
        self.history.append(('landings', item))
        return item

    def add_portal(self, portal_id, floor_id, position, stair_id='', side=''):
        item = {'id': portal_id, 'floor': floor_id,
                'position': list(map(float, position))}
        if stair_id:
            item.update({'stair': stair_id, 'side': side})
        self.portals.append(item)
        self.history.append(('portals', item))
        return item

    def set_robot_footprint(self, width, length, safety_margin):
        if width <= 0. or length <= 0. or safety_margin < 0.:
            raise ValueError('robot footprint dimensions must be positive')
        self.robot_footprint_enabled = True
        self.robot_width = float(width)
        self.robot_length = float(length)
        self.safety_margin = float(safety_margin)

    def add_keepout(self, zone_id, floor_id, vertices):
        if len(vertices) < 3:
            raise ValueError('a keepout polygon requires at least three points')
        item = {'id': zone_id, 'floor': floor_id,
                'vertices': [list(map(float, point)) for point in vertices]}
        self.keepout_zones.append(item)
        self.history.append(('keepout_zones', item))
        return item

    def undo_annotation(self):
        if not self.history:
            return False
        collection, item = self.history.pop()
        getattr(self, collection).remove(item)
        return True

    def remove_annotation(self, collection, item_id):
        if collection not in ('stairs', 'landings', 'portals', 'keepout_zones'):
            raise ValueError('unknown annotation collection')
        values = getattr(self, collection)
        before = len(values)
        values[:] = [item for item in values if item['id'] != item_id]
        self.history[:] = [entry for entry in self.history if entry[1].get('id') != item_id]
        return len(values) != before

    def bounds(self):
        if not len(self.voxels):
            return None
        low, high = self.voxels.min(axis=0), self.voxels.max(axis=0)
        return {'x': [float(low[0]), float(high[0])],
                'y': [float(low[1]), float(high[1])],
                'z': [float(low[2]), float(high[2])]}

    def validate(self, robot_radius=None):
        errors, warnings = [], []
        errors.extend(stair_cloud_alignment_errors(self.voxels, self.stairs))
        floor_ids = {floor['id'] for floor in self.floors}
        all_ids = [item['id'] for item in self.floors + self.stairs +
                   self.landings + self.portals + self.keepout_zones]
        duplicate_ids = sorted({value for value in all_ids if all_ids.count(value) > 1})
        if duplicate_ids:
            errors.append('IDが重複しています: ' + ', '.join(duplicate_ids))
        stair_ids = set()
        if not self.floors:
            errors.append('floorが1つも設定されていません')
        for stair in self.stairs:
            try:
                region = stair.get('region', {})
                self._validate_stair_insets(
                    region.get('lower_edge_center', stair['lower_landing']),
                    region.get('upper_edge_center', stair['upper_landing']),
                    stair.get('floor_keepout_lower_inset', 0.),
                    stair.get('floor_keepout_upper_inset', 0.))
            except ValueError as error:
                errors.append(f'{stair["id"]}: {error}')
            if stair['id'] in stair_ids:
                errors.append(f'階段IDが重複しています: {stair["id"]}')
            stair_ids.add(stair['id'])
            if stair['lower_floor'] not in floor_ids or stair['upper_floor'] not in floor_ids:
                errors.append(f'{stair["id"]}: 接続floorが存在しません')
            if stair['lower_floor'] == stair['upper_floor']:
                errors.append(f'{stair["id"]}: 上下が同じfloorです')
            floor_by_id = {floor['id']: floor for floor in self.floors}
            if (stair['lower_floor'] in floor_by_id and stair['upper_floor'] in floor_by_id and
                    floor_by_id[stair['lower_floor']]['elevation'] >=
                    floor_by_id[stair['upper_floor']]['elevation']):
                errors.append(f'{stair["id"]}: 下側floorの標高が上側floor以上です')
            required_width = self.robot_width + 2. * self.safety_margin if self.robot_footprint_enabled else 0.
            if robot_radius is not None:
                required_width = max(required_width, 2. * float(robot_radius))
            if not math.isfinite(float(stair['width'])) or stair['width'] <= 0:
                errors.append(f'{stair["id"]}: 階段幅は正の有限値で指定してください')
            elif required_width > 0. and stair['width'] <= required_width:
                errors.append(f'{stair["id"]}: 幅がロボット横幅と安全余白'
                              f'({required_width:.2f} m)以下です')
            a, b = np.asarray(stair['lower_landing']), np.asarray(stair['upper_landing'])
            if np.linalg.norm(a - b) < .5:
                errors.append(f'{stair["id"]}: 中心線が短すぎます')
            if b[2] <= a[2]:
                errors.append(f'{stair["id"]}: 中心線が上昇していません')
        for landing in self.landings:
            if landing['floor'] not in floor_ids:
                errors.append(f'{landing["id"]}: floorが存在しません')
            elif landing.get('vertices'):
                floor_by_id = {floor['id']: floor for floor in self.floors}
                elevation = float(np.median(
                    [point[2] for point in landing['vertices']]))
                floor = floor_by_id[landing['floor']]
                tolerance = max(float(floor.get('height_tolerance', .25)), .35)
                if abs(elevation - float(floor['elevation'])) > tolerance:
                    warnings.append(
                        f'{landing["id"]}: 点群の高さ{elevation:.2f} mが'
                        f'{landing["floor"]}の高さ{float(floor["elevation"]):.2f} mから'
                        '離れています')
        for portal in self.portals:
            if portal['floor'] not in floor_ids:
                errors.append(f'{portal["id"]}: floorが存在しません')
            if portal.get('stair') and portal['stair'] not in stair_ids:
                errors.append(f'{portal["id"]}: 階段が存在しません')
        for zone in self.keepout_zones:
            if zone['floor'] not in floor_ids:
                errors.append(f'{zone["id"]}: floorが存在しません')
            if len(zone.get('vertices', [])) < 3:
                errors.append(f'{zone["id"]}: 侵入不可領域は3点以上必要です')
        if (not math.isfinite(self.static_wall_keepout_radius) or
                not 0. <= self.static_wall_keepout_radius <= 2.):
            errors.append('壁の回避距離は0～2 mで指定してください')
        if len(floor_ids) > 1:
            graph = {floor_id: set() for floor_id in floor_ids}
            for stair in self.stairs:
                a, b = stair['lower_floor'], stair['upper_floor']
                if a in graph and b in graph:
                    graph[a].add(b)
                    if stair.get('bidirectional', True):
                        graph[b].add(a)
            reached, pending = set(), [min(self.floors, key=lambda f: f['elevation'])['id']]
            while pending:
                current = pending.pop()
                if current in reached:
                    continue
                reached.add(current); pending.extend(graph[current] - reached)
            missing = floor_ids - reached
            if missing:
                warnings.append('最下階から到達できないfloor: ' + ', '.join(sorted(missing)))
        return errors, warnings

    def document(self):
        return {**deepcopy(self.scene_options), 'schema_version': self.schema_version, 'frame_id': self.frame_id,
                'voxel_size': self.voxel_size,
                'static_wall_keepout_radius': self.static_wall_keepout_radius,
                **({'robot_footprint': {'width': self.robot_width,
                                        'length': self.robot_length,
                                        'safety_margin': self.safety_margin}}
                   if self.robot_footprint_enabled else {}),
                'source_map': self.source_path.name if self.source_path else '',
                'source_map_path': str(self.source_path) if self.source_path else '',
                'bounds': self.bounds(), 'floors': self.floors, 'stairs': self.stairs,
                'landings': self.landings, 'portals': self.portals,
                'keepout_zones': self.keepout_zones,
                'editor_settings': {
                    'voxel_yaw_deg': self.voxel_yaw_deg,
                    'landing_aware_floors': self.landing_aware_floors,
                    'cleanup': {'radius_voxels': self.cleanup_radius,
                                'minimum_neighbors': self.cleanup_min_neighbors},
                    'clipping': deepcopy(self.clip_axes)}}

    def read_floor_support_options(self, voxel_path):
        self.floor_support_options = {}
        if Path(voxel_path).is_file():
            with np.load(voxel_path, allow_pickle=False) as data:
                if 'floor_support_smoothed' in data:
                    self.floor_support_options = {
                        'enabled': bool(data['floor_support_smoothed']),
                        'allow_inferred': bool(data['floor_support_allow_inferred'])
                        if 'floor_support_allow_inferred' in data else False,
                        'settings': json.loads(str(data['floor_support_settings']))
                        if 'floor_support_settings' in data else {}}

    def save(self, directory, *, smooth_floor=None, allow_inferred=None, strength=None):
        from .floor_support import observed_support, build_floor_support, support_fields
        from .mujoco.model import settings_from_metadata
        directory = Path(directory).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        errors, warnings = self.validate()
        if errors:
            raise ValueError('\n'.join(errors))
        document = self.document()
        enabled = self.floor_support_options.get('enabled', False) if smooth_floor is None else smooth_floor
        inferred = self.floor_support_options.get('allow_inferred', False) if allow_inferred is None else allow_inferred
        fields = dict(points=self.voxels, raw_points=self.base_voxels,
                      source_points=self.source_points, voxel_size=np.float32(self.voxel_size),
                      frame_id=self.frame_id)
        if enabled:
            previous = self.floor_support_options.get('settings') or document.get('mujoco_editor_settings')
            settings = settings_from_metadata(dict(document, mujoco_editor_settings=previous)) if previous else None
            # Prefer the same original cloud as the scene editor when available.
            # Legacy NPZ-only projects can still be smoothed from stored points.
            source = self.source_points
            if (self.source_path and self.source_path.is_file()
                    and self.source_path.suffix.lower() in CLOUD_FILE_SUFFIXES):
                source = read_point_cloud(self.source_path)
            alignment_errors = stair_cloud_alignment_errors(source, self.stairs)
            if alignment_errors:
                raise ValueError('床平滑化用の点群と意味地図が不一致です。\n' + '\n'.join(alignment_errors))
            support, settings = build_floor_support(source, self.voxels, document,
                                                    settings=settings, allow_inferred=inferred,
                                                    strength=strength)
            if not len(support):
                raise ValueError('NPZ床平滑化で支持点が得られません。床設定を見直すか平滑化を無効にしてください')
            fields.update(support_fields(support, settings, inferred))
            warnings.append(f'NPZ床平滑化: {len(support):,}点（元ボクセル・階段・壁は変更なし）')
        else:
            fields['floor_support_points'] = observed_support(self.voxels, self.floors)
            fields['floor_support_smoothed'] = np.bool_(False)
        # Legacy YAML can designate preview.pcd itself as the source. Keep an
        # independent copy before replacing the generated preview on save.
        if self.source_path == directory / 'preview.pcd' and self.source_path.is_file():
            source = directory / 'source_cloud.pcd'
            index = 1
            while source.exists():
                source = directory / f'source_cloud_{index}.pcd'
                index += 1
            shutil.copyfile(self.source_path, source)
            self.source_path = source
            document.update(source_map=source.name, source_map_path=str(source))
        with (directory / 'semantic_map.yaml').open('w') as output:
            yaml.safe_dump(document, output, allow_unicode=True, sort_keys=False)
        np.savez_compressed(directory / 'voxel_map.npz', **fields)
        write_xyz_pcd(directory / 'preview.pcd', self.voxels)
        self.read_floor_support_options(directory / 'voxel_map.npz')
        return directory, warnings
