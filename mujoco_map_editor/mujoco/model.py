"""Point-cloud reconstruction, independent of Qt and ROS."""
from dataclasses import dataclass, asdict
from pathlib import Path
from copy import deepcopy
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy import ndimage
import yaml
from scipy.spatial.transform import Rotation
from mujoco_map_editor.model import detect_floor_heights, stair_cloud_alignment_errors, normalize_map_defaults
from mujoco_map_editor.point_cloud import read_point_cloud, find_cloud_reference, CLOUD_FILE_SUFFIXES

MODES = ('steps', 'lidar_steps_ramp', 'lidar_only', 'ramp')
# Softer story colors keep the map readable in both the editor and MuJoCo.
PALETTE = ((.30, .62, .82), (.83, .56, .34), (.39, .70, .47), (.68, .48, .78))
WALL_NEUTRAL = np.array((.47, .49, .52))


def wall_tint(color):
    """Slightly mute floor colors on walls so surfaces are easy to distinguish."""
    color = np.asarray(color, dtype=float)
    return (color * .82 + WALL_NEUTRAL * .18).tolist()

@dataclass
class Settings:
    reconstruction_mode: str = 'architectural'
    floor_closing: int = 2
    floor_hole_area: float = 4.
    minimum_floor_area: float = .96
    wall_support_layers: int = 4
    wall_min_points: int = 2
    wall_height: float = 2.65
    cell_size: float = .20
    floor_band: float = .25
    floor_smoothing: float = 1.
    wall_smoothing: int = 0
    wall_alpha: float = .14
    yaw_degrees: float = 0.
    stair_mode: str = 'steps'
    stair_ramp_friction: float = 2.5
    stair_ramp_priority: int = 2
    stair_ramp_condim: int = 6
    step_height: float = .16
    thickness: float = .10
    stair_snap_grid: float = .20
    stair_cut_below: float = .50
    landing_clearance: float = 2.0
    floor_cut_margin: float = .10
    stair_connection_max: float = 1.5

    def validate(self):
        """再構成・階段・描画パラメータが許容範囲内か検証する。"""
        for key in ('stair_snap_grid', 'stair_cut_below', 'landing_clearance', 'floor_cut_margin', 'stair_connection_max'):
            if not 0 <= getattr(self, key) <= 10:
                raise ValueError(f'{key}: 0..10 mで指定してください')
        for key, value in asdict(self).items():
            if key not in ('stair_mode', 'reconstruction_mode') and not np.isfinite(value):
                raise ValueError(f'{key}: finite value required')
        if not .05 <= self.cell_size <= 2 or not 0 < self.floor_band <= 1:
            raise ValueError('cell_size must be 0.05..2; floor_band must be 0..1 m')
        if not 0 <= self.floor_smoothing <= 10 or not 0 <= self.wall_smoothing <= 5:
            raise ValueError('smoothing outside supported range')
        if int(self.wall_smoothing) != self.wall_smoothing:
            raise ValueError('wall_smoothing must be an integer')
        if not 0 <= self.wall_alpha <= 1 or not .02 <= self.step_height <= .5 or not .01 <= self.thickness <= 1:
            raise ValueError('invalid alpha, step height or thickness')
        if not .1 <= self.stair_ramp_friction <= 10:
            raise ValueError('stair_ramp_friction must be 0.1..10')
        if not 0 <= self.stair_ramp_priority <= 10 or int(self.stair_ramp_priority) != self.stair_ramp_priority:
            raise ValueError('stair_ramp_priority must be an integer in 0..10')
        if self.stair_ramp_condim not in (1, 3, 4, 6):
            raise ValueError('stair_ramp_condim must be 1, 3, 4 or 6')
        if self.reconstruction_mode not in ('architectural', 'voxels'):
            raise ValueError('unknown reconstruction mode')
        for key, low, high in (('floor_closing', 0, 5), ('wall_support_layers', 1, 10), ('wall_min_points', 1, 20)):
            value = getattr(self, key)
            if int(value) != value or not low <= value <= high:
                raise ValueError(f'invalid {key}')
        if not 0 <= self.floor_hole_area <= 20 or not 0 <= self.minimum_floor_area <= 20 or not .5 <= self.wall_height <= 10:
            raise ValueError('invalid reconstruction dimensions')
        if self.stair_mode not in MODES:

            raise ValueError('unknown stair mode')


def settings_from_metadata(metadata, **defaults):
    """New maps use physical steps; honor explicit and legacy scene settings."""
    metadata = normalize_map_defaults(deepcopy(metadata))
    defaults.setdefault('stair_mode', metadata['mujoco_default_stair_mode'])
    defaults.update(metadata.get('mujoco_editor_settings', {}))
    return Settings(**defaults)


def load_inputs(pcd_path, yaml_path=None, *, scene_options=None):
    """点群と意味地図YAMLを読み込み、注釈と設定を再構成用に整える。"""
    metadata = {}
    editor_export = False
    if yaml_path:
        metadata = yaml.safe_load(Path(yaml_path).read_text()) or {}
        if not isinstance(metadata, dict):
            raise ValueError('YAML root must be a mapping')
        normalize_map_defaults(metadata)
        editor_export = ('editor_version' in metadata
                         and 'mujoco_editor_settings' in metadata)
        # Accept the semantic_map_editor schema directly. Stair regions there
        # already carry the surveyed lower/upper landing centers and width;
        # adapt those fields to this package's MJCF reconstruction format.
        if metadata.get('schema_version') == 1 and not editor_export:
            converted=[]
            for stair in metadata.get('stairs', []):
                lower=np.asarray(stair.get('lower_landing', []),dtype=float)
                upper=np.asarray(stair.get('upper_landing', []),dtype=float)
                if lower.shape != (3,) or upper.shape != (3,):
                    continue
                width=float(stair.get('width',stair.get('region',{}).get('width',1.)))
                item = dict(stair, lower_landing=lower.tolist(), upper_landing=upper.tolist(),
                            width=width, id=stair.get('id', 'semantic_stair'),
                            annotation_source='semantic_map')
                item['lower_floor']=stair.get('lower_floor')
                item['upper_floor']=stair.get('upper_floor')
                converted.append(item)
            metadata['stairs']=converted
            metadata.setdefault('floors_source','semantic_map')
            metadata.setdefault('editor_version',1)
    normalize_map_defaults(metadata)
    if scene_options:
        # Restore simulation-only controls, never fitted geometry or floor/stair
        # definitions from an older scene. Semantic annotations remain authoritative.
        for key in ('mujoco_editor_settings', 'reconstruction',
                    'stair_generation_enabled', 'landing_generation_enabled'):
            if key in scene_options:
                metadata[key] = deepcopy(scene_options[key])
        previous = {str(stair['id']): stair for stair in scene_options.get('stairs', [])
                    if 'id' in stair}
        for stair in metadata.get('stairs', []):
            old = previous.get(str(stair.get('id')), {})
            for key in ('step_height', 'mode', 'ramp_friction'):
                if key in old:
                    stair[key] = deepcopy(old[key])
    if not pcd_path and yaml_path:
        keys = (('point_cloud', 'source_map', 'source_map_path', 'source') if editor_export
                else ('source_map_path', 'point_cloud', 'source_map', 'source'))
        pcd_path = find_cloud_reference(metadata, yaml_path, keys, CLOUD_FILE_SUFFIXES)
    if not pcd_path:
        raise ValueError('MuJoCo生成用のPCDを指定してください。NPZは使用しません。')
    pcd_path = Path(pcd_path).expanduser().resolve()
    if pcd_path.suffix.lower() not in CLOUD_FILE_SUFFIXES:
        raise ValueError('MuJoCo生成にはPCD・PLY・XYZ・CSVを指定してください。NPZは使用しません。')
    if not pcd_path.is_file():
        raise ValueError(f'MuJoCo生成用の点群が見つかりません: {pcd_path}')
    points = read_point_cloud(pcd_path)
    if not len(points):
        raise ValueError('Point cloud has no finite XYZ points')
    if metadata.get('schema_version') == 1 and not editor_export:
        errors = stair_cloud_alignment_errors(points, metadata.get('stairs', []))
        if errors:
            raise ValueError(f'PCD: {pcd_path}\n' + '\n'.join(errors))
    settings = settings_from_metadata(metadata)
    settings.validate()
    if not metadata.get('floors'):
        heights = detect_floor_heights(points, settings.cell_size)
        if not heights:
            heights = [float(np.percentile(points[:, 2], 5))]
        metadata['floors'] = [dict(id=f'floor_{i+1}', elevation=z) for i, z in enumerate(heights)]
        metadata['floors_source'] = 'pcd_auto'
    # Align both ends independently to the closest annotated floor as soon as
    # the YAML is loaded, so the corrected heights are visible and saved even
    # when stair geometry output is disabled.
    floor_heights = np.asarray([float(floor['elevation']) for floor in metadata['floors']])
    if len(floor_heights):
        for stair in metadata.get('stairs', []):
            if stair.get('pcd_fit', {}).get('result_geometry'):
                # Saved fitted endpoints must match the result snapshot so a
                # subsequent reconstruction can restore the original source.
                continue
            for endpoint in ('lower_landing', 'upper_landing'):
                point = stair.get(endpoint)
                if isinstance(point, list) and len(point) == 3 and np.isfinite(point).all():
                    point[2] = float(floor_heights[np.argmin(np.abs(floor_heights-point[2]))])
    metadata.setdefault('stairs', [])
    if 'mujoco_editor_settings' not in metadata:
        from .tuning import auto_tune
        try:
            settings, report = auto_tune(points, metadata, settings)
            metadata['auto_tuning_report'] = report
        except ValueError:
            # Tiny/sparse maps remain editable with explicit defaults.
            pass
    # Stair/landing annotations are authored in semantic_map_editor and kept
    # in YAML. PCD-only loading must not invent flight or landing geometry.
    return points, metadata, settings, str(Path(pcd_path).resolve())


def project_cloud_path(directory):
    """Find the PCD (or other original cloud file) referenced by semantic_map.yaml."""
    semantic = Path(directory).expanduser().resolve() / 'semantic_map.yaml'
    if not semantic.is_file():
        raise ValueError('semantic_map.yaml を先に保存してください')
    document = yaml.safe_load(semantic.read_text())
    if not isinstance(document, dict):
        raise ValueError('意味地図YAMLが不正です')
    return find_cloud_reference(document, semantic, suffixes=CLOUD_FILE_SUFFIXES)


def load_project_inputs(directory, pcd_path=None):
    """Reconstruct from semantic annotations and a cloud file, never from NPZ."""
    directory = Path(directory).expanduser().resolve()
    semantic = directory / 'semantic_map.yaml'
    if not semantic.is_file():
        raise ValueError('semantic_map.yaml を先に保存してください')
    previous = directory / 'mujoco' / 'editor.yaml'
    options = yaml.safe_load(previous.read_text()) if previous.is_file() else {}
    if not isinstance(options, dict):
        raise ValueError('既存のMuJoCo設定YAMLが不正です')
    return load_inputs(pcd_path or project_cloud_path(directory), semantic, scene_options=options)


def rectangles(mask):
    """Greedy exact cover: never bridge an unobserved cell."""
    remaining = mask.copy()
    for i, j in zip(*np.where(mask)):
        if not remaining[i, j]:
            continue
        b = j + 1
        while b < mask.shape[1] and remaining[i, b]:
            b += 1
        a = i + 1
        while a < mask.shape[0] and remaining[a, j:b].all():
            a += 1
        remaining[i:a, j:b] = False
        yield i, a, j, b


def reconstruct(points, metadata, settings, *, floors_only=False):
    """設定に応じて建物方式またはボクセル方式のシーン形状を生成する。"""
    settings.validate()
    from .stair_feedback import restore_stair_annotations, refine_stairs_from_points, _geometry
    restore_stair_annotations(metadata)
    from .annotation_geometry import snap_stairs
    snap_stairs(metadata, settings)
    refine_stairs_from_points(points, metadata, settings)
    # Stair and landing annotations always define floor openings/cutouts.
    # Stair meshes themselves remain opt-in in both reconstruction modes.
    if settings.reconstruction_mode == 'architectural':
        from .architecture import reconstruct_building
        geoms = reconstruct_building(points, metadata, settings, floors_only=floors_only)
    else:
        geoms = reconstruct_voxels(points, metadata, settings, floors_only=floors_only)
    for stair in metadata.get('stairs', []):
        if 'pcd_fit' in stair:
            stair['pcd_fit']['result_geometry'] = _geometry(stair)
    report = metadata.get('reconstruction_report')
    if isinstance(report, dict):
        report['geometry_count'] = len(geoms)
    return geoms


def reconstruct_voxels(points, metadata, settings, stairs_only=False, *, floors_only=False):
    """点群を格子化し、床・壁と必要に応じて階段形状を生成する。"""
    settings.validate()
    floors = sorted(metadata['floors'], key=lambda f: float(f['elevation']))
    if not floors:
        raise ValueError('少なくとも1つの床が必要です')
    heights = np.array([float(f['elevation']) for f in floors])
    if not np.isfinite(heights).all() or np.any(np.diff(heights) <= 0):
        raise ValueError('床高さは有限値で重複しない値にしてください')
    yaw = math.radians(settings.yaw_degrees)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    local = np.asarray(points, dtype=float) @ rotation
    cell = settings.cell_size
    origin = np.floor(local[:, :2].min(axis=0) / cell) * cell
    indices = np.floor((local[:, :2] - origin) / cell).astype(int)
    shape = tuple(indices.max(axis=0) + 1)
    if math.prod(shape) > 4_000_000:
        raise ValueError('グリッドが大きすぎます。セル寸法を増やすかPCDを切り出してください')
    grid_xy = np.moveaxis(np.indices(shape), 0, -1) * cell + origin + cell/2
    def landing_mask(vertices):
        """踊り場ポリゴン内にある格子セルを選ぶ。"""
        polygon = np.asarray(vertices, dtype=float)[:, :2] @ rotation[:2, :2]
        x, y = grid_xy[..., 0], grid_xy[..., 1]
        inside = np.zeros(shape, dtype=bool)
        x0, y0 = polygon[-1]
        for x1, y1 in polygon:
            crosses = ((y1 > y) != (y0 > y)) & (
                x < (x0-x1) * (y-y1) / (y0-y1 + 1e-12) + x1)
            inside ^= crosses
            x0, y0 = x1, y1
        return inside
    geoms = []
    def box(name, pos, size, color, floor, group=0, collision=True, angles=None,
            friction=None, priority=None, condim=None):
        """回転を反映した箱形状を生成結果へ追加する。"""
        world = np.asarray(pos) @ rotation.T
        geom = dict(name=name, pos=world.tolist(), size=list(size), rgba=list(color),
                    floor=floor, group=group, collision=collision,
                    euler=[0., 0., yaw] if angles is None else angles)
        if friction is not None:
            geom['friction'] = list(friction)
        if priority is not None:
            geom['priority'] = int(priority)
        if condim is not None:
            geom['condim'] = int(condim)
        geoms.append(geom)
    stair_regions = []
    generate_stair_shapes = not floors_only and (stairs_only or metadata.get('stair_generation_enabled', True))
    for n, stair in enumerate(metadata.get('stairs', [])):
        a, b = (np.asarray(stair[k], dtype=float) @ rotation for k in ('lower_landing', 'upper_landing'))
        width = float(stair['width'])
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite([*a, *b, width]).all():
            raise ValueError('invalid stair endpoints')
        delta = b - a
        length = np.linalg.norm(delta[:2])
        if length < .05 or delta[2] <= 0 or width <= 0:
            raise ValueError('階段は上昇する2端点と正の幅が必要です')
        direction = delta[:2] / length
        rel = local[:, :2] - a[:2]
        along = rel @ direction
        across = rel @ np.array([-direction[1], direction[0]])
        region = (along >= 0) & (along <= length) & (np.abs(across) <= width/2)
        # Only replace the stair envelope; retain overhead walls/ceilings.
        line_z = a[2] + np.clip(along/length, 0, 1)*delta[2]
        region &= (local[:, 2] >= a[2] - settings.floor_band) & (local[:, 2] <= line_z + max(settings.floor_band, float(stair.get('step_height', settings.step_height))))
        stair_regions.append(region)
        if not generate_stair_shapes:
            continue
        mode = stair.get('mode', settings.stair_mode)
        if mode not in MODES:
            raise ValueError(f'unknown stair mode: {mode}')
        fi = max(0, int(np.searchsorted(heights, a[2]+.01)-1))
        color = (*PALETTE[fi % len(PALETTE)], 1.)
        heading = math.atan2(direction[1], direction[0]) + yaw
        if mode != 'ramp':
            step_height = float(stair.get('step_height', stair.get('detection', {}).get('estimated_step_height', settings.step_height)))
            if not np.isfinite(step_height) or not .02 <= step_height <= .5:
                raise ValueError(f"{stair.get('id', n)}: step_height must be 0.02..0.5 m")
            count = max(1, int(math.ceil(delta[2]/step_height)))
            if count > 2000:
                raise ValueError('階段の段数が多すぎます')
            for k in range(count):
                center = a.copy()
                center[:2] += direction * length * (k+.5)/count
                # Model each tread as a solid riser block down to the previous
                # tread level. Thin plates leave unsupported gaps and can float
                # above the lower/upper floor when the scan misses a tread face.
                z0 = a[2] + delta[2]*k/count
                z1 = a[2] + delta[2]*(k+1)/count
                center[2] = (z0+z1-settings.thickness)/2
                box(f'stair_{n}_step_{k}', center,
                    [length/count/2, width/2, (z1-z0+settings.thickness)/2], color, fi,
                    collision=mode == 'steps', angles=[0., 0., heading])
        if mode in ('ramp', 'lidar_steps_ramp'):
            friction = float(stair.get('ramp_friction', settings.stair_ramp_friction))
            if not np.isfinite(friction) or not .1 <= friction <= 10:
                raise ValueError(f"{stair.get('id', n)}: ramp_friction must be 0.1..10")
            slope = math.atan2(delta[2], length)
            normal = np.array([-direction[0]*math.sin(slope), -direction[1]*math.sin(slope), math.cos(slope)])
            center = (a+b)/2 - normal*settings.thickness/2
            # Contact priority and dimensionality are configurable so the
            # generated surface can be combined with arbitrary robot models.
            box(f'stair_{n}_ramp', center, [np.linalg.norm(delta)/2, width/2, settings.thickness/2],
                (*color[:3], .25 if mode == 'lidar_steps_ramp' else 1.), fi,
                group=4 if mode == 'lidar_steps_ramp' else 0, angles=[0., -slope, heading],
                friction=[friction, .02, .01], priority=settings.stair_ramp_priority,
                condim=settings.stair_ramp_condim)
    if stairs_only:
        return geoms
    excluded = np.logical_or.reduce(stair_regions) if stair_regions else np.zeros(len(local), dtype=bool)
    for fi, floor in enumerate(floors):
        z = heights[fi]
        color = tuple(floor.get('color', PALETTE[fi % len(PALETTE)]))
        if len(color) != 3 or not np.isfinite(color).all() or np.any(np.array(color) < 0) or np.any(np.array(color) > 1):
            raise ValueError('floor color must be RGB in 0..1')
        near = (np.abs(local[:, 2]-z) <= settings.floor_band) & ~excluded
        counts = np.zeros(shape)
        sums = np.zeros(shape)
        np.add.at(counts, tuple(indices[near].T), 1)
        np.add.at(sums, tuple(indices[near].T), local[near, 2])
        mask = counts > 0
        floor_landings = [landing for landing in metadata.get('landings', [])
                          if landing.get('floor') == floor['id']]
        if floor_landings:
            retained = np.zeros(shape, dtype=bool)
            for landing in floor_landings:
                retained |= landing_mask(landing['vertices'])
            mask &= retained
        values = np.divide(sums, counts, out=np.full(shape, z), where=mask)
        sigma = settings.floor_smoothing
        if sigma > 0:
            weights = ndimage.gaussian_filter(mask.astype(float), sigma)
            filtered = ndimage.gaussian_filter(np.where(mask, values, 0), sigma)
            values = np.divide(filtered, weights, out=values.copy(), where=weights > 1e-9)
        # Quantize heights after smoothing so equal-height neighbours merge.
        quantized = np.round(values/.02)*.02
        for level in np.unique(quantized[mask]):
            from .annotation_geometry import floor_cut_mask
            top_counts = np.zeros(shape)
            raw_near = np.abs(local[:, 2]-level) < min(.08, settings.floor_band/2)
            np.add.at(top_counts, tuple(indices[raw_near].T), 1)
            from .annotation_geometry import stair_top_floor_support
            support = stair_top_floor_support(grid_xy @ rotation[:2, :2].T, level,
                                              floor['id'], metadata, settings, top_counts >= 2)
            removed = floor_cut_mask(grid_xy @ rotation[:2, :2].T, level,
                                     floor['id'], metadata, settings, (counts >= 2) | support)
            for i, a, j, b in rectangles(((mask & (quantized == level)) | support) & ~removed):
                xy = origin + np.array([(i+a)/2, (j+b)/2])*cell
                box(f'floor_{fi}_{len(geoms)}', [*xy, level-settings.thickness/2],
                    [(a-i)*cell/2, (b-j)*cell/2, settings.thickness/2], (*color, 1.), fi)
        if floors_only:
            continue
        ceiling = heights[fi+1]-settings.floor_band if fi+1 < len(heights) else local[:, 2].max()+.01
        wall = (local[:, 2] > z+settings.floor_band) & (local[:, 2] < ceiling) & ~excluded
        # Keep vertical occupancy (including openings); smooth XY in each Z slice.
        keys = np.c_[indices[wall], np.floor((local[wall, 2]-z)/cell).astype(int)]
        for layer in np.unique(keys[:, 2]):
            occupied = np.zeros(shape, dtype=bool)
            selected = keys[keys[:, 2] == layer]
            occupied[tuple(selected[:, :2].T)] = True
            if settings.wall_smoothing:
                occupied = ndimage.binary_closing(occupied, iterations=int(settings.wall_smoothing)) | occupied
            for i, a, j, b in rectangles(occupied):
                xy = origin + np.array([(i+a)/2, (j+b)/2])*cell
                low, high = max(z+settings.floor_band, z+layer*cell), min(ceiling, z+(layer+1)*cell)
                if high > low:
                    box(f'wall_{fi}_{len(geoms)}', [*xy, (low+high)/2], [(a-i)*cell/2, (b-j)*cell/2, (high-low)/2],
                        (*wall_tint(color), settings.wall_alpha), fi)
        if len(geoms) > 100000:
            raise ValueError('形状数が10万を超えました。セル寸法を増やしてください')
    if not geoms and not floors_only:
        raise ValueError('形状を生成できませんでした')
    return geoms


def mjcf(geoms):
    """生成形状をMuJoCoが読み込めるMJCF文字列に変換する。"""
    root = ET.Element('mujoco', model='point_cloud_environment')
    ET.SubElement(root, 'compiler', angle='radian', eulerseq='xyz')
    assets = ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'light', pos='0 0 10', directional='true', dir='0 0 -1')
    for g in geoms:
        attrs = {k: ' '.join(f'{v:.8g}' for v in g[k]) for k in ('pos', 'size', 'rgba')}
        if 'friction' in g:
            attrs['friction'] = ' '.join(f'{v:.8g}' for v in g['friction'])
        for key in ('priority', 'condim'):
            if key in g:
                attrs[key] = str(g[key])
        q = Rotation.from_euler('xyz', g['euler']).as_quat()
        attrs['quat'] = ' '.join(f'{v:.10g}' for v in [q[3], *q[:3]])
        kind = 'box'
        if 'vertices' in g:
            kind = 'mesh'
            attrs.pop('size')
            attrs['mesh'] = g['name'] + '_mesh'
            ET.SubElement(assets, 'mesh', name=attrs['mesh'],
                          vertex=' '.join(f'{v:.10g}' for v in np.asarray(g['vertices']).ravel()))
        ET.SubElement(world, 'geom', name=g['name'], type=kind, group=str(g['group']),
                      contype='1' if g['collision'] else '0', conaffinity='1' if g['collision'] else '0', **attrs)
    ET.indent(root)
    return ET.tostring(root, encoding='unicode')


def navigation_support(geoms, metadata):
    """Export actual collision support polygons in world coordinates."""
    floors = sorted(metadata['floors'], key=lambda f: float(f['elevation']))
    surfaces = []
    stair_surfaces = []
    for geom in geoms:
        if not geom['collision'] or not geom['name'].startswith(
                ('floor_', 'landing_', 'connection_', 'stair_')) or geom['name'].startswith('stair_guard_'):
            continue
        if 'vertices' in geom:
            top = np.asarray(geom['vertices'], float)[4:]
        else:
            x, y, z = geom['size']
            top = np.array([[-x, -y, z], [x, -y, z],
                            [x, y, z], [-x, y, z]])
        world = Rotation.from_euler('xyz', geom['euler']).apply(top) + geom['pos']
        if geom['name'].startswith('stair_'):
            stair_index = int(geom['name'].split('_')[1])
            stair_surfaces.append({'stair': metadata['stairs'][stair_index]['id'],
                                   'vertices': world.tolist()})
        else:
            surfaces.append({'floor': floors[geom['floor']]['id'],
                             'vertices': world.tolist()})
    return {'version': 1, 'surfaces': surfaces, 'stair_surfaces': stair_surfaces,
            'stairs': [s for s in metadata.get('stairs', [])
                       if any(g['stair'] == s['id'] for g in stair_surfaces)]}


def export(directory, geoms, metadata, settings, source):
    """シーンXML・include用XML・編集情報YAMLを指定先へ書き出す。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    document = dict(metadata, navigation_support=navigation_support(geoms, metadata), point_cloud=source, source_map=source, mujoco_editor_settings=asdict(settings), editor_version=1)
    (directory/'editor.yaml').write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False))
    (directory/'scene.xml').write_text(mjcf(geoms))
    # Root-level include carries assets as well as geometry for planar slabs.
    root = ET.Element('mujocoinclude')
    scene = ET.fromstring(mjcf(geoms))
    root.append(scene.find('asset'))
    world = ET.SubElement(root, 'worldbody')
    for element in scene.find('worldbody'):
        if element.tag == 'geom':
            world.append(element)
    ET.indent(root)
    (directory/'building.xml').write_text(ET.tostring(root, encoding='unicode'))
