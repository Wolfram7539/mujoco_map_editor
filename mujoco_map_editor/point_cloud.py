"""Load XYZ positions from point-cloud files for both map editors."""
from itertools import islice
from pathlib import Path

import numpy as np


PCD_FILE_FILTER = 'Point clouds (*.pcd *.ply *.xyz *.csv);;All files (*)'
POINT_CLOUD_FILTER = 'Point clouds (*.pcd *.ply *.xyz *.csv *.npz);;All files (*)'
CLOUD_FILE_SUFFIXES = ('.pcd', '.ply', '.xyz', '.csv')


def find_cloud_reference(document, yaml_path, keys=('source_map_path', 'point_cloud', 'source_map', 'source'),
                         suffixes=None):
    """Resolve an existing cloud named by YAML; allow a relative reference after relocation."""
    # A legacy project may have been copied while its old absolute preview
    # reference still exists. Its own preview is authoritative, not the
    # generated preview in the previous project directory.
    if ('source_map' in keys and document.get('source_map') == 'preview.pcd'
            and Path(str(document.get('source_map_path', ''))).name == 'preview.pcd'):
        local_preview = Path(yaml_path).resolve().parent / 'preview.pcd'
        if local_preview.is_file() and (suffixes is None or '.pcd' in suffixes):
            return local_preview
    for key in keys:
        value = document.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        candidate = (Path(yaml_path).resolve().parent / Path(value).expanduser()).resolve()
        if candidate.is_file() and (suffixes is None or candidate.suffix.lower() in suffixes):
            return candidate
    return None

_XYZ = ('x', 'y', 'z')
_PLY_TYPES = {
    'char': 'i1', 'uchar': 'u1', 'short': 'i2', 'ushort': 'u2',
    'int': 'i4', 'uint': 'u4', 'float': 'f4', 'double': 'f8',
    'int8': 'i1', 'uint8': 'u1', 'int16': 'i2', 'uint16': 'u2',
    'int32': 'i4', 'uint32': 'u4', 'float32': 'f4', 'float64': 'f8',
}


def _read_ply(path):
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('Invalid PLY signature')
        mode, element, vertex_count = None, None, None
        fields = []
        for line in stream:
            tokens = line.decode('ascii').split()
            if not tokens or tokens[0] in ('comment', 'obj_info'):
                continue
            if tokens == ['end_header']:
                break
            if tokens[0] == 'format' and len(tokens) == 3 and tokens[2] == '1.0':
                mode = tokens[1]
            elif tokens[0] == 'element' and len(tokens) == 3:
                element, count = tokens[1], int(tokens[2])
                if count < 0:
                    raise ValueError('Invalid PLY element count')
                if element == 'vertex':
                    vertex_count = count
                elif count and vertex_count is None:
                    raise ValueError('PLY vertices must precede other nonempty elements')
            elif tokens[0] == 'property' and element == 'vertex':
                if len(tokens) != 3 or tokens[1] not in _PLY_TYPES:
                    raise ValueError('PLY vertex properties must be scalar numeric values')
                fields.append((tokens[2].lower(), _PLY_TYPES[tokens[1]]))
        else:
            raise ValueError('PLY end_header is missing')

        names = [name for name, _ in fields]
        if vertex_count is None or not set(_XYZ).issubset(names) or len(set(names)) != len(names):
            raise ValueError('PLY must contain unique vertex properties x, y and z')
        if mode not in ('ascii', 'binary_little_endian', 'binary_big_endian'):
            raise ValueError('Unsupported PLY format')
        if not vertex_count:
            return np.empty((0, 3))
        if mode == 'ascii':
            # Read only vertex rows. Mesh face records can follow the vertices.
            rows = islice(stream, vertex_count)
            array = np.loadtxt(rows, ndmin=2, comments=None)
            if array.shape != (vertex_count, len(names)):
                raise ValueError('PLY ASCII vertices do not match the header')
            return array[:, [names.index(axis) for axis in _XYZ]]
        endian = '<' if mode == 'binary_little_endian' else '>'
        dtype = np.dtype([(name, endian + kind) for name, kind in fields])
        size = vertex_count * dtype.itemsize
        if size > path.stat().st_size - stream.tell():
            raise ValueError('PLY binary vertices are truncated')
        array = np.fromfile(stream, dtype=dtype, count=vertex_count)
        if len(array) != vertex_count:
            raise ValueError('PLY binary vertices are truncated')
        return np.column_stack([array[axis] for axis in _XYZ])


def _read_text_cloud(path):
    delimiter = ',' if path.suffix.lower() == '.csv' else None
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            line = line.partition('#')[0].strip()
            if line:
                break
        else:
            return np.empty((0, 3))
        fields = [value.strip().lower() for value in line.split(delimiter)]
        if set(_XYZ).issubset(fields):
            columns = [fields.index(axis) for axis in _XYZ]
        else:
            columns = [0, 1, 2]
            stream.seek(0)
        return np.loadtxt(stream, delimiter=delimiter, usecols=columns, ndmin=2)


def read_point_cloud(path):
    """Return finite XYZ positions as an N×3 float64 array."""
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix == '.pcd':
        from .model import read_pcd

        return read_pcd(path)
    if suffix == '.ply':
        points = _read_ply(path)
    elif suffix in ('.xyz', '.csv'):
        points = _read_text_cloud(path)
    elif suffix == '.npz':
        with np.load(path, allow_pickle=False) as stored:
            key = next((name for name in ('source_points', 'raw_points', 'points')
                        if name in stored and stored[name].size), None)
            if key is None:
                raise ValueError('NPZにXYZ点群がありません')
            points = stored[key]
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('NPZの点群はNx3である必要があります')
    else:
        raise ValueError(f'Unsupported point-cloud extension {suffix!r}; use PCD, PLY, XYZ, CSV or NPZ')
    points = np.asarray(points, dtype=np.float64)
    return points[np.isfinite(points).all(axis=1)]
