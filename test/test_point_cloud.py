import struct

import numpy as np
import pytest

from mujoco_map_editor.model import SemanticMapModel
from mujoco_map_editor.point_cloud import read_point_cloud


@pytest.mark.parametrize('mode,endian', [
    ('ascii', None),
    ('binary_little_endian', '<'),
    ('binary_big_endian', '>'),
])
def test_ply_reads_xyz_in_property_order_and_ignores_faces(tmp_path, mode, endian):
    cloud = tmp_path / 'points.PLY'
    header = (
        f'ply\nformat {mode} 1.0\nelement vertex 2\n'
        'property uchar red\nproperty float z\nproperty double x\nproperty float y\n'
        'element face 1\nproperty list uchar int vertex_indices\nend_header\n'
    ).encode()
    rows = [(255, 3., 1., 2.), (127, float('nan'), 4., 5.)]
    if endian:
        vertices = b''.join(struct.pack(endian + 'Bfdf', *row) for row in rows)
        face = struct.pack(endian + 'Biii', 3, 0, 1, 0)
    else:
        vertices = b'255 3 1 2\n127 nan 4 5\n'
        face = b'3 0 1 0\n'
    cloud.write_bytes(header + vertices + face)
    np.testing.assert_array_equal(read_point_cloud(cloud), [[1., 2., 3.]])


@pytest.mark.parametrize('name,contents', [
    ('points.xyz', '# comment\n1 2 3 255\n'),
    ('points.csv', 'intensity,Z,X,Y\n255,3,1,2\n'),
    ('points.csv', '1,2,3,255\n'),
])
def test_text_cloud_loads_through_semantic_model(tmp_path, name, contents):
    cloud = tmp_path / name
    cloud.write_text(contents)
    model = SemanticMapModel()
    assert model.load_point_cloud(cloud) == (1, 1)
    np.testing.assert_array_equal(model.source_points, [[1., 2., 3.]])
