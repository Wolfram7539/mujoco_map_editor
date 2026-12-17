from pathlib import Path
import struct

import numpy as np
import yaml

from mujoco_map_editor.model import (SemanticMapModel, detect_floor_heights,
                                            read_pcd, voxelize, _rotate_xy)


def write_ascii_pcd(path, points):
    rows = '\n'.join(' '.join(map(str, point)) for point in points)
    Path(path).write_text(
        '# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n'
        f'COUNT 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA ascii\n{rows}\n')


def write_binary_compressed_pcd(path, points):
    """Write valid LZF literal blocks using PCL's field-major payload layout."""
    points = np.asarray(points, dtype='<f4')
    intensity = np.arange(len(points), dtype=np.uint8)
    raw = b''.join([points[:, 0].tobytes(), points[:, 1].tobytes(),
                    points[:, 2].tobytes(), intensity.tobytes()])
    compressed = b''.join(bytes([len(chunk) - 1]) + chunk
                          for offset in range(0, len(raw), 32)
                          for chunk in [raw[offset:offset + 32]])
    header = (
        '# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\n'
        'SIZE 4 4 4 1\nTYPE F F F U\nCOUNT 1 1 1 1\n'
        f'WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\n'
        'DATA binary_compressed\n').encode()
    Path(path).write_bytes(
        header + struct.pack('<II', len(compressed), len(raw)) + compressed)


def test_read_binary_compressed_with_extra_field(tmp_path):
    expected = np.array([[1.25, -2., 3.5], [4., 5.25, -6.]], dtype=np.float32)
    path = tmp_path / 'pcl_binary_compressed.pcd'
    write_binary_compressed_pcd(path, expected)
    np.testing.assert_allclose(read_pcd(path), expected)


def test_cleanup_and_independent_axis_clipping():
    plane = np.array([(x, y, .1) for x in (.1, .3, .5)
                      for y in (.1, .3, .5)], dtype=np.float32)
    isolated = np.array([[4.1, 4.1, 2.1]], dtype=np.float32)
    model = SemanticMapModel(voxel_size=.2)
    model.base_voxels = np.vstack((plane, isolated))

    assert model.set_cleanup(1, 2) == 1
    np.testing.assert_allclose(model.voxels, plane)

    model.set_clip('x', True, .4, hide_above=True)
    assert np.all(model.visible_voxels()[:, 0] < .4)
    model.set_clip('x', True, .4, hide_above=False)
    assert np.all(model.visible_voxels()[:, 0] > .4)
    model.set_clip('y', True, .4, hide_above=True)
    visible = model.visible_voxels()
    assert np.all(visible[:, 0] > .4) and np.all(visible[:, 1] < .4)


def test_voxel_yaw_aligns_diagonal_grid_without_rotating_map_coordinates(tmp_path):
    t = np.arange(-1., 1., .025)
    points = np.column_stack((t, t, np.zeros_like(t)))
    source = tmp_path / 'diagonal.pcd'
    write_ascii_pcd(source, points)
    model = SemanticMapModel(voxel_size=.2)
    model.load_pcd(source)
    model.set_voxel_yaw(45.)
    aligned = _rotate_xy(model.voxels, -45.)
    assert len(np.unique(np.round(aligned[:, 1], 4))) == 1
    assert np.max(np.abs(model.voxels[:, 0] - model.voxels[:, 1])) < .15
    model.add_floor('floor_1', 0.)
    model.add_portal('portal_1', 'floor_1', (1., 1., 0.))
    directory, _ = model.save(tmp_path / 'map')
    loaded = SemanticMapModel()
    loaded.load_semantic(directory / 'semantic_map.yaml')
    assert loaded.voxel_yaw_deg == 45.
    np.testing.assert_allclose(loaded.voxels, model.voxels)
    assert loaded.portals[0]['position'] == [1., 1., 0.]
    loaded.set_voxel_yaw(0.)
    np.testing.assert_allclose(loaded.voxels, voxelize(points, .2))


def test_load_voxelize_detect_annotate_validate_and_save(tmp_path):
    xy = np.array([(x, y) for x in np.arange(-2, 2, .1) for y in np.arange(-1, 1, .1)])
    points = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in (0., 2.4, 4.8)])
    source = tmp_path / 'building.pcd'; write_ascii_pcd(source, points)
    np.testing.assert_allclose(read_pcd(source), points)
    voxels = voxelize(points, .2)
    floors = detect_floor_heights(voxels, .2)
    assert len(floors) == 3
    np.testing.assert_allclose(floors, [.1, 2.5, 4.9], atol=.11)

    model = SemanticMapModel(voxel_size=.2)
    source_count, voxel_count = model.load_pcd(source)
    assert source_count == len(points) and voxel_count < source_count
    model.auto_detect_floors()
    model.add_stair('stairs_1', 'floor_1', 'floor_2',
                    [(-1, 0, 0), (-1, 1, 0), (1, 1, 2.4), (1, 0, 2.4)], width=1.,
                    floor_keepout_lower_inset=.3,
                    floor_keepout_upper_inset=.4)
    assert model.stairs[0]['annotation_type'] == 'stair_region'
    assert model.stairs[0]['region']['width'] == 1.
    model.add_landing('landing_1', 'floor_1', [(-1, 0, 0), (0, 0, 0), (0, 1, 0)])
    model.add_portal('portal_1', 'floor_1', (-1, 0, 0), 'stairs_1', 'lower')
    model.set_robot_footprint(.42, .72, .09)
    model.set_static_wall_keepout_radius(.4)
    model.set_stair_floor_keepout('stairs_1', .25, .5)
    model.add_keepout('keepout_1', 'floor_1',
                      [(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0)])
    errors, _ = model.validate()
    assert not errors
    model.set_cleanup(2, 3)
    model.set_clip('z', True, 3., hide_above=True)
    destination, _ = model.save(tmp_path / 'semantic')
    document = yaml.safe_load((destination / 'semantic_map.yaml').read_text())
    assert document['stairs'][0]['lower_floor'] == 'floor_1'
    assert document['stairs'][0]['floor_keepout_lower_inset'] == .25
    assert document['stairs'][0]['floor_keepout_upper_inset'] == .5
    assert document['static_wall_keepout_radius'] == .4
    assert document['editor_settings']['cleanup']['radius_voxels'] == 2
    assert document['robot_footprint']['width'] == .42
    assert document['keepout_zones'][0]['id'] == 'keepout_1'
    assert document['editor_settings']['clipping']['z']['enabled'] is True
    assert (destination / 'voxel_map.npz').exists()
    with np.load(destination / 'voxel_map.npz', allow_pickle=False) as saved:
        support = saved['floor_support_points']
        assert support.ndim == 2 and support.shape[1] == 4
        assert set(np.unique(support[:, 3]).astype(int)) == {0, 1, 2}
    cleaned_count = len(model.voxels)
    assert len(read_pcd(destination / 'preview.pcd')) == cleaned_count
    reopened = SemanticMapModel()
    assert reopened.load_semantic(destination / 'semantic_map.yaml') == cleaned_count
    assert reopened.cleanup_radius == 2 and reopened.cleanup_min_neighbors == 3
    assert reopened.clip_axes['z'] == {
        'enabled': True, 'threshold': 3., 'hide_above': True}
    assert len(reopened.base_voxels) == voxel_count
    assert reopened.stairs[0]['id'] == 'stairs_1'
    assert reopened.robot_width == .42 and reopened.safety_margin == .09
    assert reopened.static_wall_keepout_radius == .4
    assert reopened.stairs[0]['floor_keepout_lower_inset'] == .25
    assert reopened.stairs[0]['floor_keepout_upper_inset'] == .5
    assert reopened.keepout_zones[0]['floor'] == 'floor_1'
    assert reopened.remove_annotation('stairs', 'stairs_1')
    assert not reopened.stairs


def test_floor_keepout_insets_reject_overlap_and_keep_previous_values():
    model = SemanticMapModel()
    model.add_floor('lower', 0.)
    model.add_floor('upper', 2.4)
    model.add_stair('stair', 'lower', 'upper',
                    [(-1, 0, 0), (0, 0, 0), (2, 0, 2.4), (3, 0, 2.4)],
                    floor_keepout_lower_inset=.3)
    with np.testing.assert_raises(ValueError):
        model.set_stair_floor_keepout('stair', 1.5, .5)
    assert model.stairs[0]['floor_keepout_lower_inset'] == .3
    with np.testing.assert_raises(ValueError):
        model.set_static_wall_keepout_radius(2.1)


def test_landing_aware_detection_assigns_half_floors_and_preserves_stair_references(tmp_path):
    xy = np.array([(x, y) for x in np.arange(20) for y in np.arange(20)])
    landing_xy = np.array([(x, y) for x in range(6, 14) for y in range(6, 14)])
    pieces = [np.column_stack((xy, np.full(len(xy), z)))
              for z in (.1, 2.5, 4.9)]
    pieces += [np.column_stack((landing_xy, np.full(len(landing_xy), z)))
               for z in (1.3, 3.7)]
    # Narrow step treads must not become separate floor candidates.
    treads = np.array([(x, y) for x in range(7, 13) for y in range(2)])
    pieces += [np.column_stack((treads, np.full(len(treads), z)))
               for z in (.7, 1.9, 3.1, 4.3)]
    model = SemanticMapModel(voxel_size=.2)
    model.voxels = np.vstack(pieces).astype(np.float32) * np.array([.2, .2, 1.])
    model.voxels[:, :2] += .1
    no_landing = SemanticMapModel(voxel_size=.2)
    no_landing.voxels = np.vstack(pieces[:3] + pieces[5:]).astype(np.float32) * np.array([.2, .2, 1.])
    no_landing.voxels[:, :2] += .1
    assert [f['id'] for f in no_landing.auto_detect_floors(True)] == [
        'floor_1', 'floor_2', 'floor_3']
    assert [f['id'] for f in model.auto_detect_floors()] == [
        'floor_1', 'floor_2', 'floor_3']
    model.add_floor('existing_landing', 1.3)
    model.add_stair('stair_1', 'floor_1', 'existing_landing',
                    [(0., 0., .1), (1., 0., .1), (2., 0., 1.3), (3., 0., 1.3)])
    assert [f['id'] for f in model.auto_detect_floors(include_landings=True)] == [
        'floor_1', 'existing_landing', 'floor_2', 'floor_2.5', 'floor_3']
    assert model.stairs[0]['upper_floor'] == 'existing_landing'
    errors, _ = model.validate()
    assert not errors
    model.save(tmp_path / 'map')
    reopened = SemanticMapModel()
    reopened.load_semantic(tmp_path / 'map' / 'semantic_map.yaml')
    assert reopened.landing_aware_floors is True
    assert [f['id'] for f in reopened.floors] == [
        'floor_1', 'existing_landing', 'floor_2', 'floor_2.5', 'floor_3']
    rotated = SemanticMapModel(voxel_size=.2, voxel_yaw_deg=45.)
    rotated.voxels = _rotate_xy(model.voxels, 45.)
    assert [f['id'] for f in rotated.auto_detect_floors(include_landings=True)] == [
        'floor_1', 'floor_1.5', 'floor_2', 'floor_2.5', 'floor_3']


def test_validation_rejects_too_narrow_stair():
    model = SemanticMapModel()
    model.add_floor('one', 0.)
    model.add_floor('two', 2.4)
    model.add_stair('narrow', 'one', 'two',
                    [(0, 0, 0), (0, 1, 0), (2, 1, 2.4), (2, 0, 2.4)], width=.5)
    errors, _ = model.validate(robot_radius=.34)
    assert any('ロボット横幅' in error for error in errors)
