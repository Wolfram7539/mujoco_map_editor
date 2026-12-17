"""MuJoCo uses the semantic annotations and cloud file, not the voxel NPZ."""
from pathlib import Path
import shutil

import numpy as np
import pytest
import yaml

from mujoco_map_editor.model import SemanticMapModel, write_xyz_pcd
from mujoco_map_editor.mujoco.model import load_project_inputs, load_inputs, reconstruct, export
from mujoco_map_editor.mujoco.editor import main


def make_project(tmp_path):
    xy = np.array([(x, y) for x in np.arange(-2, 2, .1)
                   for y in np.arange(-2, 2, .1)])
    points = np.column_stack((xy, np.zeros(len(xy))))
    source = tmp_path / 'project' / 'source.pcd'
    source.parent.mkdir()
    write_xyz_pcd(source, points)
    model = SemanticMapModel()
    model.load_point_cloud(source)
    model.add_floor('floor_1', 0.)
    project, _ = model.save(source.parent)
    return project, model


def test_semantic_only_save_and_pcd_scene(tmp_path):
    project, model = make_project(tmp_path)
    assert {p.name for p in project.iterdir()} == {
        'source.pcd', 'semantic_map.yaml', 'voxel_map.npz', 'preview.pcd'}
    snapshot = {p.name: p.read_bytes() for p in project.iterdir()}
    points, metadata, settings, source = load_project_inputs(project)
    np.testing.assert_array_equal(points, model.source_points)
    assert metadata['floors'][0]['id'] == 'floor_1'
    assert Path(source) == project / 'source.pcd'

    # The NPZ is neither read nor required by the scene generator.
    (project / 'voxel_map.npz').unlink()
    main(['--project', str(project), '--headless', '--cell-size', '0.2'])
    scene_dir = project / 'mujoco'
    assert {p.name for p in scene_dir.iterdir()} == {'scene.xml', 'building.xml', 'editor.yaml'}
    for name, old in snapshot.items():
        if name != 'voxel_map.npz':
            assert (project / name).read_bytes() == old
    scene = yaml.safe_load((scene_dir / 'editor.yaml').read_text())
    assert scene['point_cloud'] == '../source.pcd'
    assert scene['navigation_support']['version'] == 1

    moved = tmp_path / 'moved'
    shutil.move(project, moved)
    restored, _, config, _ = load_inputs(None, moved / 'mujoco' / 'editor.yaml')
    np.testing.assert_array_equal(restored, points)
    assert config.cell_size == .2
    restored, _, config, source = load_project_inputs(moved)
    np.testing.assert_array_equal(restored, points)
    assert config.cell_size == .2
    assert Path(source) == moved / 'source.pcd'


def test_reopening_scene_uses_current_semantic_annotations(tmp_path):
    project, model = make_project(tmp_path)
    points, metadata, settings, _ = load_project_inputs(project)
    metadata['floors'][0]['elevation'] = .1  # simulation-only adjustment
    export(project / 'mujoco', reconstruct(points, metadata, settings),
           metadata, settings, '../source.pcd')
    model.floors[0]['elevation'] = .02
    model.save(project)
    _, current, _, _ = load_project_inputs(project)
    assert current['floors'][0]['elevation'] == .02
    assert yaml.safe_load((project/'mujoco/editor.yaml').read_text())['floors'][0]['elevation'] == .1


def test_missing_pcd_never_falls_back_to_npz(tmp_path):
    project, model = make_project(tmp_path)
    (project / 'source.pcd').unlink()
    assert (project / 'voxel_map.npz').is_file()
    with pytest.raises(ValueError, match='PCD'):
        load_project_inputs(project)
    with pytest.raises(ValueError, match='NPZ'):
        load_project_inputs(project, project / 'voxel_map.npz')
    replacement = tmp_path / 'replacement.pcd'
    write_xyz_pcd(replacement, model.source_points)
    main(['--project', str(project), '--pcd', str(replacement), '--headless'])
    metadata = yaml.safe_load((project/'mujoco/editor.yaml').read_text())
    assert metadata['point_cloud'] == str(replacement)


def test_old_absolute_reference_with_relative_pcd(tmp_path):
    project, model = make_project(tmp_path)
    semantic = project / 'semantic_map.yaml'
    doc = yaml.safe_load(semantic.read_text())
    doc['source_map_path'] = str(tmp_path / 'missing' / 'source.pcd')
    semantic.write_text(yaml.safe_dump(doc))
    points, _, _, source = load_project_inputs(project)
    assert Path(source) == project / 'source.pcd'
    np.testing.assert_array_equal(points, model.source_points)
    model.load_semantic(semantic)
    model.save(project)
    assert yaml.safe_load(semantic.read_text())['source_map_path'] == str(project / 'source.pcd')


def test_switching_cloud_resets_world_annotations_and_same_cloud_keeps_them(tmp_path):
    project, model = make_project(tmp_path)
    model.add_floor('upper', 1.)
    model.add_stair('flight', 'floor_1', 'upper',
                    [(-1., 0., 0.), (0., 0., 0.), (1., 0., 1.), (2., 0., 1.)])
    model.add_portal('entry', 'floor_1', [-1., 0., 0.])
    model.set_robot_footprint(.4, .7, .08)
    model.load_point_cloud(project / 'source.pcd')
    assert len(model.stairs) == 1 and model.robot_footprint_enabled
    new_cloud = tmp_path / 'other.pcd'
    write_xyz_pcd(new_cloud, model.source_points + [30., 20., 0.])
    model.load_point_cloud(new_cloud)
    assert not (model.floors or model.stairs or model.landings or model.portals
                or model.keepout_zones or model.history)
    assert not model.robot_footprint_enabled


def test_wrong_cloud_rejected_before_semantic_save_and_scene_generation(tmp_path):
    project, model = make_project(tmp_path)
    model.add_floor('upper', 1.)
    model.add_stair('flight', 'floor_1', 'upper',
                    [(20., 0., 0.), (21., 0., 0.), (23., 0., 1.), (24., 0., 1.)])
    with pytest.raises(ValueError, match='flight: 階段全体が点群範囲外'):
        model.save(project)
    # Reproduce a legacy save made before validation existed.
    (project / 'semantic_map.yaml').write_text(yaml.safe_dump(model.document()))
    with pytest.raises(ValueError, match='flight: 階段全体が点群範囲外'):
        load_project_inputs(project)


def test_relocated_legacy_preview_does_not_use_old_project_or_overwrite_source(tmp_path):
    project, model = make_project(tmp_path)
    semantic = project / 'semantic_map.yaml'
    doc = yaml.safe_load(semantic.read_text())
    doc.update(source_map='preview.pcd', source_map_path=str(project / 'preview.pcd'))
    semantic.write_text(yaml.safe_dump(doc))
    moved = tmp_path / 'copied'
    shutil.copytree(project, moved)
    actual = (moved / 'preview.pcd').read_bytes()
    write_xyz_pcd(project / 'preview.pcd', model.voxels + [100., 0., 0.])
    _, _, _, source = load_project_inputs(moved)
    assert Path(source) == moved / 'preview.pcd'
    model.load_semantic(moved / 'semantic_map.yaml')
    assert model.source_path == moved / 'preview.pcd'
    model.save(moved)
    assert model.source_path == moved / 'source_cloud.pcd'
    assert model.source_path.read_bytes() == actual
    assert Path(load_project_inputs(moved)[3]) == model.source_path


def test_generic_project_without_robot_footprint_uses_physical_steps(tmp_path):
    project, model = make_project(tmp_path)
    model.add_floor('upper', 1.)
    model.add_stair('flight', 'floor_1', 'upper',
                    [(-1., 0., 0.), (0., 0., 0.), (1., 0., 1.), (1.5, 0., 1.)],
                    width=.3)
    model.save(project, smooth_floor=True)
    semantic = yaml.safe_load((project / 'semantic_map.yaml').read_text())
    assert 'robot_footprint' not in semantic
    points, metadata, settings, _ = load_project_inputs(project)
    assert settings.stair_mode == 'steps'
    from mujoco_map_editor.mujoco.model import Settings, settings_from_metadata
    assert Settings().stair_mode == 'steps'
    assert settings_from_metadata(dict(semantic, mujoco_editor_settings={'floor_smoothing': 2.})).stair_mode == 'steps'
    geoms = reconstruct(points, metadata, settings)
    assert any(g['name'].startswith('stair_0_step_') and g['collision'] for g in geoms)
    assert not any('_ramp' in g['name'] for g in geoms)
    model.load_semantic(project / 'semantic_map.yaml')
    assert not model.robot_footprint_enabled
    model.set_robot_footprint(.4, .7, .08)
    assert model.validate()[0]  # the simulated stair is too narrow for this robot


def test_legacy_footprint_and_stair_defaults_are_preserved(tmp_path):
    project, model = make_project(tmp_path)
    model.set_robot_footprint(.42, .72, .09)
    document = model.document()
    document.pop('mujoco_default_stair_mode')
    yaml_path = project / 'semantic_map.yaml'
    yaml_path.write_text(yaml.safe_dump(document))
    model.load_semantic(yaml_path)
    assert model.robot_footprint_enabled
    assert model.document()['robot_footprint'] == document['robot_footprint']
    _, _, config, _ = load_project_inputs(project)
    assert config.stair_mode == 'lidar_steps_ramp'
    model.save(project)
    assert yaml.safe_load(yaml_path.read_text())['robot_footprint'] == document['robot_footprint']


def test_legacy_map_without_footprint_gets_implicit_defaults_but_can_disable_them(tmp_path):
    project, model = make_project(tmp_path)
    document = model.document()
    document.pop('mujoco_default_stair_mode')
    yaml_path = project / 'semantic_map.yaml'
    yaml_path.write_text(yaml.safe_dump(document))
    _, metadata, settings, _ = load_project_inputs(project)
    assert metadata['robot_footprint'] == {'width': .4, 'length': .7, 'safety_margin': .08}
    assert settings.stair_mode == 'lidar_steps_ramp'
    model.load_semantic(yaml_path)
    assert model.robot_footprint_enabled
    model.robot_footprint_enabled = False
    model.save(project)
    _, metadata, settings, _ = load_project_inputs(project)
    assert 'robot_footprint' not in metadata
    assert settings.stair_mode == 'lidar_steps_ramp'
