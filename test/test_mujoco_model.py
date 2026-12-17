import xml.etree.ElementTree as ET
import numpy as np
import pytest
from mujoco_map_editor.mujoco.model import Settings, reconstruct, mjcf, export, load_inputs, rectangles


def fixture():
    x, y = np.meshgrid(np.arange(-1, 4, .1), np.arange(-1, 2, .1))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    metadata = dict(floors=[dict(id='ground', elevation=0.),
                            dict(id='upper', elevation=1.)], stairs=[dict(
        id='stairs', lower_landing=[0., 0., 0.], upper_landing=[2., 0., 1.], width=1.)])
    return points, metadata


def test_exact_rectangle_cover():
    mask = np.array([[1,1,0], [1,0,1], [1,1,1]], bool)
    covered = np.zeros_like(mask, dtype=int)
    for i,a,j,b in rectangles(mask):
        covered[i:a, j:b] += 1
    np.testing.assert_array_equal(covered, mask.astype(int))


def test_ramp_friction_is_exported_only_on_contact_ramp():
    points, metadata = fixture()
    settings = Settings(stair_mode='lidar_steps_ramp', stair_ramp_friction=2.5)
    geoms = reconstruct(points, metadata, settings)
    ramp = next(g for g in geoms if g['name'].endswith('_ramp'))
    assert ramp['friction'] == [2.5, .02, .01]
    assert ramp['priority'] == 2
    assert ramp['condim'] == 6
    assert all('friction' not in g for g in geoms if g is not ramp)
    node = next(g for g in ET.fromstring(mjcf(geoms)).findall('./worldbody/geom')
                if g.get('name') == ramp['name'])
    assert node.get('friction') == '2.5 0.02 0.01'
    assert node.get('priority') == '2'
    assert node.get('condim') == '6'
    metadata['stairs'][0]['ramp_friction'] = 3.5
    overridden = reconstruct(points, metadata, settings)
    assert next(g for g in overridden if g['name'].endswith('_ramp'))['friction'][0] == 3.5


def test_ramp_friction_wins_over_priority_one_foot_contact():
    mujoco = pytest.importorskip('mujoco')
    points, metadata = fixture()
    ramp = next(g for g in reconstruct(points, metadata, Settings(stair_mode='lidar_steps_ramp'))
                if g['name'].endswith('_ramp'))
    root = ET.fromstring(mjcf([ramp]))
    body = ET.SubElement(root.find('worldbody'), 'body', pos='1 0 0.55')
    ET.SubElement(body, 'freejoint')
    ET.SubElement(body, 'geom', name='foot', type='sphere', size='0.1',
                  priority='1', condim='6', friction='0.8 0.02 0.01')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon > 0
    assert data.contact[0].friction[0] == pytest.approx(2.5)
    assert data.contact[0].dim == 6


@pytest.mark.parametrize('mode', ['steps', 'lidar_steps_ramp', 'lidar_only', 'ramp'])
def test_stair_modes_and_mujoco_rays(mode):
    mujoco = pytest.importorskip('mujoco')
    points, metadata = fixture()
    settings = Settings(stair_mode=mode, yaw_degrees=35)
    geoms = reconstruct(points, metadata, settings)
    model = mujoco.MjModel.from_xml_string(mjcf(geoms))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    steps = [g for g in geoms if '_step_' in g['name']]
    ramps = [g for g in geoms if '_ramp' in g['name']]
    assert bool(steps) == (mode != 'ramp')
    assert bool(ramps) == (mode in ('ramp', 'lidar_steps_ramp'))
    assert all(g['collision'] == (mode == 'steps') for g in steps)
    groups = np.array([1,1,0,0,0,0], dtype=np.uint8)
    hit = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(model, data, np.array([1.,0.,2.]), np.array([0.,0.,-1.]), groups, 1, -1, hit)
    assert 0 < distance < 2
    if mode != 'ramp':
        assert '_step_' in mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, hit[0])
    if ramps:
        assert ramps[0]['friction'][0] == pytest.approx(settings.stair_ramp_friction)
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, ramps[0]['name'])
        assert model.geom_friction[index, 0] == pytest.approx(settings.stair_ramp_friction)
        mat = data.geom_xmat[index].reshape(3,3)
        top_a = data.geom_xpos[index] + mat @ np.array([-model.geom_size[index,0],0,model.geom_size[index,2]])
        top_b = data.geom_xpos[index] + mat @ np.array([model.geom_size[index,0],0,model.geom_size[index,2]])
        np.testing.assert_allclose(top_a, [0,0,0], atol=1e-7)
        np.testing.assert_allclose(top_b, [2,0,1], atol=1e-7)
        assert model.geom_group[index] == (4 if mode == 'lidar_steps_ramp' else 0)


def test_roundtrip(tmp_path):
    from mujoco_map_editor.model import write_xyz_pcd
    points, metadata = fixture()
    pcd = tmp_path/'source.pcd'
    write_xyz_pcd(pcd, points)
    settings = Settings(floor_smoothing=2, wall_smoothing=1)
    geoms = reconstruct(points, metadata, settings)
    export(tmp_path/'export', geoms, metadata, settings, str(pcd))
    restored, meta, config, path = load_inputs(None, tmp_path/'export/editor.yaml')
    np.testing.assert_allclose(restored, points, atol=1e-6)
    assert config == settings
    assert meta['stairs'] == metadata['stairs']
    assert ET.parse(tmp_path/'export/building.xml').getroot().tag == 'mujocoinclude'
    mujoco = pytest.importorskip('mujoco')
    included = f'<mujoco><include file="{tmp_path}/export/building.xml"/></mujoco>'
    model = mujoco.MjModel.from_xml_string(included)
    assert model.ngeom == len(geoms)


def test_smoothing_and_openings():
    x,y = np.meshgrid(np.arange(0,2,.1), np.arange(0,2,.1))
    points = np.c_[x.ravel(),y.ravel(), .08*np.sin(x.ravel()*20)]
    points = points[~((points[:,0]>.7)&(points[:,0]<1.3)&(points[:,1]>.7)&(points[:,1]<1.3))]
    meta = dict(floors=[dict(id='f',elevation=0)],stairs=[])
    rough = reconstruct(points, meta, Settings(reconstruction_mode='voxels', cell_size=.1, floor_smoothing=0))
    smooth = reconstruct(points, meta, Settings(reconstruction_mode='voxels', cell_size=.1, floor_smoothing=3))
    assert np.std([g['pos'][2] for g in smooth]) < np.std([g['pos'][2] for g in rough])
    assert not any(abs(g['pos'][0]-1)<g['size'][0] and abs(g['pos'][1]-1)<g['size'][1] for g in smooth)


def test_invalid_settings():
    for settings in (Settings(cell_size=0), Settings(wall_smoothing=1.5),
                     Settings(stair_mode='bad'), Settings(stair_ramp_friction=0)):
        with pytest.raises(ValueError):
            settings.validate()


def test_source_metadata_roundtrip_and_foreign_settings(tmp_path):
    import yaml
    from mujoco_map_editor.model import write_xyz_pcd
    points, meta = fixture()
    write_xyz_pcd(tmp_path/'source.pcd', points)
    meta.update(point_cloud='source.pcd', editor_settings={'voxel_yaw_deg': 35})
    (tmp_path/'source.yaml').write_text(yaml.safe_dump(meta))
    points, metadata, settings, source = load_inputs(None, tmp_path/'source.yaml')
    export(tmp_path/'other', reconstruct(points, metadata, settings), metadata, settings, source)
    loaded, restored, _, resolved = load_inputs(None, tmp_path/'other/editor.yaml')
    assert resolved == source
    assert restored['editor_settings'] == {'voxel_yaw_deg': 35}
    np.testing.assert_array_equal(points, loaded)


def test_ramp_contact_parameters_are_configurable():
    points, metadata = fixture()
    settings = Settings(stair_mode='ramp', stair_ramp_priority=0, stair_ramp_condim=3)
    ramp = next(g for g in reconstruct(points, metadata, settings) if g['name'].endswith('_ramp'))
    assert ramp['priority'] == 0
    assert ramp['condim'] == 3
    for invalid in (Settings(stair_ramp_priority=1.5), Settings(stair_ramp_condim=2)):
        with pytest.raises(ValueError):
            invalid.validate()
