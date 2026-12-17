import numpy as np
import pytest
from mujoco_map_editor.mujoco.model import Settings, reconstruct, mjcf
from mujoco_map_editor.mujoco.architecture import repair_mask, fit_plane


def test_hole_repair_preserves_protected_stair_opening():
    mask=np.ones((30,30),bool)
    mask[5:7,5:7]=False
    protected=np.zeros_like(mask)
    protected[15:20,15:20]=True
    repaired=repair_mask(mask,2,100,1,protected)
    assert repaired[5:7,5:7].all()
    assert not repaired[protected].any()


def test_architecture_keeps_scanned_floor_in_stair_cut_margin():
    """A measured side strip remains while the stair core stays open."""
    x, y = np.meshgrid(np.arange(-.4, 2.5, .05), np.arange(-1., 1., .05))
    xy = np.c_[x.ravel(), y.ravel()]
    points = np.r_[np.c_[xy, np.zeros(len(xy))],
                   np.c_[xy, np.ones(len(xy))]]
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'upper', 'elevation': 1.}],
            'stairs': [{'lower_landing': [0., 0., 0.],
                        'upper_landing': [2., 0., 1.], 'width': 1.,
                        'lower_floor': 'lower', 'upper_floor': 'upper'}]}
    geoms = reconstruct(points, meta, Settings(cell_size=.1, stair_snap_grid=0.,
                        floor_hole_area=0., minimum_floor_area=.01,
                        floor_closing=0))
    floor = [g for g in geoms if g['name'].startswith('floor_') and g['floor'] == 0]
    def covered(y_coord):
        """Check whether a generated floor rectangle covers the selected cell."""
        return any(abs(1.-g['pos'][0]) < g['size'][0] and
                   abs(y_coord-g['pos'][1]) < g['size'][1] for g in floor)
    assert covered(.55)
    assert not covered(0.)
    upper = [g for g in geoms if g['name'].startswith('floor_') and g['floor'] == 1]
    assert any(abs(1.8-g['pos'][0]) < g['size'][0] and
               abs(g['pos'][1]) < g['size'][1] for g in upper)


def test_plane_fit_rejects_outliers():
    rng=np.random.default_rng(8)
    xy=rng.uniform(-5,5,(2000,2))
    z=.03*xy[:,0]-.015*xy[:,1]+rng.normal(0,.008,len(xy))
    p=np.c_[xy,z]
    outliers=np.c_[rng.uniform(-5,5,(500,2)),rng.uniform(-.4,.4,500)]
    plane,_=fit_plane(np.r_[p,outliers],0,.22)
    np.testing.assert_allclose(plane,[.03,-.015,0],atol=.003)


def test_planar_slabs_wall_persistence_and_ray_height():
    mujoco=pytest.importorskip('mujoco')
    x,y=np.meshgrid(np.arange(0,4,.05),np.arange(0,4,.05))
    floor=np.c_[x.ravel(),y.ravel(), .03*x.ravel()-.015*y.ravel()]
    x,z=np.meshgrid(np.arange(0,4,.05),np.arange(.4,2.4,.05))
    wall=np.c_[x.ravel(),np.full(x.size,.05),z.ravel()]
    # An isolated horizontal ceiling patch must not create a full-height wall.
    x,y=np.meshgrid(np.arange(1,2,.05),np.arange(1,2,.05))
    ceiling=np.c_[x.ravel(),y.ravel(),np.full(x.size,2.5)]
    meta={'floors':[{'id':'ground','elevation':0.}], 'stairs':[]}
    settings=Settings(floor_hole_area=0)
    geoms=reconstruct(np.r_[floor,wall,ceiling],meta,settings)
    walls=[g for g in geoms if g['name'].startswith('wall_')]
    assert walls and all(g['pos'][1]<.5 for g in walls)
    assert len(geoms)<30
    model=mujoco.MjModel.from_xml_string(mjcf(geoms))
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    for x,y in [(1.31,2.41),(2.73,3.13)]:
        hit=np.array([-1],np.int32)
        d=mujoco.mj_ray(model,data,np.array([x,y,3.]),np.array([0.,0.,-1.]),np.ones(6,np.uint8),1,-1,hit)
        assert d>0
        assert abs((3-d)-(.03*x-.015*y)) < .002


def test_landing_is_not_extruded_into_story():
    x,y=np.meshgrid(np.arange(0,5,.05),np.arange(0,5,.05))
    points=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    meta={'floors':[{'id':'base','elevation':0.},{'id':'middle','elevation':1.,'reconstruction':{'role':'landing'}}],
          'stairs':[], 'landings':[{'floor':'middle','vertices':[[1,1,1],[2,1,1],[2,2,1],[1,2,1]]}]}
    geoms=reconstruct(points,meta,Settings())
    assert any(g['floor']==1 for g in geoms)
    assert not any(g['floor']==1 and g['name'].startswith('wall_') for g in geoms)
    assert meta['reconstruction_report']['floors'][1]['role']=='landing'


def test_stair_has_no_side_guards_and_keeps_floor_at_ends():
    x, y = np.meshgrid(np.arange(-1., 3., .05), np.arange(-1., 1., .05))
    xy = np.c_[x.ravel(), y.ravel()]
    points = np.r_[np.c_[xy, np.zeros(len(xy))],
                   np.c_[xy, np.ones(len(xy))]]
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'upper', 'elevation': 1.}],
            'stairs': [{'id': 'flight', 'lower_landing': [0., 0., 0.],
                        'upper_landing': [2., 0., 1.], 'width': 1.,
                        'lower_floor': 'lower', 'upper_floor': 'upper'}]}
    geoms = reconstruct(points, meta, Settings(stair_mode='lidar_steps_ramp', stair_snap_grid=0.,
                         floor_hole_area=0., minimum_floor_area=.1,
                         floor_closing=0))
    assert not any(g['name'].startswith('stair_guard_') for g in geoms)
    assert any(g['name'] == 'stair_0_ramp' for g in geoms)
    def floor_at(floor_index, x_coord):
        return any(g['floor'] == floor_index and g['name'].startswith('floor_')
                   and abs(x_coord-g['pos'][0]) < g['size'][0]
                   and abs(g['pos'][1]) < g['size'][1] for g in geoms)
    assert floor_at(0, -.1)
    assert floor_at(1, 2.1)
    assert not floor_at(1, 1.)


@pytest.mark.parametrize('mode', ['architectural', 'voxels'])
def test_landing_clearance_removes_story_above_landing(mode):
    x, y = np.meshgrid(np.arange(-1., 3., .05), np.arange(-1., 1., .05))
    xy = np.c_[x.ravel(), y.ravel()]
    points = np.concatenate([np.c_[xy, np.full(len(xy), z)]
                             for z in (0., 1., 1.35)])
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'landing', 'elevation': 1.,
                        'reconstruction': {'role': 'landing'}},
                       {'id': 'next', 'elevation': 1.35}],
            'stairs': [{'id': 'flight', 'lower_floor': 'lower',
                        'upper_floor': 'landing',
                        'lower_landing': [0., 0., 0.],
                        'upper_landing': [2., 0., 1.], 'width': 1.}],
            'landings': [{'floor': 'landing', 'vertices':
                          [[1.5, -.5], [2.5, -.5], [2.5, .5], [1.5, .5]]}]}
    geoms = reconstruct(points, meta, Settings(reconstruction_mode=mode,
                         stair_snap_grid=0., floor_band=.12,
                         landing_clearance=2., floor_hole_area=0.,
                         minimum_floor_area=.1, floor_closing=0))
    assert not any(g['name'].startswith('floor_2_')
                   and abs(1.8-g['pos'][0]) < g['size'][0]
                   and abs(g['pos'][1]) < g['size'][1] for g in geoms)


def test_switchback_gap_removed_only_from_upper_slab():
    x, y = np.meshgrid(np.arange(-1, 5, .05), np.arange(-2, 3, .05))
    xy = np.c_[x.ravel(), y.ravel()]
    floors = np.r_[np.c_[xy, np.zeros(len(xy))],
                   np.c_[xy, np.full(len(xy), 2.)]]
    x, z = np.meshgrid(np.arange(.5, 2.5, .04), np.arange(.4, 1.8, .04))
    divider = np.c_[x.ravel(), np.full(x.size, .9), z.ravel()]
    meta = {'floors': [{'id': 'base', 'elevation': 0.},
                       {'id': 'landing', 'elevation': 1.},
                       {'id': 'upper', 'elevation': 2.}],
            'stairs': [{'id': 'out', 'lower_landing': [0., 0., 0.],
                        'upper_landing': [3., 0., 1.], 'width': 1.},
                       {'id': 'back', 'lower_landing': [3., 1.8, 1.],
                        'upper_landing': [0., 1.8, 2.], 'width': 1.}],
            'landings': [{'floor': 'landing', 'vertices':
                          [[2., -.2, 1.], [3.5, -.2, 1.],
                           [3.5, 2., 1.], [2., 2., 1.]]}]}
    geoms = reconstruct(np.r_[floors, divider], meta,
                        Settings(floor_hole_area=0, minimum_floor_area=.1,
                                 stair_snap_grid=0))
    def covers(g):
        return (abs(1.5-g['pos'][0]) < g['size'][0]
                and abs(.9-g['pos'][1]) < g['size'][1])
    assert any(covers(g) for g in geoms if g['name'].startswith('floor_0_'))
    assert not any(covers(g) for g in geoms if g['name'].startswith('floor_2_'))
    assert any(g['name'].startswith('wall_0_') for g in geoms)
    assert any(g['name'].startswith('landing_1_') for g in geoms)


def test_switchback_divider_survives_floor_opening_and_returns_lidar_ray():
    mujoco = pytest.importorskip('mujoco')
    from copy import deepcopy
    x, y = np.meshgrid(np.arange(-1, 7, .05), np.arange(-2, 3, .05))
    floor = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    x, z = np.meshgrid(np.arange(.5, 5.5, .04), np.arange(.4, 2.3, .04))
    divider = np.c_[x.ravel(), np.full(x.size, .65), z.ravel()]
    meta = {'floors': [{'id': 'base', 'elevation': 0.},
                       {'id': 'middle', 'elevation': 1.2, 'reconstruction': {'role': 'landing'}},
                       {'id': 'upper', 'elevation': 2.4}],
            'stairs': [
                {'id': 'out', 'lower_landing': [0., 0., 0.],
                 'upper_landing': [6., 0., 1.2], 'width': 1.},
                {'id': 'back', 'lower_landing': [6., 1.4, 1.2],
                 'upper_landing': [0., 1.4, 2.4], 'width': 1.}],
            'landings': [{'floor': 'middle', 'vertices': [[2., .2, 1.2],
                                                            [4., .2, 1.2],
                                                            [4., 1.1, 1.2],
                                                            [2., 1.1, 1.2]]}],
            'robot_footprint': {'width': .4, 'length': .7, 'safety_margin': .08},
            'reconstruction': {'floor_cutouts': [
                {'floor': 'base', 'vertices': [[0,-1],[6,-1],[6,2],[0,2]]}]}}
    settings = Settings(floor_hole_area=0, minimum_floor_area=.1, stair_snap_grid=0)
    points = np.r_[floor, divider]
    geoms = reconstruct(points, deepcopy(meta), settings)
    walls = [g for g in geoms if g['name'].startswith('wall_0_')]
    assert walls
    model = mujoco.MjModel.from_xml_string(mjcf(walls))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for x in (1., 5.):
        hit = np.array([-1], np.int32)
        distance = mujoco.mj_ray(model, data, np.array([x, 0., 1.]),
                                np.array([0., 1., 0.]), np.ones(6, np.uint8), 1, -1, hit)
        assert .49 <= distance <= .8
    # The divider remains beside the flight but is cut out across the
    # intermediate landing and its robot-sized approach clearance.
    hit = np.array([-1], np.int32)
    distance = mujoco.mj_ray(model, data, np.array([3., 0., 1.]),
                            np.array([0., 1., 0.]), np.ones(6, np.uint8), 1, -1, hit)
    assert distance < 0
    # Explicit wall openings must still take priority over preservation.
    meta['reconstruction']['wall_openings'] = [
        {'floor': 'base', 'vertices': [[0,.4],[6,.4],[6,.9],[0,.9]]}]
    geoms = reconstruct(points, meta, settings)
    assert not any(g['name'].startswith('wall_0_') for g in geoms)


def test_fine_grid_reconstructs_sparse_voxel_floor_and_wall():
    """0.2m標本を0.1mで出力しても床を連続にし、壁の幅を膨張させない。"""
    x, y = np.meshgrid(np.arange(.05, 4., .2), np.arange(.05, 4., .2))
    floor = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    x, z = np.meshgrid(np.arange(.05, 4., .2), np.arange(.45, 2.4, .2))
    wall = np.c_[x.ravel(), np.full(x.size, .05), z.ravel()]
    meta = {'voxel_size': .2, 'floors': [{'id': 'ground', 'elevation': 0.}],
            'stairs': []}
    geoms = reconstruct(np.r_[floor, wall], meta,
                        Settings(cell_size=.1, floor_closing=2, wall_smoothing=1))
    assert meta['reconstruction_report']['floors'][0]['floor_area_m2'] > 13.
    walls = [g for g in geoms if g['name'].startswith('wall_')]
    assert walls
    assert sum(4*g['size'][0]*g['size'][1] for g in walls) > .25
    assert all(g['size'][1] <= .051 for g in walls)
    floors = [g for g in geoms if g['name'].startswith('floor_')]
    assert all(abs(g['pos'][2]) < .01 for g in floors)
