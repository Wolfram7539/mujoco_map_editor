from copy import deepcopy
import numpy as np
import pytest
from mujoco_map_editor.mujoco.model import Settings, reconstruct
from mujoco_map_editor.mujoco.annotation_geometry import (snap_stairs, floor_cut_mask,
                                                        stair_pair_voids)


def test_rectangle_snapping_preserves_height_and_is_idempotent():
    meta = {'stairs': [{'lower_landing': [.03, .07, 0.],
                       'upper_landing': [3.04, .13, 2.], 'width': 1.13}]}
    settings = Settings()
    snap_stairs(meta, settings)
    stair = meta['stairs'][0]
    assert stair['lower_landing'][1] == stair['upper_landing'][1]
    assert stair['width'] == pytest.approx(1.2)
    assert stair['lower_landing'][2] == 0
    assert stair['upper_landing'][2] == 2
    once = deepcopy(meta)
    snap_stairs(meta, settings)
    assert meta == once


def test_cutout_height_limits_and_landing_support():
    meta = {'floors': [{'id': 'landing', 'elevation': 1.}],
            'stairs': [{'lower_landing': [0., 0., 1.], 'upper_landing': [3., 0., 3.], 'width': 1.}],
            'landings': [{'floor': 'landing', 'vertices': [[0., -1.], [1., -1.], [1., 1.], [0., 1.]]}]}
    xy = np.array([[.5, 0.], [2., 0.], [4., 0.]])
    settings = Settings(stair_cut_below=.5, landing_clearance=2.)
    assert floor_cut_mask(xy, .7, 'below', meta, settings).tolist() == [True, True, False]
    assert not floor_cut_mask(xy, .4, 'below', meta, settings).any()
    assert not floor_cut_mask(xy, 1., 'landing', meta, settings)[0]
    assert floor_cut_mask(xy, 2.5, 'above', meta, settings)[0]
    assert not floor_cut_mask(xy, 4., 'higher', meta, settings).any()
    meta['reconstruction'] = {'floor_cutouts': [{'floor': 'landing', 'vertices': meta['landings'][0]['vertices']}]}
    assert floor_cut_mask(xy, 1., 'landing', meta, settings)[0]


def test_landing_clearance_reaches_floor_above_incoming_stair():
    """The editable clearance must not be clamped to stair top plus 0.2 m."""
    meta = {'floors': [{'id': 'lower', 'elevation': -1.},
                       {'id': 'landing', 'elevation': 0.},
                       {'id': 'above', 'elevation': 1.}],
            'stairs': [{'lower_floor': 'lower', 'upper_floor': 'landing',
                        'lower_landing': [-2., 0., -1.],
                        'upper_landing': [0., 0., 0.], 'width': 1.}],
            'landings': [{'floor': 'landing', 'vertices':
                          [[0., -1.], [2., -1.], [2., 1.], [0., 1.]]}]}
    xy = np.array([[1., 0.]])
    assert floor_cut_mask(xy, 1., 'above', meta, Settings(landing_clearance=2.))[0]
    assert not floor_cut_mask(xy, 1., 'above', meta, Settings(landing_clearance=.5))[0]


def test_stair_opening_stops_at_both_endpoints():
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'upper', 'elevation': 1.}],
            'stairs': [{'lower_landing': [0., 0., 0.],
                        'upper_landing': [2., 0., 1.], 'width': 1.}]}
    xy = np.array([[-.1, 0.], [.1, 0.], [1.9, 0.], [2.1, 0.]])
    settings = Settings(cell_size=.2, floor_cut_margin=.1)
    assert floor_cut_mask(xy, 0., 'lower', meta, settings).tolist() == [False, True, True, False]
    assert floor_cut_mask(xy, 1., 'upper', meta, settings).tolist() == [False, True, True, False]


def test_measured_floor_survives_only_beside_stair_core():
    """PCD support keeps a side floor but cannot fill the generated ramp."""
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'upper', 'elevation': 1.}],
            'stairs': [{'lower_landing': [0., 0., 0.],
                        'upper_landing': [2., 0., 1.], 'width': 1.}]}
    settings = Settings(cell_size=.2, floor_cut_margin=.1)
    xy = np.array([[1., 0.], [1., .55], [1., -.55], [1., .55]])
    evidence = np.array([True, True, False, True])
    assert floor_cut_mask(xy, 0., 'lower', meta, settings, evidence).tolist() == [
        True, False, True, False]
    meta['reconstruction'] = {'floor_cutouts': [
        {'floor': 'lower', 'vertices': [[.8, .4], [1.2, .4], [1.2, .7], [.8, .7]]}]}
    assert floor_cut_mask(xy, 0., 'lower', meta, settings, evidence)[1]


def test_scanned_upper_floor_survives_at_stair_exit_without_landing():
    """The last measured upper-floor cells are not mistaken for a stair void."""
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'upper', 'elevation': 1.}],
            'stairs': [{'lower_floor': 'lower', 'upper_floor': 'upper',
                        'lower_landing': [0., 0., 0.],
                        'upper_landing': [2., 0., 1.], 'width': 1.}],
            'landings': []}
    settings = Settings(cell_size=.2)
    xy = np.array([[1., 0.], [1.8, 0.], [2.2, 0.]])
    observed = np.array([True, True, True])
    assert floor_cut_mask(xy, 1., 'upper', meta, settings, observed).tolist() == [
        True, False, False]
    assert floor_cut_mask(xy, 0., 'lower', meta, settings, observed).tolist() == [
        True, True, False]


def test_landing_clearance_can_cut_next_story_independently_of_stair_opening():
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'landing', 'elevation': 1.},
                       {'id': 'next', 'elevation': 1.5}],
            'stairs': [{'lower_floor': 'lower', 'upper_floor': 'landing',
                        'lower_landing': [0., 0., 0.],
                        'upper_landing': [2., 0., 1.], 'width': 1.}],
            'landings': [{'floor': 'landing', 'vertices':
                          [[1.5, -.5], [2.5, -.5], [2.5, .5], [1.5, .5]]}]}
    xy = np.array([[1.8, 0.]])
    settings = Settings(landing_clearance=2.)
    assert floor_cut_mask(xy, 1.19, 'air', meta, settings)[0]
    assert floor_cut_mask(xy, 1.21, 'air', meta, settings)[0]
    assert floor_cut_mask(xy, 1.5, 'next', meta, settings)[0]
    # A smaller configured clearance preserves the next story.
    assert not floor_cut_mask(xy, 1.5, 'next', meta,
                              Settings(landing_clearance=.3))[0]
    meta['floors'][2]['elevation'] = 1.15
    assert floor_cut_mask(xy, 1.15, 'next', meta, settings)[0]


def test_annotated_destination_floor_is_not_mistaken_for_next_story():
    meta = {'floors': [{'id': 'first', 'elevation': -.1},
                       {'id': 'second', 'elevation': 2.3},
                       {'id': 'third', 'elevation': 4.5}],
            'stairs': [{'lower_floor': 'first', 'upper_floor': 'second',
                        'lower_landing': [7.6, -4.8, -.1],
                        'upper_landing': [-5.8, -4.8, 2.298], 'width': 1.}]}
    xy = np.array([[.9, -4.8]])
    settings = Settings()
    assert floor_cut_mask(xy, 2.3, 'second', meta, settings)[0]
    assert not floor_cut_mask(xy, 4.5, 'third', meta, settings)[0]
    del meta['stairs'][0]['upper_floor']
    assert floor_cut_mask(xy, 2.3, 'second', meta, settings)[0]


def test_switchback_pair_cuts_upper_gap_but_keeps_lower_corridor_and_landing():
    meta = {'floors': [{'id': 'ground', 'elevation': 0.},
                       {'id': 'landing', 'elevation': 1.},
                       {'id': 'upper', 'elevation': 2.}],
            'stairs': [{'lower_landing': [0., 0., 0.],
                        'upper_landing': [3., 0., 1.], 'width': 1.},
                       {'lower_landing': [3., 1.8, 1.],
                        'upper_landing': [0., 1.8, 2.], 'width': 1.}],
            'landings': [{'floor': 'landing', 'vertices':
                          [[2., -.2], [3.5, -.2], [3.5, 2.], [2., 2.]]}]}
    xy = np.array([[1.5, .9], [2.5, .9], [1.5, 2.8]])
    settings = Settings(stair_cut_below=.5)
    assert len(stair_pair_voids(meta, settings)) == 1
    assert floor_cut_mask(xy, 0., 'ground', meta, settings).tolist() == [False, False, False]
    assert floor_cut_mask(xy, 2., 'upper', meta, settings).tolist() == [True, True, False]
    assert not floor_cut_mask(xy, 1., 'landing', meta, settings)[1]
    meta['floors'][2]['elevation'] = 2.5
    assert floor_cut_mask(xy, 2.5, 'upper', meta, settings)[1]


def test_each_landing_pairs_only_the_nearest_opposing_stair():
    meta = {'floors': [{'id': 'base', 'elevation': 0.},
                       {'id': 'landing', 'elevation': 1.},
                       {'id': 'upper', 'elevation': 2.}],
            'landings': [{'floor': 'landing', 'vertices':
                          [[2., -1.], [4., -1.], [4., 3.], [2., 3.]]},
                         {'floor': 'landing', 'vertices':
                          [[22., -1.], [24., -1.], [24., 3.], [22., 3.]]}],
            'stairs': []}
    for x in (0., 20.):
        meta['stairs'].extend([
            {'lower_landing': [x, 0., 0.], 'upper_landing': [x+3, 0., 1.], 'width': 1.},
            {'lower_landing': [x+3, 1.8, 1.], 'upper_landing': [x, 1.8, 2.], 'width': 1.}])
    voids = stair_pair_voids(meta, Settings())
    assert len(voids) == 2
    xy = np.array([[1.5, .9], [10., .9], [21.5, .9]])
    assert floor_cut_mask(xy, 2., 'upper', meta, Settings()).tolist() == [True, False, True]


@pytest.mark.parametrize('mode', ['architectural', 'voxels'])
def test_final_floor_cut_survives_repairs_and_preserves_other_floor(mode):
    x, y = np.meshgrid(np.arange(-2, 2, .05), np.arange(-2, 2, .05))
    points = np.concatenate([np.c_[x.ravel(), y.ravel(), np.full(x.size, z)] for z in (0., 2.)])
    meta = {'floors': [{'id': 'lower', 'elevation': 0.}, {'id': 'upper', 'elevation': 2.}],
            'stairs': [], 'reconstruction': {'floor_cutouts': [{
                'vertices': [[-.8, -.8], [.8, -.8], [.8, .8], [-.8, .8]],
                'z_min': 1., 'z_max': 3.}]}}
    geoms = reconstruct(points, meta, Settings(reconstruction_mode=mode))
    covers_center = lambda g: abs(g['pos'][0]) < g['size'][0] and abs(g['pos'][1]) < g['size'][1]
    assert any(covers_center(g) for g in geoms if g['name'].startswith('floor_0_'))
    assert not any(covers_center(g) for g in geoms if g['name'].startswith('floor_1_'))


def test_snapping_oblique_grid_and_disabled_setting():
    angle = np.deg2rad(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xy = np.array([[.03, .04], [3.02, .09]]) @ rotation.T
    meta = {'stairs': [{'lower_landing': [*xy[0], 0.], 'upper_landing': [*xy[1], 2.], 'width': 1.09}]}
    original = deepcopy(meta)
    snap_stairs(meta, Settings(stair_snap_grid=0))
    assert meta == original
    snap_stairs(meta, Settings(yaw_degrees=30))
    ends = np.array([meta['stairs'][0][key][:2] for key in ('lower_landing', 'upper_landing')]) @ rotation
    np.testing.assert_allclose(ends, [[0, 0], [3, 0]], atol=1e-12)


@pytest.mark.parametrize('mode', ['architectural', 'voxels'])
def test_landing_airspace_removes_upper_slab_but_keeps_landing(mode):
    x, y = np.meshgrid(np.arange(-2, 2, .05), np.arange(-2, 2, .05))
    points = np.concatenate([np.c_[x.ravel(), y.ravel(), np.full(x.size, z)] for z in (0., 1.5, 4.)])
    meta = {'floors': [{'id': 'landing', 'elevation': 0.}, {'id': 'upper', 'elevation': 1.5}, {'id': 'higher', 'elevation': 4.}],
            'stairs': [], 'landings': [{'floor': 'landing', 'elevation': 0.,
                'vertices': [[-.8, -.8, 0.], [.8, -.8, 0.], [.8, .8, 0.], [-.8, .8, 0.]]}]}
    geoms = reconstruct(points, meta, Settings(reconstruction_mode=mode))
    covers = lambda g: abs(g['pos'][0]) < g['size'][0] and abs(g['pos'][1]) < g['size'][1]
    assert any(covers(g) for g in geoms if g['floor'] == 0 and g['name'].startswith(('floor_', 'landing_')))
    assert not any(covers(g) for g in geoms if g['name'].startswith('floor_1_'))
    assert any(covers(g) for g in geoms if g['name'].startswith('floor_2_'))
