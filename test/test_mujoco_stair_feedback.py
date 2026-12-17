from copy import deepcopy

import numpy as np
import pytest

import yaml

from mujoco_map_editor.mujoco.model import Settings, reconstruct, export, load_inputs
from mujoco_map_editor.model import write_xyz_pcd


def staircase_scene():
    """幅と横位置に注釈誤差がある階段と上下の床を作る。"""
    along, across = np.meshgrid(np.arange(.1, 5., .1), np.arange(-.7, 1.31, .1))
    steps = np.c_[along.ravel(), across.ravel(), np.floor(along.ravel() / .5) * .15]
    x, y = np.meshgrid(np.arange(-1., 6., .1), np.arange(-2., 2., .1))
    floors = np.r_[np.c_[x.ravel(), y.ravel(), np.zeros(x.size)],
                   np.c_[x.ravel(), y.ravel(), np.full(x.size, 1.5)]]
    metadata = {'floors': [{'id': 'lower', 'elevation': 0.},
                           {'id': 'upper', 'elevation': 1.5}],
                'stairs': [{'id': 'flight', 'lower_floor': 'lower',
                            'upper_floor': 'upper', 'lower_landing': [0., 0., 0.],
                            'upper_landing': [5., 0., 1.5], 'width': 1.}]}
    return np.r_[steps, floors], metadata


def test_pcd_feedback_aligns_stair_footprint_and_rebuild_is_stable(tmp_path):
    points, metadata = staircase_scene()
    settings = Settings(stair_mode='lidar_steps_ramp', stair_snap_grid=.2, floor_closing=0)
    geoms = reconstruct(points, metadata, settings)
    stair = metadata['stairs'][0]
    assert stair['width'] == pytest.approx(2., abs=.15)
    assert stair['lower_landing'][1] == pytest.approx(.3, abs=.15)
    assert stair['upper_landing'][1] == pytest.approx(.3, abs=.15)
    assert stair['lower_landing'][2] == pytest.approx(0., abs=.01)
    assert stair['upper_landing'][2] == pytest.approx(1.5, abs=.01)
    ramp = next(g for g in geoms if g['name'] == 'stair_0_ramp')
    assert ramp['size'][1] * 2 == pytest.approx(stair['width'])
    first = deepcopy(stair)
    reconstruct(points, metadata, settings)
    assert metadata['stairs'][0] == first
    pcd = tmp_path / 'synthetic.pcd'
    write_xyz_pcd(pcd, points)
    export(tmp_path, geoms, metadata, settings, str(pcd))
    saved = yaml.safe_load((tmp_path / 'editor.yaml').read_text())
    assert saved['stairs'][0]['width'] == pytest.approx(2., abs=.15)
    reloaded_points, reloaded, reloaded_settings, source = load_inputs(
        None, tmp_path / 'editor.yaml')
    assert source == str(pcd)
    reconstruct(reloaded_points, reloaded, reloaded_settings)
    assert reloaded['stairs'][0]['width'] == pytest.approx(first['width'])
    np.testing.assert_allclose(reloaded['stairs'][0]['lower_landing'], first['lower_landing'])


def test_feedback_can_be_disabled_and_sparse_cloud_keeps_annotation():
    points, original = staircase_scene()
    settings = Settings(stair_snap_grid=0., floor_closing=0)
    disabled = deepcopy(original)
    disabled['stair_pcd_feedback_enabled'] = False
    reconstruct(points, disabled, settings)
    assert disabled['stairs'][0]['width'] == 1.
    assert 'pcd_fit' not in disabled['stairs'][0]

    enabled_then_disabled = deepcopy(original)
    reconstruct(points, enabled_then_disabled, settings)
    enabled_then_disabled['stair_pcd_feedback_enabled'] = False
    reconstruct(points, enabled_then_disabled, settings)
    assert enabled_then_disabled['stairs'][0]['width'] == 1.
    assert 'pcd_fit' not in enabled_then_disabled['stairs'][0]

    sparse = deepcopy(original)
    reconstruct(points[-2 * 70 * 40:], sparse, settings)
    assert sparse['stairs'][0]['width'] == 1.
    assert 'pcd_fit' not in sparse['stairs'][0]


def test_vertical_side_walls_do_not_widen_stair():
    """Wall returns near ramp height must not count as tread width."""
    x, y = np.meshgrid(np.arange(.1, 5., .1), np.arange(-.45, .5, .1))
    steps = np.c_[x.ravel(), y.ravel(), np.floor(x.ravel() / .5) * .15]
    wx, wz = np.meshgrid(np.arange(.1, 5., .1), np.arange(-.45, 1.2, .1))
    walls = np.r_[np.c_[wx.ravel(), np.full(wx.size, -.75), wz.ravel()],
                  np.c_[wx.ravel(), np.full(wx.size, .75), wz.ravel()]]
    meta = {'floors': [{'id': 'lower', 'elevation': 0.},
                       {'id': 'upper', 'elevation': 1.5}],
            'stairs': [{'id': 'flight', 'lower_floor': 'lower',
                        'upper_floor': 'upper', 'lower_landing': [0., 0., 0.],
                        'upper_landing': [5., 0., 1.5], 'width': 1.}]}
    reconstruct(np.r_[steps, walls], meta, Settings(stair_snap_grid=0.))
    assert meta['stairs'][0]['width'] == pytest.approx(1., abs=.15)
