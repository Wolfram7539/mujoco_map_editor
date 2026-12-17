import numpy as np
import pytest
from mujoco_map_editor.mujoco.model import Settings
from mujoco_map_editor.mujoco.tuning import auto_tune
from mujoco_map_editor.mujoco.view import zoom_axes


def cloud(noise=0., angle=27.):
    rng = np.random.default_rng(12)
    x,y = np.meshgrid(np.arange(0,4,.08), np.arange(0,4,.08))
    floor = np.c_[x.ravel(), y.ravel(), rng.normal(0,noise,x.size)]
    x,z = np.meshgrid(np.arange(0,4,.08), np.arange(.5,3,.08))
    wall = np.c_[x.ravel(), np.zeros(x.size), z.ravel()]
    points = np.r_[floor,wall]
    a=np.radians(angle)
    points[:,:2] = points[:,:2] @ np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    return points


def test_tuning_alignment_noise_and_preserved_preferences():
    meta = {'floors':[{'elevation':0.}]}
    current = Settings(reconstruction_mode='voxels', stair_mode='lidar_only', step_height=.2, wall_alpha=.3, thickness=.12)
    smooth, report = auto_tune(cloud(), meta, current)
    noisy, _ = auto_tune(cloud(.025), meta, current)
    assert abs(smooth.yaw_degrees-27) <= 2
    assert report['wall_direction_confidence'] > .8
    assert noisy.floor_smoothing > smooth.floor_smoothing
    assert noisy.floor_band > smooth.floor_band
    for field in ('stair_mode','step_height','wall_alpha','thickness'):
        assert getattr(noisy,field) == getattr(current,field)
    assert auto_tune(cloud(),meta,current) == (smooth,report)


def test_sparse_floor_fallback_and_invalid_points():
    points=cloud()[-1000:]
    current=Settings(floor_band=.31, floor_smoothing=1.7)
    tuned, report=auto_tune(points, {'floors':[{'elevation':-10}]}, current)
    assert tuned.floor_band == .31 and tuned.floor_smoothing == 1.7
    assert report['floor_noise_m'] is None
    with pytest.raises(ValueError):
        auto_tune(np.zeros((40,3)), {'floors':[{'elevation':0}]},current)


def test_zoom_reversible_and_bounded():
    from matplotlib.figure import Figure
    ax=Figure().add_subplot(111,projection='3d')
    ax.set_xlim3d(-10,10); ax.set_ylim3d(-5,5); ax.set_zlim3d(0,4)
    before=np.array([ax.get_xlim3d(),ax.get_ylim3d(),ax.get_zlim3d()])
    spans=np.diff(before,axis=1).ravel()
    zoom_axes(ax,1,spans)
    after=np.array([ax.get_xlim3d(),ax.get_ylim3d(),ax.get_zlim3d()])
    assert np.all(np.diff(after,axis=1).ravel() < spans)
    np.testing.assert_allclose(before.mean(axis=1),after.mean(axis=1))
    zoom_axes(ax,-1,spans)
    np.testing.assert_allclose([ax.get_xlim3d(),ax.get_ylim3d(),ax.get_zlim3d()],before, atol=1e-12)
    for _ in range(200):
        zoom_axes(ax,1,spans)
    assert ax.get_xlim3d()[1]-ax.get_xlim3d()[0] >= .02*spans[0]-1e-9
