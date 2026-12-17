import numpy as np
from mujoco_map_editor.mujoco.model import navigation_support


def test_support_export_matches_rotated_collision_surface_only():
    geom = dict(name='floor_0_0', floor=0, collision=True, pos=[3.,4.,1.],
                size=[1.,.5,.1], euler=[0.,0.,np.pi/2])
    metadata = {'floors': [{'id':'f','elevation':1.1}], 'stairs': []}
    result = navigation_support([geom, dict(geom, name='wall_0_0'),
                                 dict(geom, collision=False)], metadata)
    assert len(result['surfaces']) == 1
    vertices = np.array(result['surfaces'][0]['vertices'])
    np.testing.assert_allclose(vertices[:,2], 1.1)
    np.testing.assert_allclose(vertices.min(axis=0)[:2], [2.5,3.])
    np.testing.assert_allclose(vertices.max(axis=0)[:2], [3.5,5.])
    assert result['surfaces'][0]['floor'] == 'f'
