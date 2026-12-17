import numpy as np
from mujoco_map_editor.mujoco.connections import connect_stairs
from mujoco_map_editor.mujoco.model import Settings


def fixture():
    floors=[{'id':'lo','elevation':0.}, {'id':'hi','elevation':1.}]
    metadata={'floors':floors,'stairs':[{'id':'flight','lower_floor':'lo','upper_floor':'hi',
        'lower_landing':[0.,0.,0.], 'upper_landing':[2.,0.,1.], 'width':1.}]}
    geoms=[{'name':'floor_0_0','floor':0,'pos':[-.8,0.,-.05],'size':[.5,1.,.05],'rgba':[.3,.6,.8,1.]},
           {'name':'floor_1_0','floor':1,'pos':[2.8,0.,.95],'size':[.5,1.,.05],'rgba':[.3,.6,.8,1.]}]
    return floors,metadata,geoms


def test_connections_span_full_width_and_match_support_planes():
    floors,meta,geoms=fixture()
    result=connect_stairs(geoms,meta,floors,[np.array([0.,0.,0.]),np.array([0.,0.,1.])],np.eye(3),Settings())
    assert len(result)==2 and all(r['status']=='connected' for r in result)
    for g in geoms[2:]:
        top=np.array(g['vertices'])[4:]+g['pos']
        assert np.ptp(top[:,1]) >= .999
        assert np.max(top[:,2])-np.min(top[:,2]) < 1e-9
        assert np.ptp(top[:,0]) >= .33


def test_explicit_cutout_prevents_automatic_bridge():
    floors,meta,geoms=fixture()
    meta['reconstruction']={'floor_cutouts':[{'floor':'lo','vertices':[[-.2,-2],[0,-2],[0,2],[-.2,2]]}]}
    result=connect_stairs(geoms,meta,floors,[np.array([0.,0.,0.]),np.array([0.,0.,1.])],np.eye(3),Settings())
    assert result[0]['status']=='explicit_cutout'
    assert result[1]['status']=='connected'
    assert not any(g['name']=='connection_0_lower' for g in geoms)


def test_missing_support_is_reported_instead_of_unbounded_bridge():
    floors,meta,geoms=fixture()
    result=connect_stairs(geoms,meta,floors,[np.array([0.,0.,0.]),np.array([0.,0.,1.])],np.eye(3),Settings(stair_connection_max=.1))
    assert all(r['status']=='gap_exceeds_limit' for r in result)
    assert len(geoms)==2


def test_narrow_landing_gets_supported_connection_strip():
    """A PCD-widened stair can join a narrower measured landing."""
    floors, meta, geoms = fixture()
    meta['stairs'][0]['width'] = 2.
    geoms[1]['size'][1] = .65
    report = connect_stairs(geoms, meta, floors,
                            [np.array([0., 0., 0.]), np.array([0., 0., 1.])],
                            np.eye(3), Settings())
    assert report[1]['status'] == 'connected'
    assert .6 <= report[1]['width'] < 2.


def test_landing_uses_exact_boundary_and_floor_height():
    from mujoco_map_editor.mujoco.model import reconstruct
    x,y=np.meshgrid(np.arange(-2,2,.05), np.arange(-2,2,.05))
    points=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    polygon=np.array([[-.73,-.61, .12],[.81,-.48,-.1],[.67,.79,.08],[-.85,.65,-.05]])
    meta={'floors':[{'id':'landing','elevation':0.}], 'landings':[{'floor':'landing','vertices':polygon.tolist()}]}
    settings=Settings(yaw_degrees=27)
    geoms=reconstruct(points,meta,settings)
    landings=[g for g in geoms if g['name'].startswith('landing_')]
    assert len(landings)==1
    from scipy.spatial.transform import Rotation
    g=landings[0]
    top=Rotation.from_euler('xyz',g['euler']).apply(np.array(g['vertices'])[4:])+g['pos']
    np.testing.assert_allclose(top[:,:2],polygon[:,:2],atol=1e-10)
    np.testing.assert_allclose(top[:,2],0.,atol=1e-10)
