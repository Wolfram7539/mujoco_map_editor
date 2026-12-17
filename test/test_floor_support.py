import json

import numpy as np
import pytest

from mujoco_map_editor.model import SemanticMapModel, write_xyz_pcd
from mujoco_map_editor.floor_support import update_project_support
from mujoco_map_editor.mujoco.model import Settings, load_project_inputs, reconstruct


def project_with_noisy_floor(tmp_path):
    xy = np.array([(x,y) for x in np.arange(-2.,2.,.05) for y in np.arange(-2.,2.,.05)])
    xy = xy[np.any(np.abs(xy) > .45, axis=1)]
    z = .025*xy[:,0] + .025*np.sin(18*xy[:,1])
    floor = np.c_[xy,z]
    wall = np.array([[1.8,y,z] for y in np.arange(-1,1,.1) for z in np.arange(.5,1.5,.1)])
    pcd = tmp_path/'source.pcd'
    write_xyz_pcd(pcd,np.vstack((floor,wall)))
    model=SemanticMapModel(voxel_size=.2)
    model.load_point_cloud(pcd)
    model.add_floor('floor_1',0.)
    project,_=model.save(tmp_path/'project',smooth_floor=False)
    return model,project


def test_floor_smoothing_changes_only_support_and_preserves_observed_xy(tmp_path):
    m, project=project_with_noisy_floor(tmp_path)
    with np.load(project/'voxel_map.npz') as old:
        previous={k:old[k] for k in old.files}
    config=Settings(cell_size=.2, floor_band=.25, floor_smoothing=1., floor_hole_area=4.)
    m.floor_support_options={'settings':config.__dict__}
    m.save(project,smooth_floor=True)
    with np.load(project/'voxel_map.npz') as new:
        for k in ['points','raw_points','source_points','voxel_size','frame_id']:
            np.testing.assert_array_equal(new[k],previous[k])
        support=new['floor_support_points']
        assert bool(new['floor_support_smoothed'])
        assert not bool(new['floor_support_allow_inferred'])
        assert not np.any(np.all(np.abs(support[:,:2])<.15,axis=1))
        before={(float(x),float(y)) for x,y in previous['floor_support_points'][:,:2]}
        after={(float(x),float(y)) for x,y in support[:,:2]}
        assert before <= after
        assert np.std(support[:,2]-.025*support[:,0]) < .04
    reopened=SemanticMapModel()
    reopened.load_semantic(project/'semantic_map.yaml')
    assert reopened.floor_support_options['enabled']
    assert reopened.floor_support_options['settings']['floor_smoothing']==1.


def test_scene_support_update_and_explicit_hole_repair(tmp_path):
    _,project=project_with_noisy_floor(tmp_path)
    semantic=(project/'semantic_map.yaml').read_bytes()
    with np.load(project/'voxel_map.npz') as old:
        raw=old['points'].copy()
    p,meta,_,_=load_project_inputs(project)
    settings=Settings(cell_size=.2, floor_band=.25, floor_smoothing=1., floor_hole_area=4.)
    geoms=reconstruct(p,meta,settings)
    update_project_support(project,geoms,meta,settings)
    with np.load(project/'voxel_map.npz') as safe:
        assert not np.any(np.all(np.abs(safe['floor_support_points'][:,:2])<.15,axis=1))
        conservative=len(safe['floor_support_points'])
    update_project_support(project,geoms,meta,settings,allow_inferred=True)
    with np.load(project/'voxel_map.npz') as filled:
        assert np.any(np.all(np.abs(filled['floor_support_points'][:,:2])<.15,axis=1))
        assert len(filled['floor_support_points'])>conservative
        np.testing.assert_array_equal(filled['points'],raw)
        assert json.loads(str(filled['floor_support_settings']))['floor_smoothing']==1.
    assert (project/'semantic_map.yaml').read_bytes()==semantic
    before=(project/'voxel_map.npz').read_bytes()
    meta['floors'][0]['elevation']=.5
    with pytest.raises(ValueError,match='床高さ'):
        update_project_support(project,geoms,meta,settings)
    assert (project/'voxel_map.npz').read_bytes()==before


@pytest.mark.parametrize('mode',['architectural','voxels'])
def test_floor_only_reconstruction_same_floor_geometry(tmp_path,mode):
    _,project=project_with_noisy_floor(tmp_path)
    p,meta,_,_=load_project_inputs(project)
    from copy import deepcopy
    settings=Settings(reconstruction_mode=mode,cell_size=.2,floor_smoothing=1.)
    full=reconstruct(p,deepcopy(meta),settings)
    floor=reconstruct(p,deepcopy(meta),settings,floors_only=True)
    # Geometry names can have different sequence indices when walls are skipped.
    def geometry(g):return {k:v for k,v in g.items() if k!='name'}
    assert [geometry(g) for g in full if g['name'].startswith(('floor_','landing_'))]==[geometry(g) for g in floor]
