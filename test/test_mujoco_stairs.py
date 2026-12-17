from copy import deepcopy
import numpy as np
from mujoco_map_editor.mujoco.stairs import detect_stairs, apply_detection, _overlap
from mujoco_map_editor.mujoco.model import Settings, load_inputs, export, reconstruct
from mujoco_map_editor.model import write_xyz_pcd


def staircase(angle=0.,noise=0.):
    patches=[]
    for step in range(12):
        x,y=np.meshgrid(np.arange(step*.3,(step+1)*.3,.035),np.arange(-.6,.6,.04))
        patches.append(np.c_[x.ravel(),y.ravel(),np.full(x.size,(step+1)*.16)])
    p=np.concatenate(patches)
    a=np.radians(angle)
    p[:,:2]=p[:,:2]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    return p+np.random.default_rng(2).normal(0,noise,p.shape)


def test_rotated_noisy_staircase():
    stairs,_,report=detect_stairs(staircase(37,.01))
    assert report['stair_count']==1
    s=stairs[0]
    assert s['detection']['confidence']>=.8
    assert abs(s['width']-1.2)<.2
    direction=np.array(s['upper_landing'])-s['lower_landing']
    assert abs(np.degrees(np.arctan2(direction[1],direction[0]))-37)<3
    assert direction[2]>1.5


def test_flat_floor_and_vertical_wall_are_not_stairs():
    x,y=np.meshgrid(np.arange(0,4,.05),np.arange(0,3,.05))
    floor=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    wall=np.c_[x.ravel(),np.zeros(x.size),y.ravel()]
    stairs,_,_=detect_stairs(np.r_[floor,wall])
    assert not stairs


def test_smooth_ramp_keeps_ramp_mode():
    x,y=np.meshgrid(np.arange(0,4,.04),np.arange(-.6,.6,.04))
    ramp=np.c_[x.ravel(),y.ravel(),.4*x.ravel()]
    stairs,_,report=detect_stairs(ramp)
    assert report['ramp_count']==1
    assert report['stair_count']==0
    assert stairs[0]['mode']=='ramp'


def test_opposing_flights_not_suppressed():
    a=dict(lower_landing=[0,0,0],upper_landing=[3,0,1],width=1.)
    b=dict(lower_landing=[3,0,1],upper_landing=[0,0,2],width=1.)
    assert not _overlap(a,b)


def test_manual_annotations_preserved_and_redetection_idempotent():
    p=staircase()
    meta={'floors':[dict(id='lower',elevation=0),dict(id='upper',elevation=1.92)],'stairs':[]}
    once=apply_detection(p,meta,Settings())
    twice=apply_detection(p,once,Settings())
    assert once['stairs']==twice['stairs']
    manual=deepcopy(once['stairs'][0]);manual.pop('annotation_source');manual['id']='hand_drawn'
    meta['stairs']=[manual]
    detected=apply_detection(p,meta,Settings())
    assert detected['stairs']==[manual]
    assert meta['stairs']==[manual]


def test_pcd_only_load_and_saved_deletion(tmp_path):
    pcd=tmp_path/'stairs.pcd'
    write_xyz_pcd(pcd,staircase())
    points,meta,settings,source=load_inputs(pcd)
    assert meta['stairs'] and meta['stair_detection_report']['stair_count']==1
    geoms=reconstruct(points,meta,settings)
    assert any('_step_' in g['name'] for g in geoms)
    # Explicitly removing a generated flight and saving must not re-add it on load.
    meta['stairs']=[]
    export(tmp_path/'saved',geoms,meta,settings,source)
    _,restored,_,_=load_inputs(None,tmp_path/'saved/editor.yaml')
    assert restored['stairs']==[]


def test_switchback_flights_are_separate():
    first=staircase()
    second=first.copy()
    second[:,0]=3.6-second[:,0]
    second[:,1]+=2.
    second[:,2]+=1.92
    stairs,_,report=detect_stairs(np.r_[first,second])
    assert report['stair_count']==2
    directions=[np.array(s['upper_landing'])-s['lower_landing'] for s in stairs]
    assert directions[0][0]*directions[1][0]<0
