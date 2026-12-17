"""Geometry-only staircase detection; no site coordinates or semantic map needed.

Two scales distinguish horizontal treads and a flight's overall inclined surface.
Candidates require repeated height plateaus; an inclined plane alone is not stairs.
"""
from copy import deepcopy
import math
import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEFAULTS = dict(enabled=True, min_steps=4, min_width=.45, max_width=4.,
                min_rise=.45, min_confidence=.55)


def _normals(points, tree, k):
    """近傍点の主成分から法線と平面らしさを点ごとに推定する。"""
    normals = np.empty_like(points)
    planar = np.zeros(len(points), bool)
    for start in range(0, len(points), 6000):
        stop = min(start+6000,len(points))
        distance, ids = tree.query(points[start:stop], k=k)
        local = points[ids]
        local -= local.mean(axis=1,keepdims=True)
        values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij',local,local)/k)
        normal = vectors[:,:,0]
        normal[normal[:,2]<0] *= -1
        normals[start:stop] = normal
        planar[start:stop] = (values[:,1]>1e-9) & (values[:,0]<.28*values[:,1]) & (distance[:,-1]<1.)
    return normals, planar


def _components(points, normals=None, radius=.24, height_limit=None, minimum=12):
    """距離・法線・高さの条件を満たす点を連結成分に分ける。"""
    if len(points)<minimum:
        return []
    d, ids = cKDTree(points).query(points,k=min(24,len(points)),distance_upper_bound=radius)
    valid = (ids<len(points)) & (d>0)
    a=np.broadcast_to(np.arange(len(points))[:,None],ids.shape)[valid]
    b=ids[valid]
    keep=np.ones(len(a),bool)
    if normals is not None:
        keep &= np.einsum('ij,ij->i',normals[a],normals[b])>.94
        horizontal=normals[:,:2]/np.maximum(np.linalg.norm(normals[:,:2],axis=1,keepdims=True),1e-9)
        keep &= ((normals[a,2]<.98)&(normals[b,2]<.98)) | (np.einsum('ij,ij->i',horizontal[a],horizontal[b])>.8)
    if height_limit is not None:
        keep &= np.abs(points[a,2]-points[b,2])<height_limit
    a,b=a[keep],b[keep]
    graph=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(points),len(points)))
    _, labels=connected_components(graph,directed=False)
    order=np.argsort(labels,kind='stable')
    counts=np.bincount(labels)
    offsets=np.r_[0,np.cumsum(counts)]
    return [order[offsets[i]:offsets[i+1]] for i in np.flatnonzero(counts>=minimum)]


def _step_evidence(t,z,slope):
    """Compare a periodic tread model against a continuous incline.

All losses are on measured samples; a smooth ramp must not be promoted merely
because its overall slope is stair-like. Search is bounded and deterministic.
"""
    if len(t)<30:
        return None
    bins=np.floor((t-t.min())/.09).astype(int)
    profile=[]
    for i in np.unique(bins):
        keep=bins==i
        if keep.sum()>=3:
            profile.append([float(np.median(t[keep])),float(np.median(z[keep]))])
    if len(profile)<10:
        return None
    profile=np.asarray(profile)
    x,y=profile.T
    fit=np.polyfit(x,y,1)
    if fit[0]<=.08:
        return None
    smooth_loss=float(np.mean(np.minimum((y-np.polyval(fit,x))**2,.2**2)))
    best=None
    for rise in np.linspace(.09,.27,19):
        depth=rise/fit[0]
        if not .12<=depth<=1.6:
            continue
        for phase in np.linspace(0,depth,16,endpoint=False):
            steps=np.floor((x-x.min()+phase)/depth)
            intercept=np.median(y-rise*steps)
            loss=float(np.mean(np.minimum((y-(intercept+rise*steps))**2,.2**2)))
            if best is None or loss<best[0]:
                best=(loss,float(rise),float(depth),int(np.ptp(steps)+1))
    if best is None:
        return None
    improvement=(smooth_loss-best[0])/max(smooth_loss,1e-6)
    return dict(improvement=float(improvement), step_height=best[1], depth=best[2], count=best[3],
                profile_noise=float(np.sqrt(smooth_loss)))


def _candidate(points, seed, options, method, confidence=None):
    """傾斜点群から階段またはスロープの端点・幅・信頼度を求める。"""
    if len(seed)<20:
        return None
    design=np.c_[seed[:,:2]-np.mean(seed[:,:2],axis=0),np.ones(len(seed))]
    coef=np.linalg.lstsq(design,seed[:,2],rcond=None)[0]
    slope=float(np.linalg.norm(coef[:2]))
    # Keep steep but still walkable diagonal surfaces. Their normals are close
    # to vertical, so a narrow slope range used to classify them as walls.
    if not .12<=slope<=1.6:
        return None
    direction=coef[:2]/slope
    side=np.array([-direction[1],direction[0]])
    origin=seed[:,:2].mean(axis=0)
    along=(seed[:,:2]-origin)@direction
    across=(seed[:,:2]-origin)@side
    t0,t1=np.quantile(along,[.01,.99])
    w0,w1=np.quantile(across,[.01,.99])
    if t1-t0<.8 or w1-w0<options['min_width']*.65 or w1-w0>options['max_width']:
        return None
    t=(points[:,:2]-origin)@direction
    w=(points[:,:2]-origin)@side
    # Small extension recovers points omitted by normal estimation at edges.
    mask=(t>=t0-.3)&(t<=t1+.3)&(w>=w0-.12)&(w<=w1+.12)
    mask &= np.abs(points[:,2]-(slope*t+coef[2])) < .23
    q=points[mask]; qt=t[mask]; qw=w[mask]
    if len(q)<40:
        return None
    evidence=_step_evidence(qt,q[:,2],slope)
    if evidence is None or evidence['count']<options['min_steps']:
        return None
    kind='stairs'
    horizontal=options.get('_horizontal',np.empty((0,3)))
    ht=(horizontal[:,:2]-origin)@direction
    hw=(horizontal[:,:2]-origin)@side
    flat_count=np.count_nonzero((ht>=t0)&(ht<=t1)&(hw>=w0)&(hw<=w1)&(np.abs(horizontal[:,2]-(slope*ht+coef[2]))<.2))
    flat_fraction=float(flat_count/max(1,len(q)))
    if confidence is None:
        if evidence['improvement']>=.08:
            confidence=float(np.clip(.55+evidence['improvement']*.4,.0,.95))
        elif slope>.2 and flat_fraction>=.025 and evidence['profile_noise']>.025:
            # Incomplete/noisy treads: inferred flight, explicitly lower confidence.
            confidence=.56
            method='inferred_treads'
        else:
            # Retain an observed incline as a ramp, never invent treads on it.
            kind='ramp'
            confidence=.7 if evidence['profile_noise']<.035 else .55
            method='inclined_surface'
    if confidence<options['min_confidence']:
        return None
    t0,t1=np.quantile(qt,[.02,.98])
    w0,w1=np.quantile(qw,[.03,.97])
    width=float(w1-w0)
    rise=float(slope*(t1-t0))
    if width<options['min_width'] or rise<options['min_rise']:
        return None
    intercept=float(np.median(q[:,2]-slope*qt))
    a=np.r_[origin+direction*t0+side*(w0+w1)/2, slope*t0+intercept]
    b=np.r_[origin+direction*t1+side*(w0+w1)/2, slope*t1+intercept]
    return dict(lower_landing=a.tolist(),upper_landing=b.tolist(),width=width,
                step_height=float(np.clip(evidence['step_height'],.04,.5)),
                **({'mode':'ramp'} if kind=='ramp' else {}),
                detection=dict(kind=kind,method=method,confidence=confidence,estimated_steps=evidence['count'],
                               horizontal_support_fraction=flat_fraction,
                               estimated_step_height=evidence['step_height'],
                               step_model_improvement=evidence['improvement']))


def _overlap(a,b):
    """二つの階段候補が同じフライトを表しているか判定する。"""
    aa,ab=np.array(a['lower_landing'],float),np.array(a['upper_landing'],float)
    ba,bb=np.array(b['lower_landing'],float),np.array(b['upper_landing'],float)
    da=ab[:2]-aa[:2]; length=np.linalg.norm(da); direction=da/length
    db=bb[:2]-ba[:2]; db/=np.linalg.norm(db)
    if direction@db<.85:
        return False
    midpoint=(ba+bb)/2
    t=(midpoint[:2]-aa[:2])@direction
    across=abs((midpoint[:2]-aa[:2])@np.array([-direction[1],direction[0]]))
    z=aa[2]+np.clip(t/length,0,1)*(ab[2]-aa[2])
    return (-.5<t<length+.5 and across<(a['width']+b['width'])*.35 and abs(z-midpoint[2])<.35)


def detect_stairs(points, options=None):
    """点群の踏み面と傾斜から階段・踊り場候補を検出する。"""
    options=dict(DEFAULTS,**(options or {}))
    if not 3<=options['min_steps']<=20 or not .2<=options['min_width']<=options['max_width']<=8:
        raise ValueError('階段検出の段数・幅の範囲を確認してください')
    if not .1<=options['min_rise']<=5 or not 0<=options['min_confidence']<=1:
        raise ValueError('階段検出の高さ・信頼度を確認してください')
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3:
        raise ValueError('XYZ点群が必要です')
    points=points[np.isfinite(points).all(axis=1)]
    if len(points)<50:
        return [],[],dict(count=0,reason='点数が不足しています',sample_count=len(points))
    voxel=.07
    _,ids=np.unique(np.floor(points/voxel).astype(np.int64),axis=0,return_index=True)
    sampled=points[ids]
    reduced_sampling=len(sampled)>300000
    if reduced_sampling:
        # Deterministic cap, with explicit diagnostics for reduced coverage.
        sampled=sampled[np.random.default_rng(0).choice(len(sampled),300000,replace=False)]
    if len(sampled)<50:
        return [],[],dict(count=0,reason='異なる座標の点が不足しています',sample_count=len(sampled))
    tree=cKDTree(sampled)
    normals,planar=_normals(sampled,tree,50)
    fine,flat=_normals(sampled,tree,12)
    options['_horizontal']=sampled[flat&(fine[:,2]>.94)]
    candidates=[]
    selections=[planar&(normals[:,2]>.4)&(normals[:,2]<.98)]
    azimuth=np.arctan2(normals[:,1],normals[:,0])
    # Separate shallow inclines by direction so opposite flights cannot join
    # through a landing or an almost-horizontal floor edge.
    for heading in np.arange(-math.pi,math.pi,math.pi/8):
        difference=np.angle(np.exp(1j*(azimuth-heading)))
        selections.append(planar&(normals[:,2]>.96)&(normals[:,2]<.995)&(np.abs(difference)<math.pi/8))
    for inclined in selections:
        slope_points=sampled[inclined]
        for ids in _components(slope_points,normals[inclined],radius=.65,minimum=30):
            seed=slope_points[ids]
            if np.ptp(seed[:,2])<options['min_rise']:
                continue
            candidate=_candidate(sampled,seed,options,'inclined_treads')
            if candidate is not None:
                candidates.append(candidate)
    # Fine-scale patches recover broad treads whose interiors have no inclined normals.
    horizontal=sampled[flat&(fine[:,2]>.86)]
    patches=[]
    floor_candidates=[]
    for ids in _components(horizontal,radius=.21,height_limit=.055,minimum=12):
        q=horizontal[ids]
        if len(q)>400 and np.prod(np.ptp(q[:,:2],axis=0))>15 and np.ptp(q[:,2])<1.2:
            floor_candidates.append(float(np.median(q[:,2])))
        if np.ptp(q[:,2])>.2:
            continue
        center=np.median(q,axis=0)
        vals,vec=np.linalg.eigh(np.cov(q[:,:2].T))
        projections=(q[:,:2]-center[:2])@vec
        size=np.ptp(projections,axis=0)
        # Small landings are often split into sparse PCD components and never
        # reach the large-area floor threshold above. Keep broad, nearly square
        # horizontal patches as intermediate floor levels; ordinary treads are
        # too narrow/deep to pass both dimensions and area limits.
        if (len(q)>=40 and size[0]>=.8 and size[1]>=.8
                and size[0]*size[1]>=1.0 and np.ptp(q[:,2])<=.08):
            floor_candidates.append(float(np.median(q[:,2])))
        if .3<size[1]<options['max_width'] and .06<size[0]<1.6:
            patches.append((center,q,vec[:,1],size))
    patches.sort(key=lambda p:float(p[0][2]))
    centers=np.array([p[0] for p in patches])
    if len(patches)>2:
        neighbors=cKDTree(centers).query_ball_point(centers,2.)
        for i,patch in enumerate(patches):
            for j in neighbors[i]:
                delta=centers[j]-centers[i]
                run=np.linalg.norm(delta[:2])
                if not .08<delta[2]<.32 or not .12<run<1.6:
                    continue
                direction=delta[:2]/run
                if abs(direction@patch[2])>.55:
                    continue
                chain=[i,j]
                while True:
                    last=chain[-1]
                    choices=[]
                    for k in neighbors[last]:
                        d=centers[k]-centers[last]
                        along=d[:2]@direction
                        across=abs(d[:2]@np.array([-direction[1],direction[0]]))
                        if .07<d[2]<.34 and .1<along<1.6 and across<.35 and abs(d[2]-delta[2])<.08 and abs(along-run)<max(.15,run*.5):
                            choices.append((abs(along-run)+across,k))
                    if not choices:
                        break
                    chain.append(min(choices)[1])
                if len(chain)<options['min_steps']:
                    continue
                seed=np.concatenate([patches[k][1] for k in chain])
                candidate=_candidate(sampled,seed,options,'tread_chain',confidence=.85)
                if candidate is not None:
                    candidates.append(candidate)
    # Prefer the most complete measured flight; suppress fragments and duplicates.
    candidates.sort(key=lambda c:(c['upper_landing'][2]-c['lower_landing'][2])*c['detection']['confidence'],reverse=True)
    stairs=[]
    for candidate in candidates:
        if not any(_overlap(candidate,other) or _overlap(other,candidate) for other in stairs):
            candidate.update(id=f'auto_stair_{len(stairs)+1}',annotation_source='pcd_auto')
            stairs.append(candidate)
    # Join collinear fragments across a short scan gap, but not switchback flights.
    changed=True
    while changed:
        changed=False
        for i,a in enumerate(stairs):
            for j,b in enumerate(stairs):
                if i==j:
                    continue
                a0,a1=np.asarray(a['lower_landing']),np.asarray(a['upper_landing'])
                b0,b1=np.asarray(b['lower_landing']),np.asarray(b['upper_landing'])
                da=a1[:2]-a0[:2];da/=np.linalg.norm(da)
                db=b1[:2]-b0[:2];db/=np.linalg.norm(db)
                gap=b0-a1
                if (da@db>.97 and -.1<gap[:2]@da<.9 and abs(gap[2])<.3
                        and abs(gap[:2]@np.array([-da[1],da[0]]))<.3
                        and abs(a['width']-b['width'])<.5):
                    a['upper_landing']=b['upper_landing']
                    a['width']=min(a['width'],b['width'])
                    a['detection']['estimated_steps']+=b['detection']['estimated_steps']
                    a['detection']['merged_fragments']=a['detection'].get('merged_fragments',1)+1
                    stairs.pop(j)
                    changed=True
                    break
            if changed:
                break
    # Adjacent tread tops can form several nearby peaks. Cluster them so they
    # do not become separate floors; a real intermediate landing is well apart
    # from its neighboring treads and remains as its own level.
    level_clusters=[]
    for z in sorted(floor_candidates):
        if level_clusters and z-level_clusters[-1][-1]<=.45:
            level_clusters[-1].append(float(z))
        else:
            level_clusters.append([float(z)])
    floor_candidates=[float(np.median(cluster)) for cluster in level_clusters]
    report=dict(count=len(stairs),sample_count=len(sampled),source_count=len(points),
                reason='連続踏み面と傾斜方向から検出' if stairs else '条件を満たす階段を検出できませんでした。点群表示と検出条件を確認してください。',
                reduced_sampling=reduced_sampling,
                floor_candidates=sorted({round(float(z),2) for z in floor_candidates}),
                stair_count=sum(s['detection']['kind']=='stairs' for s in stairs),
                ramp_count=sum(s['detection']['kind']=='ramp' for s in stairs))
    # Recover a measured horizontal patch at each supported flight end. Pairing
    # flights first fails on switchbacks when the detected endpoints are a metre
    # apart, while pairing distant flights creates huge, unrelated floor pieces.
    landings=[]
    for stair in stairs:
        lower=np.asarray(stair['lower_landing'],float)
        upper=np.asarray(stair['upper_landing'],float)
        direction=upper[:2]-lower[:2]
        direction/=max(np.linalg.norm(direction),1e-9)
        side=np.array([-direction[1],direction[0]])
        for key in ('lower_landing','upper_landing'):
            endpoint=np.asarray(stair[key],float)
            rel=horizontal[:,:2]-endpoint[:2]
            radius=np.linalg.norm(rel,axis=1)
            along=rel@direction
            across=rel@side
            # A lower landing belongs before the first riser; an upper landing
            # belongs beyond the last riser. Without this directional gate, a
            # same-height tread or a nearby opposite-side patch could be used
            # as the landing and appear reversed along the flight.
            if key=='lower_landing':
                outside=(along>=-1.0)&(along<=.25)
            else:
                outside=(along>=-.25)&(along<=1.0)
            outside &= np.abs(across)<=float(stair['width'])/2+.35
            nearby=horizontal[(radius<=1.15)&outside&(np.abs(horizontal[:,2]-endpoint[2])<=.30)]
            if len(nearby)<20:
                continue
            z=float(np.median(nearby[:,2]))
            if abs(z-endpoint[2])>.25:
                continue
            try:
                hull=ConvexHull(nearby[:,:2])
            except Exception:
                continue
            if hull.volume>6 or hull.volume<.3:
                continue
            polygon=nearby[hull.vertices].copy();polygon[:,2]=z
            if any(abs(l['elevation']-z)<.08 and
                   np.linalg.norm(np.mean(np.asarray(l['vertices']),axis=0)[:2]-np.mean(polygon,axis=0)[:2])<.65
                   for l in landings):
                continue
            landings.append(dict(id=f'auto_landing_{len(landings)+1}',vertices=polygon.tolist(),
                                 elevation=z,annotation_source='pcd_auto'))
    return stairs,landings,report


def apply_detection(points, metadata, settings):
    """Replace only generated annotations; keep manual stairs and floor definitions."""
    result=deepcopy(metadata)
    detected,landings,report=detect_stairs(points,result.get('stair_detection'))
    if result.get('floors_source')=='pcd_auto':
        # Replace generated hierarchy levels on each detection pass. Keeping
        # stale auto floors made removed/moved candidates accumulate in YAML.
        result['floors']=[f for f in result.get('floors',[])
                          if f.get('annotation_source')!='pcd_auto']
        for z in report.get('floor_candidates',[]):
            if all(abs(float(f['elevation'])-z)>.45 for f in result['floors']):
                fid=f'auto_floor_{len(result["floors"])+1}'
                while any(f['id']==fid for f in result['floors']):
                    fid+='_detected'
                result['floors'].append(dict(id=fid,elevation=z,
                                             reconstruction={'role':'floor'},
                                             annotation_source='pcd_auto',
                                             detected_surface='horizontal_landing_or_floor'))
    manual=[s for s in result.get('stairs',[]) if s.get('annotation_source')!='pcd_auto']
    stairs=[s for s in detected if not any(_overlap(s,m) or _overlap(m,s) for m in manual)]
    used={s['id'] for s in manual}
    for i,stair in enumerate(stairs):
        name=f'auto_stair_{i+1}'
        while name in used:
            name+='_detected'
        stair['id']=name;used.add(name)
        for key,ref in [('lower_landing','lower_floor'),('upper_landing','upper_floor')]:
            candidates=[f for f in result['floors'] if abs(float(f['elevation'])-stair[key][2])<.2]
            if candidates:
                stair[ref]=min(candidates,key=lambda f:abs(float(f['elevation'])-stair[key][2]))['id']
    result['stairs']=manual+stairs
    result['landings']=[l for l in result.get('landings',[]) if l.get('annotation_source')!='pcd_auto']
    for landing in landings:
        z=float(landing['elevation'])
        nearest=min(result['floors'],key=lambda f:abs(float(f['elevation'])-z))
        # Only reuse a story plane when it really matches this measured patch.
        # Otherwise give the landing its own plane so it cannot float at the
        # nearest floor's elevation.
        if abs(float(nearest['elevation'])-z)>.06:
            nearest=next((f for f in result['floors']
                          if f.get('reconstruction',{}).get('role')=='landing'
                          and abs(float(f['elevation'])-z)<=.03),None)
        if nearest is None or (abs(float(nearest['elevation'])-z)>.06):
            fid=landing['id']+'_floor'
            nearest=dict(id=fid,elevation=z,reconstruction={'role':'landing'},annotation_source='pcd_auto')
            result['floors'].append(nearest)
        landing['floor']=nearest['id']
        result['landings'].append(landing)
    report['detected_count']=report['count']
    report['added_count']=len(stairs)
    report['manual_count']=len(manual)
    report['stair_count']=sum(s['detection']['kind']=='stairs' for s in stairs)
    report['ramp_count']=sum(s['detection']['kind']=='ramp' for s in stairs)
    result['stair_detection_report']=report
    result['stair_detection']=dict(DEFAULTS,**result.get('stair_detection',{}))
    return result
