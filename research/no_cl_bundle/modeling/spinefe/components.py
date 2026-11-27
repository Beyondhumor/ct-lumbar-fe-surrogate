"""Build CAD components on an explicitly supplied set of smoothed bone surfaces.

Soft tissues are geometric estimates. Surface fitting and ligament location do not
constitute patient-specific soft-tissue segmentation or anatomical validation.
"""
import numpy as np
from functools import lru_cache
from .common import require


POWERS=[(i,j) for total in range(5) for i in range(total+1) for j in [total-i]]


def evaluate(field,xy):
    q=(np.asarray(xy)-np.asarray(field['center_xy']))/np.asarray(field['radii_xy'])
    if field.get('basis')=='thin_plate_spline':
        interpolation=_interpolator(tuple(map(tuple,field['uv_knots'])),tuple(field['z_knots']),field['smoothing'])
        return interpolation(q)
    return np.column_stack([q[:,0]**i*q[:,1]**j for i,j in POWERS])@np.asarray(field['coefficients'])


@lru_cache(maxsize=16)
def _interpolator(xy,z,smoothing):
    from scipy.interpolate import RBFInterpolator
    return RBFInterpolator(np.asarray(xy),np.asarray(z),kernel='thin_plate_spline',smoothing=smoothing)


def ray_heights(mesh,xy,side,plane,selection='near_plane'):
    z0=mesh.bounds[1,2]+2 if side=='superior' else mesh.bounds[0,2]-2
    direction=[0,0,-1] if side=='superior' else [0,0,1]
    origins=np.column_stack([xy,np.full(len(xy),z0)])
    hits,ray,faces=mesh.ray.intersects_location(origins,np.tile(direction,(len(xy),1)),multiple_hits=True)
    hits=np.asarray(hits).reshape(-1,3);ray=np.asarray(ray,dtype=int);faces=np.asarray(faces,dtype=int)
    # A seed plane can be closer to the opposite endplate of a wedge-shaped
    # vertebra. Reject inward-facing ray exits before choosing the near-plane
    # intersection; otherwise one fitted surface can jump between endplates.
    facing=mesh.face_normals[faces,2]*(1 if side=='superior' else -1)>1e-6
    hits=hits[facing];ray=ray[facing]
    expected=xy@np.asarray(plane)[:2]+plane[2];z=np.full(len(xy),np.nan)
    require(selection in ('near_plane','exterior_facing'),'Unknown facing-ray selection')
    order=np.argsort(abs(hits[:,2]-expected[ray]) if selection=='near_plane' else (-hits[:,2] if side=='superior' else hits[:,2]))
    _,first=np.unique(ray[order],return_index=True)
    chosen=order[first];distance=abs(hits[chosen,2]-expected[ray[chosen]])
    if selection=='near_plane':chosen=chosen[distance<5.]
    z[ray[chosen]]=hits[chosen,2]
    return z


def support_heights(mesh,xy,side,plane,exterior_consistent=False):
    z=ray_heights(mesh,xy,side,plane)
    if exterior_consistent:
        exterior=ray_heights(mesh,xy,side,plane,'exterior_facing')
        z[~np.isfinite(exterior)|(np.abs(z-exterior)>=1.)]=np.nan
    return z


def common_footprint(disc,anatomy,bones):
    """Largest candidate ellipse within the shared anterior body endplate aperture.

    Original voxel footprints may include the posterior canal/pedicle aperture.
    Restrict the actual ray-hit overlap before fitting any soft tissue.
    """
    from scipy import ndimage
    center=np.array(disc['center_xy']);radius=np.array(disc['radii_xy']);h=.6
    low=center-radius*1.15;high=center+radius*1.15+[0,7]
    shape=np.ceil((high-low)/h).astype(int)+1
    ij=np.indices(shape).reshape(2,-1).T;xy=low+ij*h
    guard=disc.get('exterior_consistent_support',False)
    lo=support_heights(bones[disc['lower']]['mesh'],xy,'superior',anatomy['vertebrae'][disc['lower']]['superior_plane'],guard)
    hi=support_heights(bones[disc['upper']]['mesh'],xy,'inferior',anatomy['vertebrae'][disc['upper']]['inferior_plane'],guard)
    mask=(np.isfinite(lo)&np.isfinite(hi)&(hi-lo>2*disc['endplate_thickness_mm']+.5)).reshape(tuple(shape))
    labels,n=ndimage.label(mask);sizes=np.bincount(labels.ravel());sizes[0]=0
    require(n>0,'No common facing-bone footprint')
    mask=labels==sizes.argmax()
    mask=ndimage.binary_erosion(mask,iterations=1)
    u=np.linspace(-.98,.98,25);uv=np.array([(x,y) for x in u for y in u if x*x+y*y<.98**2])
    theta=np.arange(96)*2*np.pi/96;uv=np.vstack([uv,np.column_stack([np.cos(theta),np.sin(theta)])])
    candidates=[]
    for dx in [-1.,0.,1.]:
        for dy in np.arange(0,7.01,.5):
            c=center+[dx,dy]
            for sx in [1.,.95,.9]:
                for sy in np.arange(.65,1.001,.025):
                    r=radius*[sx,sy];idx=np.rint((c+uv*r-low)/h).astype(int)
                    if np.any(idx<0) or np.any(idx>=shape):continue
                    coverage=mask[tuple(idx.T)].mean()
                    if coverage==1.:candidates.append((np.prod(r),-.01*(dx*dx+dy*dy),c,r,coverage))
    search_method='original bounded centre search'
    if not candidates:
        # Oblique endplates can shift their shared aperture in BOTH X and Y.
        # Use centres derived from the measured aperture instead of only a
        # fixed +/-1 mm X and positive-Y translation. Keep all support and
        # minimum area gates; lateral contour fitting still follows bone rims.
        coords=low+np.argwhere(mask)*h
        peak=low+np.array(np.unravel_index(np.argmax(ndimage.distance_transform_edt(mask)),mask.shape))*h
        bases=[center,coords.mean(0),peak]
        for base in bases:
            for dx in [-2.,0.,2.]:
                for dy in [-2.,0.,2.]:
                    c=base+[dx,dy]
                    if np.linalg.norm((c-center)/radius)>.5:continue
                    for sx in [1.,.95,.9,.85,.8]:
                        for sy in np.arange(.65,1.001,.025):
                            r=radius*[sx,sy]
                            if np.prod(r)/np.prod(radius)<=.6:continue
                            idx=np.rint((c+uv*r-low)/h).astype(int)
                            if np.any(idx<0) or np.any(idx>=shape):continue
                            if np.all(mask[tuple(idx.T)]):
                                candidates.append((np.prod(r),-.01*np.sum((c-center)**2),c,r,1.))
        search_method='shared-aperture centroid and distance-ridge centre fallback'
    require(candidates,disc['name']+': Cannot fit a safe common disc footprint')
    best=max(candidates,key=lambda v:(v[0],v[1]));_,_,c,r,coverage=best
    require(np.prod(r)/np.prod(radius)>.6,'Common disc footprint is too small; manual anatomical review required')
    disc['footprint_fit']={'initial_center_xy':center.tolist(),'initial_radii_xy':radius.tolist(),
                           'shared_surface_coverage':coverage,'area_ratio_to_initial':np.prod(r)/np.prod(radius),
                           'method':'largest candidate ellipse inside shared body-endplate ray-hit aperture; excludes posterior canal',
                           'centre_search_method':search_method,'seed_center_displacement_mm':float(np.linalg.norm(c-center)),
                           'exterior_consistent_support':bool(guard)}
    disc['center_xy']=c.tolist();disc['radii_xy']=r.tolist()


def _fit_facing_candidate(mesh,center,radii,side,plane,disc=None,selection='near_plane'):
    from scipy.interpolate import RBFInterpolator
    grid=np.linspace(-.98,.98,25)
    uv=np.array([(u,v) for u in grid for v in grid if u*u+v*v<.98**2])
    theta=np.arange(96)*2*np.pi/96
    uv=np.vstack([uv,np.column_stack([np.cos(theta),np.sin(theta)])])
    xy=center+uv*radii
    if disc is not None and 'footprint_rows_y_left_right' in disc:
        from .disc_footprint import samples
        xy=samples(disc);uv=(xy-center)/radii
    z=ray_heights(mesh,xy,side,plane,selection)
    valid=np.isfinite(z)
    require(valid.mean()>.95,f'Facing bone surface covers {valid.mean():.1%} of proposed disc footprint (<95%)')
    ids=np.flatnonzero(valid);rng=np.random.default_rng(19);order=rng.permutation(ids)
    test=order[:len(order)//5];train=order[len(order)//5:];smoothing=.002
    trial=RBFInterpolator(uv[train],z[train],kernel='thin_plate_spline',smoothing=smoothing)
    residual=np.abs(z[test]-trial(uv[test]))
    require(np.percentile(residual,95)<1.,f'Facing-surface holdout fit P95 {np.percentile(residual,95):.3f} mm exceeds 1 mm')
    field={'center_xy':center.tolist(),'radii_xy':radii.tolist(),'uv_knots':uv[valid].tolist(),'z_knots':z[valid].tolist(),
           'basis':'thin_plate_spline','smoothing':smoothing,'ray_selection':selection,
           'fit':{'ray_count':len(xy),'hit_fraction':valid.mean(),'holdout_count':len(test),
                  'evaluation':'deterministic 20% held-out ray intersections, before refitting all valid knots',
                  'mean_abs_error_mm':residual.mean(),'p95_abs_error_mm':np.percentile(residual,95),'max_abs_error_mm':residual.max()}}
    return field


def fit_facing(mesh,center,radii,side,plane,disc=None):
    """Keep successful fits, but reject sparse-sample bridges between terraces.

    Near-plane selection can jump to an outward-facing terrace above the true
    inferior face (CT25). Dense distance checks catch the interpolated bridge;
    an exterior-facing-ray candidate then follows the actual outer endplate.
    """
    import trimesh
    from .disc_footprint import samples
    xy=samples(disc,61,47) if disc is not None else center+np.array([(u,v) for u in np.linspace(-.98,.98,51) for v in np.linspace(-.98,.98,51) if u*u+v*v<.98**2])*radii
    exterior=ray_heights(mesh,xy,side,plane,'exterior_facing');exterior_valid=np.isfinite(exterior)
    attempts=[]
    for selection in ['near_plane','exterior_facing']:
        attempt={'ray_selection':selection,'dense_checks':[]};attempts.append(attempt)
        try:field=_fit_facing_candidate(mesh,center,radii,side,plane,disc,selection)
        except ValueError as error:attempt['rejected']=str(error);continue
        for refinement in range(4 if selection=='exterior_facing' else 1):
            prediction=evaluate(field,xy)
            _,distance,_=trimesh.proximity.closest_point(mesh,np.c_[xy,prediction])
            # An inner outward-facing terrace is still at zero unsigned bone
            # distance. Compare to the FIRST exterior-facing ray hit as well,
            # otherwise a perfectly fitted inner shelf can put disc in bone.
            exterior_error=np.abs(prediction-exterior)
            check={'samples':len(xy),'refinement':refinement,'p95_distance_mm':float(np.percentile(distance,95)),
                   'max_distance_mm':float(distance.max()),'exterior_ray_hit_fraction':float(exterior_valid.mean()),
                   'exterior_ray_p95_z_error_mm':float(np.percentile(exterior_error[exterior_valid],95)) if exterior_valid.any() else None,
                   'exterior_ray_max_z_error_mm':float(exterior_error[exterior_valid].max()) if exterior_valid.any() else None};attempt['dense_checks'].append(check)
            if exterior_valid.all() and np.isfinite(distance).all() and check['p95_distance_mm']<.4 and check['max_distance_mm']<1. and check['exterior_ray_max_z_error_mm']<1.:
                field['fit']['dense_surface_fit']=check;field['fit']['candidate_attempts']=attempts
                return field
            if selection!='exterior_facing' or refinement==3:break
            truth=exterior;valid=exterior_valid
            error=np.where(valid,np.abs(prediction-truth),-1.)
            ids=np.argsort(error)[-80:];ids=ids[error[ids]>.25]
            if not len(ids):break
            knots=np.vstack([np.asarray(field['uv_knots']),(xy[ids]-center)/radii])
            heights=np.r_[field['z_knots'],truth[ids]];knots,unique=np.unique(knots,axis=0,return_index=True)
            field['uv_knots']=knots.tolist();field['z_knots']=heights[unique].tolist()
        attempt['rejected']='dense bone-distance P95 >=0.4 mm, max >=1 mm, exterior first-hit z error >=1 mm, or unsupported exterior ray'
    raise ValueError(f'{side}: endplate surface fitting failed dense bone-distance validation: {attempts}')


def fit_disc_surfaces(anatomy,bones):
    from copy import deepcopy
    for d in anatomy['discs']:
        original=deepcopy(d);attempts=[]
        for guard in [False,True]:
            candidate=deepcopy(original)
            if guard:candidate['exterior_consistent_support']=True
            d.clear();d.update(candidate)
            try:
                _fit_disc_surface(d,anatomy,bones)
                attempts.append({'exterior_consistent_support':guard,'status':'passed'})
                d['disc_fit_attempts']=attempts
                break
            except ValueError as error:
                attempts.append({'exterior_consistent_support':guard,'status':'rejected','reason':str(error)})
                d['disc_fit_attempts']=attempts
                if guard:raise
    anatomy['method']='shared body-endplate footprint and thin-plate spline fit to actual smoothed facing bone surfaces'
    return anatomy


def _fit_disc_surface(d,anatomy,bones):
        common_footprint(d,anatomy,bones)
        from .disc_footprint import expand_lateral,samples
        expand_lateral(d,anatomy,bones)
        center=np.array(d['center_xy']);radii=np.array(d['radii_xy'])
        d['bottom_surface']=fit_facing(bones[d['lower']]['mesh'],center,radii,'superior',anatomy['vertebrae'][d['lower']]['superior_plane'],d)
        d['top_surface']=fit_facing(bones[d['upper']]['mesh'],center,radii,'inferior',anatomy['vertebrae'][d['upper']]['inferior_plane'],d)
        u=np.linspace(-1,1,81);uv=np.array([(x,y) for x in u for y in u if x*x+y*y<=1])
        xy=samples(d,81,61)
        gaps=evaluate(d['top_surface'],xy)-evaluate(d['bottom_surface'],xy)
        require(gaps.min()>2*d['endplate_thickness_mm']+.5,f'{d["name"]}: fitted minimum gap {gaps.min():.3f} mm leaves insufficient disc height at {xy[gaps.argmin()]}')
        d['fitted_gap_min_mm']=gaps.min();d['fitted_gap_max_mm']=gaps.max()
        d['profile_sections']=25;d['profile_samples']=25;d['cap_angle_radians']=.1
        d['geometry_method']='sagittal planar closed sections with thin-plate spline facing-bone surfaces'
        d['source']='smoothed_bone_fitted_geometry_requires_anatomical_review'


def levels(disc,xy,kind,cut=False):
    lower=evaluate(disc['bottom_surface'],xy);upper=evaluate(disc['top_surface'],xy)
    t=disc['endplate_thickness_mm']
    if kind=='endplate_lower':upper=lower+t
    elif kind=='endplate_upper':lower=upper-t
    else:lower=lower+t;upper=upper-t
    if cut:lower-=1.;upper+=1.
    return lower,upper


def sections(disc,kind,cut=False):
    """Every closed cross-section lies on one Y=constant plane for SolidWorks."""
    center=np.array(disc['center_xy']);radius=np.array(disc['radii_xy'])
    if kind=='nucleus' or cut:radius=radius*disc['nucleus_radius_fraction']
    if cut:
        # The cavity is a vertical ellipse. A two-profile through cut is more
        # stable than a 25-profile lofted cut following both curved endplates.
        from .disc_footprint import outline
        xy=outline(disc,disc['nucleus_radius_fraction'],65)
        low,high=levels(disc,xy,'nucleus')
        return [np.column_stack([xy,np.full(len(xy),z)]) for z in [low.min()-2,high.max()+2]]
    result=[]
    # Sine distribution resolves narrow elliptical end caps without degenerate sections.
    cap=float(disc.get('cap_angle_radians',.08))
    us=np.sin(np.linspace(-np.pi/2+cap,np.pi/2-cap,disc.get('profile_sections',25)))
    for u in us:
        from .disc_footprint import bounds
        y=center[1]+u*radius[1]
        left,right=bounds(disc,y,disc['nucleus_radius_fraction'] if kind=='nucleus' else 1.)
        x=np.linspace(left,right,disc.get('profile_samples',25))
        xy=np.column_stack([x,np.full(len(x),y)])
        low,high=levels(disc,xy,kind,cut)
        require(np.min(high-low)>.05,'Collapsed tissue section')
        bottom=np.column_stack([xy,low]);top=np.column_stack([xy[::-1],high[::-1]])
        p=np.vstack([bottom,top,bottom[:1]])
        result.append(p)
    return result


def expected_volume(disc,kind):
    # High-order polar quadrature of the curved top/bottom surfaces.
    def integrate(scale):
        from numpy.polynomial.legendre import leggauss
        if 'footprint_rows_y_left_right' in disc:
            from .disc_footprint import bounds
            q,w=leggauss(100);c=np.array(disc['center_xy']);r=np.array(disc['radii_xy'])
            y=c[1]+r[1]*scale*q;left,right=bounds(disc,y,scale)
            x=(left+right)[:,None]/2+(right-left)[:,None]/2*q[None,:]
            xy=np.c_[x.ravel(),np.repeat(y,len(q))];lo,hi=levels(disc,xy,kind)
            return np.sum((hi-lo).reshape(len(q),len(q))*w[None,:]*w[:,None]*(right-left)[:,None]/2)*r[1]*scale
        r,w=leggauss(30);r=(r+1)/2;w=w/2
        theta=np.arange(120)*2*np.pi/120
        xy=np.stack([np.cos(theta),np.sin(theta)],axis=-1)[None,:,:]*r[:,None,None]
        xy=np.array(disc['center_xy'])+xy*np.array(disc['radii_xy'])*scale
        lo,hi=levels(disc,xy.reshape(-1,2),kind)
        return np.sum((hi-lo).reshape(len(r),len(theta))*r[:,None]*w[:,None])*2*np.pi/len(theta)*np.prod(disc['radii_xy'])*scale**2
    if kind=='nucleus':return integrate(disc['nucleus_radius_fraction'])
    if kind=='annulus':return integrate(1)-integrate(disc['nucleus_radius_fraction'])
    return integrate(1)


def ligament_geometry(anatomy,bones):
    """Heuristic ligament bundles attached to ACTUAL smoothed bone triangles.

    Width/area are unvalidated visualization priors. No claim of segmented
    insertion footprints, physiological slack, or established fibre directions.
    """
    import trimesh
    definitions=[('ALL',0,1.,20.,12.),('PLL',0,-1.,20.,8.),
                 ('LF_L',.5,-1.7,10.,5.),('LF_R',-.5,-1.7,10.,5.),
                 ('ISL',0,-2.3,10.,6.),('SSL',0,-2.8,8.,3.),
                 ('ITL_L',1.8,-1.1,5.,3.),('ITL_R',-1.8,-1.1,5.,3.)]
    ligaments=[]
    for d in anatomy['discs']:
        for name,x,y,area,width in definitions:
            anchors=[];deviation=[]
            for level,side,into in [(d['lower'],'superior',-1.),(d['upper'],'inferior',1.)]:
                bone=bones[level]['mesh'];v=anatomy['vertebrae'][level]
                if name in ('ALL','PLL'):
                    xy=np.array(d['center_xy'])+np.array(d['radii_xy'])*[0,y]
                    field=d['bottom_surface'] if side=='superior' else d['top_surface']
                    z=float(evaluate(field,xy[None,:])[0])+into*2.
                    target=np.r_[xy,z]
                    origin=np.array([[xy[0],bone.bounds[0,1]-2,z]])
                    hits,_,_=bone.ray.intersects_location(origin,np.array([[0,1,0]]),multiple_hits=True)
                    if len(hits):
                        if name=='ALL':target=hits[np.argmax(hits[:,1])]
                        else:target=hits[np.argmin(abs(hits[:,1]-xy[1]))]
                else:
                    xy=np.array(v['center_xy'])+np.array(v['radii_xy'])*[x,y]
                    # Posterior processes do NOT follow the body-endplate plane.
                    # Estimate facing attachment height locally on the real bone
                    # surface; extrapolating the body plane can miss by >20 mm.
                    points=bone.triangles_center;normal=bone.face_normals[:,2]
                    distance_xy=np.linalg.norm(points[:,:2]-xy,axis=1)
                    facing=normal>.15 if side=='superior' else normal<-.15
                    require(np.any(facing),'No facing posterior bone triangles')
                    near=facing & (distance_xy<max(4.,distance_xy[facing].min()+2.))
                    ids=np.flatnonzero(near)
                    zface=np.percentile(points[ids,2],90 if side=='superior' else 10)
                    score=distance_xy[ids]**2+.15*(points[ids,2]-zface)**2
                    chosen=points[ids[np.argmin(score)]]
                    target=np.r_[xy,chosen[2]]
                p,distance,_=trimesh.proximity.closest_point(bone,target[None,:])
                anchors.append(p[0]);deviation.append(float(distance[0]))
            anchors=np.array(anchors);require(np.linalg.norm(anchors[1]-anchors[0])>1,'Collapsed ligament bundle')
            u=np.linspace(0,1,5);path=anchors[0]+u[:,None]*(anchors[1]-anchors[0])
            bulge=np.zeros(3)
            if name=='ALL':bulge[1]=1.2
            elif name=='PLL':bulge[1]=-1.2
            path=path+np.sin(np.pi*u)[:,None]*bulge
            tangents=np.gradient(path,axis=0);tangents/=np.linalg.norm(tangents,axis=1)[:,None]
            profiles=[];theta=np.linspace(0,2*np.pi,25)
            thickness=4*area/(np.pi*width)
            for point,tangent in zip(path,tangents):
                axis=np.array([1.,0,0]);axis-=np.dot(axis,tangent)*tangent
                if np.linalg.norm(axis)<.1:axis=np.cross(tangent,[0.,1.,0.])
                axis/=np.linalg.norm(axis);second=np.cross(tangent,axis)
                ring=point+np.cos(theta)[:,None]*axis*width/2+np.sin(theta)[:,None]*second*thickness/2
                ring[-1]=ring[0];profiles.append(ring)
            ligaments.append({'name':d['name']+'_'+name,'kind':'ligament','type':name.split('_')[0],
                              'disc':d['name'],'levels':[d['lower'],d['upper']],
                              'anchors_ras_mm':anchors.tolist(),'path_ras_mm':path.tolist(),
                              'area_mm2':area,'width_mm':width,'thickness_mm':thickness,
                              'target_snap_distance_mm':deviation,'source':'heuristic bone-surface anchors and unvalidated bundle dimensions; anatomical review required',
                              'posterior_height_method':'local facing bone triangles, not extrapolated body-endplate plane',
                              'profiles':profiles})
    return ligaments
