"""Transparent, reviewable anatomical priors. Does not claim soft-tissue segmentation."""
import numpy as np
from scipy import ndimage
from .common import require


def fit_plane(xy, z):
    a=np.column_stack([xy,np.ones(len(xy))]); keep=np.ones(len(z),bool)
    for _ in range(5):
        coef=np.linalg.lstsq(a[keep],z[keep],rcond=None)[0]
        r=z-a@coef; med=np.median(r); mad=np.median(abs(r-med))+.05
        keep=abs(r-med)<3*1.4826*mad
    return coef


def zplane(plane, xy):
    return np.asarray(xy)@np.asarray(plane)[:2]+plane[2]


def surface_seed_planes(mesh,center,radii):
    """Facing surface rays work when oblique voxels have no vertical columns."""
    unit=np.linspace(-.6,.6,23)
    uv=np.array([(u,v) for u in unit for v in unit if u*u+v*v<=.6**2])
    xy=np.asarray(center)+uv*np.asarray(radii)
    origins=np.c_[xy,np.full(len(xy),mesh.bounds[1,2]+2.)]
    hits,rays,faces=mesh.ray.intersects_location(origins,np.tile([0.,0.,-1.],(len(xy),1)),multiple_hits=True)
    low=np.full(len(xy),np.inf);high=np.full(len(xy),-np.inf)
    inferior=mesh.face_normals[faces,2]<-.1;superior=mesh.face_normals[faces,2]>.1
    np.minimum.at(low,rays[inferior],hits[inferior,2]);np.maximum.at(high,rays[superior],hits[superior,2])
    valid=np.isfinite(low)&np.isfinite(high)&(high-low>5.)
    require(valid.sum()>=80,'Oblique-image endplate rays have insufficient central body support')
    return fit_plane(xy[valid],low[valid]),fit_plane(xy[valid],high[valid]),int(valid.sum())


def validate(anatomy,levels):
    require(anatomy.get('coordinate_system')=='NIfTI RAS millimetres','Geometry override must use NIfTI RAS millimetres')
    require(set(anatomy['vertebrae'])==set(levels),'Geometry override vertebral levels do not match configuration')
    expected=[u+'_'+l for u,l in zip(levels[:-1],levels[1:])]
    require([d['name'] for d in anatomy['discs']]==expected,'Geometry override must contain consecutive configured discs')
    for d in anatomy['discs']:
        for key in ['center_xy','radii_xy','bottom_plane','top_plane']:
            values=np.asarray(d[key],float)
            require(values.shape==((2,) if key in ['center_xy','radii_xy'] else (3,)) and np.isfinite(values).all(),'Invalid geometry field: '+key)
        require(np.all(np.array(d['radii_xy'])>5),'Disc radii must exceed 5 mm')
        require(.1<d['nucleus_radius_fraction']<.95,'Invalid nucleus size')
        require(.1<=d['endplate_thickness_mm']<=2.,'Invalid endplate thickness')
        if 'bottom_surface' in d:
            from .components import levels
            from .disc_footprint import outline
            xy=outline(d)
            low,high=levels(d,xy,'annulus')
            require(np.isfinite(low).all() and np.isfinite(high).all() and np.min(high-low)>.3,'Fitted disc surfaces cross or cartilage consumes the gap')
        else:
            bottom,top=profiles(d,'annulus')
            require(np.min(top[:,2]-bottom[:,2])>.3,'Disc planes cross or cartilage consumes the entire gap')
    return anatomy


def infer(bones,cfg):
    anatomy={'coordinate_system':'NIfTI RAS millimetres', 'method':'anterior body footprint and robust facing-plane fit; soft tissues are geometric priors', 'vertebrae':{},'discs':[]}
    for level, bone in bones.items():
        p=bone['points']; zmid=np.median(p[:,2])
        central=p[abs(p[:,2]-zmid)<2.0]
        # Disconnect thin pedicles in an axial section; select the most anterior sizeable component.
        xy0=central[:,:2].min(0); ij=np.rint((central[:,:2]-xy0)/.8).astype(int)
        im=np.zeros(tuple(ij.max(0)+1),bool);im[tuple(ij.T)]=True
        # Exclude the posterior arch before footprint fitting. The spinal canal must
        # never be filled by the inferred disc ellipse.
        split_y=(p[:,1].min()+p[:,1].max())/2
        im[:,xy0[1]+np.arange(im.shape[1])*.8 < split_y]=False
        im=ndimage.binary_closing(np.pad(im,2),iterations=1)[2:-2,2:-2]
        im=ndimage.binary_fill_holes(im); im=ndimage.binary_opening(im,iterations=3)
        cc,n=ndimage.label(im); groups=[]
        for k in range(1,n+1):
            q=np.argwhere(cc==k)
            if len(q)>80: groups.append(q)
        require(groups,level+': cannot identify vertebral body')
        q=max(groups,key=lambda a:a[:,1].mean())*.8+xy0
        center=np.mean(q,axis=0)
        radii=(np.percentile(q,98,axis=0)-np.percentile(q,2,axis=0))/2+2.4
        anterior=q[q[:,1]>=np.median(q[:,1])]
        center[0]=np.median(anterior[:,0])
        radii[0]=(np.percentile(anterior[:,0],98)-np.percentile(anterior[:,0],2))/2+2.4
        require(np.all(radii>8),level+': implausible body footprint')
        radial=np.sum(((p[:,:2]-center)/radii)**2,axis=1)
        body=p[radial<.65**2]
        # Ray endpoints on the original image XY lattice.
        xy,inv=np.unique(np.round(body[:,:2],4),axis=0,return_inverse=True)
        low=np.full(len(xy),np.inf);high=np.full(len(xy),-np.inf)
        np.minimum.at(low,inv,body[:,2]);np.maximum.at(high,inv,body[:,2])
        counts=np.bincount(inv);column_median=float(np.median(counts))
        plane_method='original voxel XY column endpoints';surface_rays=None
        if column_median<3:
            inferior,superior,surface_rays=surface_seed_planes(bone['mesh'],center,radii)
            plane_method='central facing-surface RAS rays; oblique voxel columns unavailable'
        else:inferior=fit_plane(xy,low);superior=fit_plane(xy,high)
        anatomy['vertebrae'][level]={'center_xy':center.tolist(),'radii_xy':radii.tolist(), 'inferior_plane':inferior.tolist(),'superior_plane':superior.tolist(),'centroid':p.mean(0).tolist(),
            'seed_plane_method':plane_method,'median_samples_per_voxel_column':column_median,'central_surface_ray_count':surface_rays}
    levels=list(bones)
    for upper,lower in zip(levels[:-1],levels[1:]):
        u=anatomy['vertebrae'][upper];l=anatomy['vertebrae'][lower]
        c=(np.array(u['center_xy'])+np.array(l['center_xy']))/2
        r=np.minimum(u['radii_xy'],l['radii_xy'])*cfg.get('disc_radius_scale',.90)
        bottom=np.array(l['superior_plane']);top=np.array(u['inferior_plane'])
        th=np.linspace(0,2*np.pi,49)[:-1];xy=c+r*np.column_stack([np.cos(th),np.sin(th)])
        gap=zplane(top,xy)-zplane(bottom,xy)
        t=cfg.get('endplate_thickness_mm',.8)
        require(gap.min()>2*t+.5, upper+'_'+lower+': gap too narrow or planes cross; review landmarks')
        require(gap.max()<25,upper+'_'+lower+': gap implausibly large')
        anatomy['discs'].append({'name':upper+'_'+lower,'upper':upper,'lower':lower,'center_xy':c.tolist(),'radii_xy':r.tolist(), 'bottom_plane':bottom.tolist(),'top_plane':top.tolist(),'endplate_thickness_mm':t, 'nucleus_radius_fraction':np.sqrt(cfg.get('nucleus_area_fraction',.4)), 'gap_min_mm':gap.min(),'gap_max_mm':gap.max(),'source':'inferred_geometry_requires_review'})
    return anatomy


def profiles(disc,kind,cut=False):
    if 'bottom_surface' in disc:
        from .components import sections
        return sections(disc,kind,cut)
    c=np.array(disc['center_xy']);r=np.array(disc['radii_xy'])
    lo=np.array(disc['bottom_plane']);hi=np.array(disc['top_plane']);t=disc['endplate_thickness_mm']
    if kind=='endplate_lower': hi=lo.copy();hi[2]+=t
    elif kind=='endplate_upper': lo=hi.copy();lo[2]-=t
    else: lo[2]+=t;hi[2]-=t
    if kind=='nucleus' or cut: r*=disc['nucleus_radius_fraction']
    if cut:lo[2]-=.2;hi[2]+=.2
    theta=np.linspace(0,2*np.pi,49)
    xy=c+r*np.column_stack([np.cos(theta),np.sin(theta)])
    xy[-1]=xy[0]
    return [np.column_stack([xy,zplane(p,xy)]) for p in [lo,hi]]
