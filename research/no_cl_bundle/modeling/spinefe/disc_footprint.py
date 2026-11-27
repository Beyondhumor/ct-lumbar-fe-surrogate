"""Closed, row-wise endplate footprints, with legacy ellipse compatibility."""
import numpy as np
from .common import require


def bounds(disc,y,scale=1.):
    y=np.asarray(y);c=np.array(disc['center_xy']);r=np.array(disc['radii_xy'])
    source_y=c[1]+(y-c[1])/scale
    if 'footprint_rows_y_left_right' in disc:
        rows=np.array(disc['footprint_rows_y_left_right'])
        left=np.interp(source_y,rows[:,0],rows[:,1]);right=np.interp(source_y,rows[:,0],rows[:,2])
        return c[0]+scale*(left-c[0]),c[0]+scale*(right-c[0])
    half=r[0]*np.sqrt(np.maximum(0.,1-((source_y-c[1])/r[1])**2))
    return c[0]-scale*half,c[0]+scale*half


def outline(disc,scale=1.,samples=129):
    c=np.array(disc['center_xy']);r=np.array(disc['radii_xy'])
    y=c[1]+r[1]*scale*np.sin(np.linspace(-np.pi/2,np.pi/2,samples))
    left,right=bounds(disc,y,scale)
    ring=np.vstack([np.c_[left,y],np.c_[right[-2:0:-1],y[-2:0:-1]]])
    return np.vstack([ring,ring[:1]])


def samples(disc,ny=31,nx=25):
    c=np.array(disc['center_xy']);r=np.array(disc['radii_xy'])
    ys=c[1]+r[1]*np.linspace(-.995,.995,ny);left,right=bounds(disc,ys)
    x=left[:,None]+(right-left)[:,None]*np.linspace(.005,.995,nx)
    return np.vstack([np.c_[x.ravel(),np.repeat(ys,nx)],outline(disc)])


def area(disc,scale=1.):
    ring=outline(disc,scale)
    return abs(np.cross(ring[:-1],ring[1:]).sum())/2


def expand_lateral(disc,anatomy,bones):
    """Follow shared endplate edges laterally while keeping the fitted AP range.

    Row intervals must remain one continuous supported bone-to-bone aperture;
    they never bridge a canal or an unsupported gap. Rounded end caps preserve
    the already accepted anterior/posterior position and keep CAD lofts closed.
    """
    from scipy import ndimage
    from .components import support_heights
    c=np.array(disc['center_xy']);r=np.array(disc['radii_xy']);old_r=r.copy();h=.3
    x=np.arange(c[0]-max(r[0]*1.8,32),c[0]+max(r[0]*1.8,32)+h,h)
    y=np.linspace(c[1]-r[1],c[1]+r[1],181)
    xy=np.c_[np.tile(x,len(y)),np.repeat(y,len(x))]
    guard=disc.get('exterior_consistent_support',False)
    lower=support_heights(bones[disc['lower']]['mesh'],xy,'superior',anatomy['vertebrae'][disc['lower']]['superior_plane'],guard)
    upper=support_heights(bones[disc['upper']]['mesh'],xy,'inferior',anatomy['vertebrae'][disc['upper']]['inferior_plane'],guard)
    mask=(np.isfinite(lower)&np.isfinite(upper)&(upper-lower>2*disc['endplate_thickness_mm']+.5)).reshape(len(y),len(x))
    # Horizontal clearance is 0.6 mm (two grid points) from the supported rim.
    mask=ndimage.binary_erosion(mask,structure=np.ones((1,5)))
    intervals=[]
    for yy,row in zip(y,mask):
        labels,n=ndimage.label(row);groups=[np.flatnonzero(labels==k) for k in range(1,n+1)]
        groups=[ids for ids in groups if len(ids)>8 and x[ids[0]]<=c[0]<=x[ids[-1]]]
        require(groups,disc['name']+': lateral footprint has no continuous central endplate interval')
        ids=max(groups,key=len);intervals.append([x[ids[0]],x[ids[-1]]])
    intervals=np.array(intervals)
    # Smooth stair steps inward, so smoothing never expands beyond ray support.
    left=np.maximum(intervals[:,0],ndimage.gaussian_filter1d(intervals[:,0],2))
    right=np.minimum(intervals[:,1],ndimage.gaussian_filter1d(intervals[:,1],2))
    mid=(left+right)/2;half=(right-left)/2
    u=abs((y-c[1])/r[1]);cap=np.sqrt(np.maximum(0,1-(np.maximum(0,u-.78)/.22)**2))
    # A row grid can miss a small rim concavity BETWEEN rows. Recheck actual
    # fitted points, increasing only the inward clearance when necessary.
    # Cases20/25 each had one missed ray; do not waive 100% bone support.
    attempts=[];accepted=False
    disc['footprint_fit']['lateral_support_attempts']=attempts
    for extra_clearance in [0.,.3,.6,.9,1.2]:
        if np.min(half-extra_clearance)<=1.:continue
        candidate_half=(half-extra_clearance)*cap;left=mid-candidate_half;right=mid+candidate_half
        disc['footprint_rows_y_left_right']=np.c_[y,left,right].tolist()
        disc['radii_xy']=[float((right.max()-left.min())/2),float(r[1])]
        ring=outline(disc);test=samples(disc)
        lo=support_heights(bones[disc['lower']]['mesh'],test,'superior',anatomy['vertebrae'][disc['lower']]['superior_plane'],guard)
        hi=support_heights(bones[disc['upper']]['mesh'],test,'inferior',anatomy['vertebrae'][disc['upper']]['inferior_plane'],guard)
        coverage=np.isfinite(lo)&np.isfinite(hi)&(hi-lo>2*disc['endplate_thickness_mm']+.5)
        inner=outline(disc,disc['nucleus_radius_fraction']);il,ir=bounds(disc,inner[:,1])
        inner_supported=bool(np.all(inner[:,0]>=il-1e-6)&np.all(inner[:,0]<=ir+1e-6))
        attempts.append({'extra_inward_clearance_mm':extra_clearance,'ray_sample_count':len(test),
            'unsupported_points':int(np.count_nonzero(~coverage)),'nucleus_contained':inner_supported,
            'unsupported_xy_mm':test[~coverage][:12].tolist()})
        if coverage.all() and inner_supported:accepted=True;break
    require(accepted,disc['name']+': expanded footprint includes unsupported or collapsed points after bounded inward-clearance retries')
    disc['footprint_outline_xy']=ring.tolist()
    disc['footprint_fit'].update(method='shared facing-endplate lateral row contours, 0.6 mm rim clearance, supported rounded AP caps',
        previous_ellipse_width_mm=float(2*old_r[0]),new_width_mm=float(right.max()-left.min()),
        anterior_posterior_extent_preserved=True,outline_area_mm2=float(area(disc)),
        previous_ellipse_area_mm2=float(np.pi*np.prod(old_r)),expanded_ray_sample_count=len(test),expanded_ray_coverage=float(coverage.mean()),
        additional_inward_clearance_mm=extra_clearance)
    return disc
