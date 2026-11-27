"""Alternative posterior attachment priors, specified independently of ROM targets.

ISL: oblique base-of-caudal to tip-of-cranial spinous-process fibres, rather
than vertical shortest-gap links. SSL: a literature-based 3 degree engagement
prior. CL: anchors on articular-process bone beyond the joint patch.
These remain anatomical estimates and are not patient soft-tissue measurements.
"""
import numpy as np,trimesh
from .common import require


def facing_anchor(b,v,xy,side):
    surface=b['skin'];points=surface.triangles_center;normal=surface.face_normals[:,2]
    distance=np.linalg.norm(points[:,:2]-xy,axis=1);facing=normal>.15 if side=='superior' else normal<-.15
    near=facing&(distance<max(4.,distance[facing].min()+2.));ids=np.flatnonzero(near)
    require(len(ids)>0,'Posterior insertion search failed')
    height=np.percentile(points[ids,2],90 if side=='superior' else 10)
    chosen=points[ids[np.argmin(distance[ids]**2+.15*(points[ids,2]-height)**2)]]
    closest,_,_=trimesh.proximity.closest_point(surface,np.r_[xy,chosen[2]][None,:])
    return closest[0]


def revised(model,cfg):
    anatomy=model['anatomy'];result=[];origin=model['ras_origin_mm']
    for lig in model['ligament_geometry']:
        item=dict(lig);disc=next(d for d in anatomy['discs'] if d['name']==lig['disc'])
        if lig['type']=='ISL':
            for sign,side in [(1,'L'),(-1,'R')]:
                anchors=[]
                for level,face,y in [(disc['lower'],'superior',-1.75),(disc['upper'],'inferior',-2.75)]:
                    v=anatomy['vertebrae'][level];xy=np.array(v['center_xy'])+np.array(v['radii_xy'])*[0,y]+[sign*1.5,0]
                    anchors.append(facing_anchor(model['bodies'][level],v,xy,face))
                result.append(dict(item,name=item['name']+'_'+side,anchors_ras_mm=np.array(anchors).tolist(),
                                   area_partition_factor=.5,anatomical_prior='oblique paired ISL fibres from caudal SP base to cranial SP tip',
                                   reference='https://www.scielo.cl/pdf/ijmorphol/v31n1/art54.pdf'))
            continue
        if lig['type']=='CL':
            side=lig['name'].rsplit('_',1)[1];contact=next(c for c in model['contacts'] if c['name']==disc['name']+'_facet_'+side)
            anchors=[]
            for level,kind,direction in [(disc['lower'],'master',-1),(disc['upper'],'slave',1)]:
                b=model['bodies'][level];faces=contact[kind+'_faces']-b['node_offset'];tri=b['points'][faces]
                area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2;center=np.average(tri.mean(1),weights=area,axis=0)
                target=center+[0,0,direction*cfg.get('capsular_process_anchor_offset_mm',3.)]
                fc=b['skin'].triangles_center;mask=(np.linalg.norm(fc[:,:2]-center[:2],axis=1)<9)&((fc[:,2]-center[2])*direction>1.)
                require(mask.sum()>3,'Articular-process capsular insertion not found')
                patch=trimesh.Trimesh(b['points'],b['skin'].faces[mask],process=False)
                closest,_,_=trimesh.proximity.closest_point(patch,target[None,:]);anchors.append(closest[0])
            item.update(anchors_ras_mm=np.array(anchors).tolist(),anatomical_prior='articular-process surface anchors 3 mm beyond facing joint-patch centroid; unmeasured attachment prior')
        if lig['type']=='SSL':
            anchors=np.array(item['anchors_ras_mm']);centerxy=np.array(disc['center_xy'])
            from .components import evaluate
            center=np.r_[centerxy,(evaluate(disc['bottom_surface'],centerxy[None,:])[0]+evaluate(disc['top_surface'],centerxy[None,:])[0])/2]
            angle=-np.deg2rad(cfg.get('ssl_engagement_angle_deg',3.));c,s=np.cos(angle),np.sin(angle)
            rot=np.array([[1,0,0],[0,c,-s],[0,s,c]])
            upper=center+rot@(anchors[1]-center);neutral=np.linalg.norm(anchors[1]-anchors[0])
            slack=max(0.,np.linalg.norm(upper-anchors[0])-neutral)
            item.update(slack_extension_mm=slack,slack_reference='3 degree segment-flexion engagement prior, geometric estimate around disc centre',
                        reference='https://pmc.ncbi.nlm.nih.gov/articles/PMC10097810/')
        result.append(item)
    return result
