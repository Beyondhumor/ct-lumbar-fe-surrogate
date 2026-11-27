"""Planar mesh constrained by both bone triangulations for close-fitting pads."""
import numpy as np
import trimesh

def visible_faces(mesh,faces,upper=True):
    """Conservative front sheet of an articular patch, with no projected overlap.

    Discard whole hidden triangles rather than extruding overlapping layers of
    cartilage or allowing a contact search to select a back-facing depth layer.
    Bone nodes and tetrahedra are untouched.
    """
    triangles=mesh.vertices[faces];normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    facing=normal[:,2]<-1e-8 if upper else normal[:,2]>1e-8
    selected=np.flatnonzero(facing);t=triangles[selected];xy=t[:,:,:2]
    low=xy.min(1);high=xy.max(1);hidden=set();overlaps=[]
    def clip(poly,triangle):
        if np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])<0:triangle=triangle[::-1]
        for start,end in zip(triangle,np.roll(triangle,-1,axis=0)):
            if len(poly)==0:break
            edge=end-start;values=np.cross(edge,poly-start);new=[]
            for k,current in enumerate(poly):
                previous=poly[k-1];a=values[k-1];b=values[k]
                if (a>=0)!=(b>=0):new.append(previous+(current-previous)*a/(a-b))
                if b>=0:new.append(current)
            poly=np.array(new).reshape(-1,2)
        return poly
    for i in range(len(t)):
        possible=np.flatnonzero(np.all(high[i]>=low,axis=1)&np.all(high>=low[i],axis=1)&(np.arange(len(t))>i))
        for j in possible:
            polygon=clip(xy[i].copy(),xy[j])
            if len(polygon)<3:continue
            area=abs(np.cross(polygon,np.roll(polygon,-1,axis=0)).sum())/2
            if area<1e-8:continue
            p=polygon.mean(0)
            heights=[]
            for k in [i,j]:
                w=np.linalg.solve((xy[k,1:]-xy[k,0]).T,p-xy[k,0]);heights.append(t[k,0,2]+w@(t[k,1:,2]-t[k,0,2]))
            behind=(i if heights[0]>heights[1] else j) if upper else (i if heights[0]<heights[1] else j)
            hidden.add(behind);overlaps.append({'faces':[int(selected[i]),int(selected[j])],'projected_overlap_mm2':float(area),'depth_difference_mm':float(abs(heights[0]-heights[1]))})
    keep=np.array([i for i in range(len(t)) if i not in hidden],int)
    return faces[selected[keep]],{'original_faces':len(faces),'facing_faces':len(selected),'hidden_faces_removed':len(hidden),'retained_faces':len(keep),'overlaps':overlaps}

def upper_face_mesh(lower,upper,upper_faces,center,radii,size):
    from .components import ray_heights
    skin=trimesh.Trimesh(upper.vertices,upper_faces,process=False);skin.remove_unreferenced_vertices()
    for iteration in range(2):
        if np.max(skin.edges_unique_length)<=size*1.5:break
        skin=skin.subdivide()
    triangles=skin.triangles;xy=triangles[:,:,:2]
    centroids=xy.mean(1);inside=np.linalg.norm((centroids-center)/radii,axis=1)<1
    lo=ray_heights(lower,xy.reshape(-1,2),'superior',[0,0,0]).reshape(-1,3)
    gap=triangles[:,:,2]-lo
    valid=inside&np.all(np.isfinite(gap)&(gap>.2)&(gap<3),axis=1)
    skin=trimesh.Trimesh(skin.vertices,skin.faces[valid],process=False)
    for iteration in range(12):
        edges,count=np.unique(skin.edges_sorted,axis=0,return_counts=True)
        vertices,incidence=np.unique(edges[count==1],return_counts=True)
        bad=vertices[incidence>2]
        if not len(bad):break
        skin.update_faces(~np.any(np.isin(skin.faces,bad),axis=1))
    skin.remove_unreferenced_vertices();parts=skin.split(only_watertight=False)
    if not len(parts):raise RuntimeError('No connected upper bone face patch')
    skin=max(parts,key=lambda p:p.area)
    xy=skin.vertices[:,:2];lo=ray_heights(lower,xy,'superior',[0,0,0])
    if not np.all(np.isfinite(lo)):raise RuntimeError('Upper face patch projects beyond lower bone')
    return xy,np.array(skin.faces),lo,skin.vertices[:,2]

def insert_edges(gmsh,lower,upper,lf,uf,disk):
    points={};edges=set();tags=[]
    def vertex(p):
        key=tuple(np.round(p[:2],8))
        if key not in points:points[key]=gmsh.model.occ.addPoint(*key,0)
        return points[key]
    for body,faces in [(lower,lf),(upper,uf)]:
        for face in faces:
            ids=[vertex(body.vertices[n]) for n in face]
            for a,b in [(ids[0],ids[1]),(ids[1],ids[2]),(ids[2],ids[0])]:
                key=tuple(sorted((a,b)))
                if a==b or key in edges:continue
                edges.add(key);tags.append((1,gmsh.model.occ.addLine(a,b)))
    gmsh.model.occ.fragment([(2,disk)],tags,removeObject=True,removeTool=True)
    gmsh.model.occ.synchronize()
