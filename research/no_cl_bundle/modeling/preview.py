"""Actual geometry previews; no illustrative or AI-generated anatomy."""
from pathlib import Path
import numpy as np
import trimesh

def render(folder,model):
    import plotly.graph_objects as go
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    folder=Path(folder);origin=np.array(model['ras_origin_mm']);traces=[];surfaces=[]
    colors={'L3':'#e9dfc7','L4':'#d9cba9','L5':'#c7b58b','annulus':'#549ab4','nucleus':'#e88972','endplates':'#d7af47'}
    for f in sorted((folder/'geometry').glob('*.stl')):
        mesh=trimesh.load(f,force='mesh');bone=f.stem in ('L3','L4','L5');color=next((v for k,v in colors.items() if k in f.stem),'#999999')
        if len(mesh.faces)>9000:
            try:mesh=mesh.simplify_quadric_decimation(face_count=9000)
            except Exception:pass
        v=mesh.vertices;faces=mesh.faces
        traces.append(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],name=f.stem,
            color=color,opacity=.45 if bone else .95,showlegend=True,flatshading=False))
        surfaces.append((mesh,color,bone))
    for link in model['links']:
        pts=model['points'][link['nodes']]+origin
        traces.append(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='lines',line={'width':4,'color':'#846b9d' if link['type']=='CL' else '#a1ac52'},name=link['name'],showlegend=False))
    tri=model['points'][model['load_faces']]+origin
    pts=tri.reshape(-1,3);faces=np.arange(len(pts)).reshape(-1,3)
    traces.append(go.Mesh3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],color='#db4550',opacity=1,name='L3实际加载面',showlegend=True))
    fig=go.Figure(traces);fig.update_layout(title='L3–L5 实际生成几何 · 拖动旋转／图例开关部件',
        scene={'aspectmode':'data','xaxis_title':'RAS X / mm','yaxis_title':'RAS Y / mm','zaxis_title':'RAS Z / mm',
               'camera':{'eye':{'x':1.4,'y':-1.8,'z':.65}}},height=800,margin={'l':0,'r':0,'b':0,'t':45})
    fig.write_html(folder/'model_preview.html',include_plotlyjs=True)
    fig2=plt.figure(figsize=(12,7),facecolor='white');allv=np.vstack([s[0].vertices for s in surfaces]);center=allv.mean(0);span=np.ptp(allv,axis=0).max()/2
    for index,(azim,title) in enumerate([(-90,'Posterior'),(0,'Lateral'),(-55,'Oblique')],1):
        ax=fig2.add_subplot(1,3,index,projection='3d')
        for mesh,color,bone in surfaces:
            ax.add_collection3d(Poly3DCollection(mesh.triangles,facecolor=color,edgecolor='none',alpha=.35 if bone else .94))
        for link in model['links']:
            pts=model['points'][link['nodes']]+origin;ax.plot(*pts.T,color='#7e7746',lw=.7)
        ax.set(xlim=(center[0]-span,center[0]+span),ylim=(center[1]-span,center[1]+span),zlim=(center[2]-span,center[2]+span))
        ax.set_box_aspect((1,1,1));ax.view_init(elev=8,azim=azim);ax.set_axis_off();ax.set_title(title)
    fig2.tight_layout();fig2.savefig(folder/'model_preview.png',dpi=150,bbox_inches='tight');plt.close(fig2)
