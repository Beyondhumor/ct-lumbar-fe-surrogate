"""Render the generated geometry and mesh without claiming clinical validity."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyvista as pv
import trimesh
from .meshing import step_surface


def main():
    parser=argparse.ArgumentParser();parser.add_argument('folder');a=parser.parse_args();folder=Path(a.folder)
    plot=pv.Plotter(shape=(1,2),off_screen=True,window_size=[1600,950])
    colors={'annulus':'#d99055','nucleus':'#559dcc','endplate_lower':'#78bd9f','endplate_upper':'#78bd9f'}
    for side in range(2):
        plot.subplot(0,side);plot.set_background('#f5f6f8')
        for p in (folder/'surfaces').glob('*.stl'):plot.add_mesh(pv.read(p),color='#ded9c9',opacity=1.,smooth_shading=True)
        for t in json.loads((folder/'cad'/'solids.json').read_text(encoding='utf-8')):
            mesh,_=step_surface(t['step']);surface=pv.PolyData(mesh.vertices,np.column_stack([np.full(len(mesh.faces),3),mesh.faces]).ravel())
            plot.add_mesh(surface,color=colors[t['kind']],opacity=1.,smooth_shading=True)
        plot.add_text('L3-L5  |  inferred soft tissues',font_size=14,color='#222222')
        plot.add_axes()
        if side==0:plot.view_xz(negative=True)
        else:plot.view_yz()
        plot.camera.zoom(1.12)
    plot.screenshot(folder/'geometry_preview.png');plot.close()
    mesh=pv.read(folder/'mesh'/'model.vtu')
    plot=pv.Plotter(off_screen=True,window_size=[1200,1000]);plot.set_background('#f5f6f8')
    cut=mesh.clip(normal=[1,0,0],origin=mesh.center)
    plot.add_mesh(cut,scalars='material',categories=True,cmap=['#e8d5a4','#b9aa8f','#d99055','#559dcc','#78bd9f'],show_edges=False,scalar_bar_args={'title':'1 cortex  2 trabecular  3 annulus  4 nucleus  5 endplate','n_labels':5})
    report=json.loads((folder/'mesh'/'quality.json').read_text(encoding='utf-8'))
    plot.view_yz();plot.add_text('Conformal '+report['element']+' mesh | coarse engineering verification',font_size=13,color='#222222');plot.add_axes();plot.screenshot(folder/'mesh_preview.png');plot.close()

if __name__=='__main__':main()
