import argparse
import json
from pathlib import Path
import pyvista as pv

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-folder',required=True);a=parser.parse_args();root=Path(a.run_folder)
    if (root/'parts.json').exists():
        from .component_run import COLORS
        plot=pv.Plotter(title='Reconstructed components - geometry review',window_size=[1400,1000])
        plot.set_background('#f3f5f8');bone_actors=[]
        for path in (root/'surfaces').glob('*.stl'):
            bone_actors.append(plot.add_mesh(pv.read(path),color=COLORS['bone'],smooth_shading=True))
        for p in json.loads((root/'parts.json').read_text(encoding='utf-8')):
            plot.add_mesh(pv.read(root/p['preview_stl']),color=COLORS[p['kind']],smooth_shading=True)
        def opacity(value):
            for actor in bone_actors:actor.prop.opacity=value
            plot.render()
        plot.add_key_event('1',lambda:opacity(1.));plot.add_key_event('2',lambda:opacity(.2));plot.add_key_event('3',lambda:opacity(0.))
        plot.add_text('1: assembly | 2: transparent bones | 3: soft tissues only\nMouse: rotate / zoom. Ligament anchors are estimated.',font_size=12,color='#222222',position='lower_left')
        plot.add_legend([('Bone',COLORS['bone']),('Annulus',COLORS['annulus']),('Nucleus',COLORS['nucleus']),
                         ('Endplates',COLORS['endplate_lower']),('Ligaments',COLORS['ligament'])],bcolor='#f3f5f8',face='rectangle')
        plot.add_axes();plot.view_isometric();plot.show();return
    if not (root/'mesh'/'model.vtu').exists() and (root/'surfaces').exists():
        plot=pv.Plotter(title='Reconstructed bone surfaces - no FE result',window_size=[1200,900])
        plot.set_background('#f2f4f7')
        for path in (root/'surfaces').glob('*.stl'):
            plot.add_mesh(pv.read(path),color='#ddd1b5',smooth_shading=True)
        plot.add_text('Bone surfaces only | Mouse: rotate / zoom',font_size=13,color='#222222')
        plot.add_axes();plot.view_isometric();plot.show();return
    plot=pv.Plotter(title='Lumbar finite element model - engineering verification',window_size=[1200,900]);plot.set_background('#f5f6f8')
    plot.add_axes();plot.add_text('1: material | 2: standing | 3: flexion | 4: extension | 5: bending\nMouse: rotate / zoom. Geometry and materials require research validation.',font_size=11,color='#222222',position='lower_left')
    def show(case=None):
        path=root/'ansys'/(case+'_result.vtu') if case else root/'mesh'/'model.vtu'
        if not path.exists():return
        grid=pv.read(path)
        plot.add_mesh(grid,name='model',scalars='von_mises_mpa' if case else 'material',show_edges=False,cmap='turbo' if case else 'Set2')
        plot.add_text(case or 'Material partitions',name='heading',font_size=14,color='#222222')
        plot.render()
    for key,case in [('1',None),('2','standing'),('3','flexion'),('4','extension'),('5','lateral_bending')]:
        plot.add_key_event(key,lambda case=case:show(case))
    show();plot.view_isometric();plot.show()

if __name__=='__main__':main()
