"""VTU and native-result visualization; displayed averages are labelled."""
from pathlib import Path
import numpy as np

def export(folder,m,u):
    import meshio
    folder=Path(folder);z=np.load(folder/'native_fields.npz');vm=z['vm_mpa'];strain=z['principal_elastic_strain']*100
    points=m['points']+u[:len(m['points'])]+m['ras_origin_mm']
    meshio.write(folder/'deformed_results.vtu',meshio.Mesh(points,[('tetra10',m['quadratic_cells'])],
        point_data={'displacement_mm':u[:len(points)]},cell_data={'material_id':[m['materials']],
            'von_mises_element_mean_mpa':[vm.mean(1)],'von_mises_element_max_mpa':[vm.max(1)],
            'max_principal_elastic_strain_element_max_percent':[strain.max(1)]}))
    import pyvista as pv
    grid=pv.UnstructuredGrid(np.c_[np.full(len(m['quadratic_cells']),10),m['quadratic_cells']],np.full(len(m['cells']),24,np.uint8),points)
    plot=pv.Plotter(shape=(1,2),off_screen=True,window_size=(1500,850))
    for i,(name,values,unit) in enumerate([('Element mean von Mises',vm.mean(1),'MPa'),('Element max principal elastic strain',strain.max(1),'%')]):
        plot.subplot(0,i);plot.set_background('#f4f6f9');g=grid.copy();g.cell_data['value']=values
        plot.add_mesh(g.extract_surface(nonlinear_subdivision=1,algorithm='dataset_surface'),scalars='value',cmap='turbo',
            scalar_bar_args={'title':unit,'vertical':True,'position_x':.81,'position_y':.12,'height':.62,'width':.035,
                             'label_font_size':12,'title_font_size':14,'n_labels':5,'fmt':'%.3g'},show_edges=False)
        plot.add_text(name+' ('+unit+')\nActual deformed geometry, scale 1',font_size=11,color='#213b50')
        center=(points.min(0)+points.max(0))/2;plot.camera_position=[center+[90,-140,35],center,[0,0,1]];plot.show_axes();plot.reset_camera()
    plot.screenshot(str(folder/'native_result_fields.png'));plot.close()
