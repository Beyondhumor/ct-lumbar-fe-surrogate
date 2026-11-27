"""Native SolidWorks closed 3D polygon lofts and annulus cut loft; SI COM units."""
from pathlib import Path
import uuid
import pythoncom
import win32com.client
from .anatomy import profiles
from .common import require


class SolidWorks:
    def __init__(self,cfg):
        lib=pythoncom.LoadTypeLib(cfg['type_library']);a=lib.GetLibAttr()
        self.m=win32com.client.gencache.EnsureModule(a[0],a[1],a[3],a[4])
        self.app=self.m.ISldWorks(win32com.client.Dispatch('SldWorks.Application')._oleobj_)
        self.template=cfg['part_template']
        self.token=uuid.uuid4().hex[:8]
    def cast(self,name,obj): return getattr(self.m,name)(obj._oleobj_)

    def loft(self,doc,sections,prefix,cut=False):
        sm=self.cast('ISketchManager',doc.SketchManager);fm=self.cast('IFeatureManager',doc.FeatureManager)
        ex=self.cast('IModelDocExtension',doc.Extension)
        for k,pts in enumerate(sections):
            doc.ClearSelection2(True);sm.Insert3DSketch(True)
            # 3D interpolation splines can lose SolidWorks' planarity classification
            # on oblique endplates. Exact line profiles retain a valid closed plane.
            scaled=pts*.001
            sm.AddToDB=True
            try:
                for start,end in zip(scaled[:-1],scaled[1:]):
                    require(sm.CreateLine(*start.tolist(),*end.tolist()) is not None,'SolidWorks closed profile failed')
            finally:sm.AddToDB=False
            sm.Insert3DSketch(True)
            f=self.cast('IFeature',doc.FeatureByPositionReverse(0));f.Name=f'{prefix}_{k}'
        doc.ClearSelection2(True)
        for k in range(len(sections)):
            anchor=(sections[k][0]*.001).tolist()
            require(ex.SelectByID2(f'{prefix}_{k}','SKETCH',*anchor,True,1,None,0),'SolidWorks profile selection failed')
        if cut: feature=fm.InsertCutBlend(False,True,False,1.,0,0,False,0.,0.,0,False,True)
        else: feature=fm.InsertProtrusionBlend2(False,len(sections)<=2,False,1.,0,0,1.,1.,False,False,False,0.,0.,0,False,False,True,0)
        require(feature is not None,'SolidWorks loft/cut failed')
        self.cast('IFeature',feature).Name=prefix

    def tissues(self,anatomy,out,kinds=None):
        out=Path(out);out.mkdir(exist_ok=True,parents=True);result=[]
        for disc in anatomy['discs']:
            for kind in (kinds or ['annulus','nucleus','endplate_lower','endplate_upper']):
                name=disc['name']+'_'+kind
                doc=self.cast('IModelDoc2',self.app.NewDocument(self.template,0,0.,0.))
                title=doc.GetTitle()
                try:
                    if kind=='nucleus' and 'bottom_surface' in disc:
                        # Use the SAME whole-disc loft and SAME cavity tool as the
                        # annulus: intersection and subtraction then share an exact
                        # interface, avoiding independently lofted overlapping walls.
                        self.loft(doc,profiles(disc,'annulus'),'Outer')
                        self.loft(doc,profiles(disc,'nucleus',cut=True),'NucleusTool')
                        bodies=self.cast('IPartDoc',doc).GetBodies2(0,False) or []
                        require(len(bodies)==2,name+': nucleus intersection requires two bodies')
                        fm=self.cast('IFeatureManager',doc.FeatureManager)
                        tool=win32com.client.VARIANT(pythoncom.VT_ARRAY|pythoncom.VT_DISPATCH,list(bodies))
                        doc.ClearSelection2(True);feature=fm.InsertCombineFeature(15901,None,tool)
                        require(feature is not None,name+': nucleus body intersection failed')
                        self.cast('IFeature',feature).Name='NucleusIntersection'
                    else:self.loft(doc,profiles(disc,kind),'Outer')
                    if kind=='annulus':self.loft(doc,profiles(disc,'nucleus',cut=True),'NucleusCut',True)
                    doc.ForceRebuild3(False)
                    bodies=self.cast('IPartDoc',doc).GetBodies2(0,False) or []
                    require(len(bodies)==1,name+': expected exactly one solid')
                    volume=self.cast('IBody2',bodies[0]).GetMassProperties(1.)[3]*1e9
                    require(volume>0,name+': invalid solid volume')
                    import numpy as np
                    if 'bottom_surface' in disc:
                        from .components import expected_volume
                        expected=expected_volume(disc,kind);tolerance=.03
                    else:
                        sections=profiles(disc,kind)
                        xy=sections[0][:,:2]
                        area=abs(np.dot(xy[:-1,0],xy[1:,1])-np.dot(xy[1:,0],xy[:-1,1]))/2
                        height=np.mean(sections[1][:-1,2]-sections[0][:-1,2])
                        expected=area*height
                        if kind=='annulus':expected*=1-disc['nucleus_radius_fraction']**2
                        tolerance=.01
                    require(abs(volume/expected-1)<tolerance,name+': SolidWorks solid volume disagrees with profile geometry; possible automatic inference or loft failure')
                    for ext in ['SLDPRT','STEP']:
                        path=out/(name+'_'+self.token+'.'+ext)
                        doc.ClearSelection2(True)
                        self.app.ActivateDoc3(doc.GetTitle(),False,0,0)
                        code=doc.SaveAs3(str(path.resolve()),0,1)
                        require(code==0 and path.is_file() and path.stat().st_size>100,name+': '+ext+' save failed '+str(code))
                    result.append({'name':name,'kind':kind,'disc':disc['name'],'step':str((out/(name+'_'+self.token+'.STEP')).resolve()),'volume_mm3':volume,
                                   'expected_volume_mm3':expected,'relative_volume_error':abs(volume/expected-1)})
                    print('SolidWorks:',name,round(volume,1),'mm3',flush=True)
                finally:self.app.CloseDoc(doc.GetTitle())
        return result

    def ligament_paths(self,model,out):
        import numpy as np
        doc=self.cast('IModelDoc2',self.app.NewDocument(self.template,0,0.,0.))
        title=doc.GetTitle();sm=self.cast('ISketchManager',doc.SketchManager)
        try:
            for lig in model['ligaments']:
                doc.ClearSelection2(True);sm.Insert3DSketch(True);sm.AddToDB=True
                try:
                    p=(model['points'][lig['nodes']]+model['ras_origin_mm'])*.001
                    require(sm.CreateLine(*p[0].tolist(),*p[1].tolist()) is not None,'Ligament path creation failed')
                finally:sm.AddToDB=False
                sm.Insert3DSketch(True)
                self.cast('IFeature',doc.FeatureByPositionReverse(0)).Name=lig['name']
            target=Path(out)/('ligament_paths_'+self.token+'.SLDPRT')
            self.app.ActivateDoc3(doc.GetTitle(),False,0,0)
            require(doc.SaveAs3(str(target.resolve()),0,1)==0 and target.is_file(),'Ligament path save failed')
        finally:self.app.CloseDoc(doc.GetTitle())

    def ligament_solids(self,ligaments,out):
        import numpy as np
        out=Path(out);out.mkdir(exist_ok=True,parents=True);result=[]
        for ligament in ligaments:
            doc=self.cast('IModelDoc2',self.app.NewDocument(self.template,0,0.,0.))
            name=ligament['name']
            try:
                self.loft(doc,ligament['profiles'],'LigamentBundle')
                doc.ForceRebuild3(False)
                bodies=self.cast('IPartDoc',doc).GetBodies2(0,False) or []
                require(len(bodies)==1,name+': expected one ligament solid')
                volume=self.cast('IBody2',bodies[0]).GetMassProperties(1.)[3]*1e9
                length=np.linalg.norm(np.diff(ligament['path_ras_mm'],axis=0),axis=1).sum()
                expected=ligament['area_mm2']*length
                require(abs(volume/expected-1)<.08,name+': ligament solid volume inconsistent with section area')
                for ext in ['SLDPRT','STEP']:
                    path=out/(name+'_'+self.token+'.'+ext)
                    self.app.ActivateDoc3(doc.GetTitle(),False,0,0)
                    require(doc.SaveAs3(str(path.resolve()),0,1)==0 and path.is_file(),name+': ligament save failed')
                item={k:v for k,v in ligament.items() if k!='profiles'}
                item.update(step=str((out/(name+'_'+self.token+'.STEP')).resolve()),volume_mm3=volume,
                            expected_volume_mm3=expected,relative_volume_error=abs(volume/expected-1),length_mm=length)
                result.append(item);print('SolidWorks ligament:',name,round(volume,1),'mm3',flush=True)
            finally:self.app.CloseDoc(doc.GetTitle())
        return result
