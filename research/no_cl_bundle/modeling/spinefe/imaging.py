"""Explicit DICOM series selection; full affine handling; no implicit segmentation reuse."""
import os
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes
import trimesh
from .common import require, write_json, fingerprint


def dicom_series(folder):
    import pydicom
    groups = {}
    for p in Path(folder).rglob('*'):
        if not p.is_file(): continue
        try:
            d = pydicom.dcmread(p, stop_before_pixels=True)
            if d.Modality != 'CT' or not hasattr(d, 'ImagePositionPatient'): continue
            uid = str(d.SeriesInstanceUID)
            g = groups.setdefault(uid, {'files': [], 'description': str(getattr(d, 'SeriesDescription', '')), 'modality': 'CT'})
            g['files'].append(str(p))
        except (pydicom.errors.InvalidDicomError, AttributeError, OSError): continue
    return groups


def load_ct(source, out, uid=None):
    source, out = Path(source), Path(out)
    if source.is_file():
        require(source.name.lower().endswith(('.nii', '.nii.gz')), 'Input must be a NIfTI image or a DICOM directory')
        i = nib.load(source)
        require(len(i.shape) == 3, 'CT must be 3D')
        require(i.header.get_xyzt_units()[0] in ('mm', 'unknown'), 'Only millimetre NIfTI images supported')
        return source, {'kind': 'nifti', 'sha256': fingerprint(source), 'shape': i.shape, 'affine': i.affine}
    groups = dicom_series(source)
    require(groups, 'No conventional CT DICOM series found')
    if uid is None:
        require(len(groups) == 1, 'Multiple CT series found. Run series and specify --series-uid; automatic largest-series selection is disabled.')
        uid = next(iter(groups))
    require(uid in groups, 'Requested SeriesInstanceUID not found')
    import SimpleITK as sitk
    import pydicom
    files = groups[uid]['files']
    headers = [pydicom.dcmread(p, stop_before_pixels=True) for p in files]
    require(len(headers) >= 8, 'CT series contains too few slices')
    orient = np.array(headers[0].ImageOrientationPatient, float)
    normal = np.cross(orient[:3], orient[3:])
    positions=np.array([d.ImagePositionPatient for d in headers],float)
    pos = np.array([np.dot(np.array(d.ImagePositionPatient, float), normal) for d in headers])
    order = np.argsort(pos); delta = np.diff(pos[order])
    require(np.all(delta > .001), 'Duplicate slice positions in series')
    median_spacing=float(np.median(delta))
    irregular=np.flatnonzero(np.abs(delta-median_spacing)>=max(.05,.02*median_spacing))
    require(not len(irregular),f'CT层间距不均匀或有缺层：常规层距 {median_spacing:.3f} mm，'
            + (f'排序后第 {int(irregular[0])+1} 与 {int(irregular[0])+2} 层之间为 {delta[irregular[0]]:.3f} mm；请检查原始序列完整性。' if len(irregular) else ''))
    require(all(np.allclose(d.ImageOrientationPatient, orient, atol=1e-5) for d in headers), 'Slice orientations differ')
    require(all(np.allclose(d.PixelSpacing, headers[0].PixelSpacing, atol=1e-5) for d in headers), 'Pixel spacing differs')
    steps=np.diff(positions[order],axis=0)
    require(np.max(np.linalg.norm(steps-delta[:,None]*normal,axis=1))<.05,'Gantry tilt / in-plane slice displacement requires resampling and is not supported by this reader')
    require(len({(int(d.Rows),int(d.Columns)) for d in headers})==1,'Image dimensions differ within CT series')
    reader = sitk.ImageSeriesReader(); reader.SetFileNames([files[k] for k in order]); image = reader.Execute()
    # The installed ITK NIfTI writer cannot write non-ASCII Windows paths.
    # Convert LPS direction/origin to a full RAS affine and let nibabel write it.
    direction=np.array(image.GetDirection()).reshape(3,3)
    affine=np.eye(4);affine[:3,:3]=direction@np.diag(image.GetSpacing());affine[:3,3]=image.GetOrigin()
    affine=np.diag([-1.,-1.,1.,1.])@affine
    array=sitk.GetArrayFromImage(image).transpose(2,1,0)
    nifti=nib.Nifti1Image(array,affine);nifti.header.set_xyzt_units('mm')
    path=out/'ct.nii.gz';nib.save(nifti,path)
    return path, {'kind': 'dicom', 'slice_count': len(files), 'spacing_mm': image.GetSpacing(), 'slice_thickness_mm': float(getattr(headers[0],'SliceThickness',0)), 'declared_spacing_between_slices_mm':float(getattr(headers[0],'SpacingBetweenSlices',0)), 'measured_slice_spacing_mm':float(np.median(delta)), 'sha256': fingerprint(path)}


def segment(ct, out, levels, device='gpu'):
    # Reuse installed local weights, isolate configuration, and disable usage telemetry.
    old_home = Path(os.environ.get('TOTALSEG_HOME_DIR', Path.home()/'.totalsegmentator'))
    weights = os.environ.get('TOTALSEG_WEIGHTS_PATH', str(old_home/'nnunet'/'results'))
    home = Path(out)/'totalseg_local'; home.mkdir(exist_ok=True)
    write_json(home/'config.json', {'totalseg_id': 'totalseg_local_research', 'send_usage_stats': False, 'prediction_counter': 0, 'statistics_disclaimer_shown': True})
    os.environ['TOTALSEG_HOME_DIR'] = str(home)
    os.environ['TOTALSEG_WEIGHTS_PATH'] = weights
    from totalsegmentator.python_api import totalsegmentator
    target = Path(out)/'segmentation.nii.gz'
    totalsegmentator(input=str(ct), output=str(target), task='total', ml=True,
                    roi_subset=['vertebrae_'+level for level in levels], device=device, fast=False,
                    nr_thr_resamp=2, nr_thr_saving=1, statistics=False)
    require(target.is_file(), 'Segmentation did not produce a file')
    return target


def extract(seg_path, ct_path, levels, out, cfg):
    from totalsegmentator.map_to_binary import class_map
    image = nib.load(seg_path); ct = nib.load(ct_path)
    require(image.shape == ct.shape and np.allclose(image.affine, ct.affine, atol=1e-4), 'Segmentation and CT spatial grids do not match')
    require(abs(np.linalg.det(image.affine[:3,:3])) > 1e-9, 'Invalid image affine')
    data = np.asanyarray(image.dataobj)
    mapping = {v:k for k,v in class_map['total'].items()}
    result = {}
    for level in levels:
        mask = data == mapping['vertebrae_'+level]
        cc, count = ndimage.label(mask)
        sizes = np.bincount(cc.ravel()); sizes[0] = 0
        require(count > 0 and sizes.max() >= 1000, level+': segmentation missing or too small')
        clean = cc == sizes.argmax()
        removed_fraction = 1-clean.sum()/mask.sum()
        require(removed_fraction < cfg.get('max_removed_fraction', .1), level+': fragmented segmentation exceeds tolerance')
        # Crop, pad and apply the ENTIRE NIfTI affine, including reflection and rotation.
        vox = np.argwhere(clean); lo=vox.min(0); hi=vox.max(0)+1
        require(np.all(lo > 0) and np.all(hi < np.array(data.shape)), level+': truncated at image boundary')
        method=cfg.get('method','legacy_taubin')
        require(method in ('legacy_taubin','project_sinc'),'Unknown surface method: '+method)
        if method=='project_sinc':
            from .surface import reconstruct
            diagnostic=Path(out)/(level+'_surface_diagnostics.json')
            try:
                mesh,report=reconstruct(clean,image.affine,cfg,diagnostics_path=diagnostic)
            except ValueError as error:
                raise ValueError(f'{level} 骨面重建失败：{error}；诊断文件：{diagnostic}') from error
            report['removed_fraction']=removed_fraction
            write_json(Path(out)/(level+'_surface_quality.json'),report)
            print(f'[骨面] {level}：闭合单实体，{len(mesh.faces)}面，最大采样偏差 {report["surface_deviation"]["max_mm"]:.3f} mm'
                  + ('（已自动回退处理参数）' if report['adaptive_fallback_used'] else ''),flush=True)
            mesh.export(Path(out)/(level+'.stl'))
            result[level]={'mesh':mesh,'points':nib.affines.apply_affine(image.affine,vox),'report':report}
            continue
        crop = np.pad(clean[tuple(slice(x,y) for x,y in zip(lo,hi))], 1)
        v,f,_,_ = marching_cubes(crop.astype(np.uint8), .5, allow_degenerate=False)
        v = nib.affines.apply_affine(image.affine, v+lo-1)
        raw = trimesh.Trimesh(v,f,process=True); raw.fix_normals()
        mesh=raw.copy()
        # trimesh subtracts nu on the dilation pass: nu must be POSITIVE.
        trimesh.smoothing.filter_taubin(mesh, lamb=.5, nu=.53, iterations=cfg.get('smooth_iterations',12))
        mesh.fix_normals()
        require(mesh.is_volume, level+': smoothed surface is not a closed oriented volume')
        volume_change=abs(mesh.volume/raw.volume-1)
        displacement=np.linalg.norm(mesh.vertices-raw.vertices,axis=1)
        require(volume_change < cfg.get('max_volume_change',.05), level+': smoothing volume drift')
        require(displacement.max() < cfg.get('max_smooth_displacement_mm',2), level+': excessive smoothing displacement')
        mesh.export(Path(out)/(level+'.stl'))
        points=nib.affines.apply_affine(image.affine,vox)
        result[level]={'mesh':mesh,'points':points,'report':{'volume_mm3':mesh.volume,'surface_faces':len(mesh.faces), 'volume_change_fraction':volume_change,'max_displacement_mm':displacement.max(), 'removed_fraction':removed_fraction, 'watertight':mesh.is_watertight}}
    return result
