"""Objective finite-motion equivalent CL gauge; original bone landmarks retained.

The gauge is not a measured ligament path. Extending its span collinearly while
retaining k preserves its exact first-order motion Jacobian. It removes the use
of the very short inter-bone distance as an assumed capsule fibre length.
"""
import copy,numpy as np

def install(model,minimum_span_mm=6.54):
    m=copy.deepcopy(model);reports=[]
    assert minimum_span_mm>0
    for link in m['links']:
        if link['type']!='CL':continue
        assert 'generalized_stiffness_n_per_mm' in link,'Keep structural k fixed; do not silently change EA/L'
        original=list(link['nodes']);xyz=m['points'][original].copy();v=xyz[1]-xyz[0]
        length=float(np.linalg.norm(v));n=v/length;span=max(length,float(minimum_span_mm))
        owners=[]
        for node in original:
            found=[b for b in m['rigid_bodies'] if node in set(b['nodes'])];assert len(found)==1
            owners.append(found[0])
        assert owners[0]['name']!=owners[1]['name']
        if span>length+1e-10:
            center=xyz.mean(0);gauges=np.array([center-.5*span*n,center+.5*span*n]);offset=len(m['points'])
            m['points']=np.vstack([m['points'],gauges]);link['nodes']=[offset,offset+1]
            for i,b in enumerate(owners):b['nodes']=np.r_[b['nodes'],offset+i]
        else:gauges=xyz.copy()
        # The full 12-column derivative for the two body poses is preserved.
        before=[];after=[]
        for index,body in enumerate(owners):
            sign=-1 if index==0 else 1;center=m['points'][body['pilot_node']]
            before.extend([*(sign*n),*(sign*np.cross(xyz[index]-center,n))])
            after.extend([*(sign*n),*(sign*np.cross(gauges[index]-center,n))])
        error=float(np.max(np.abs(np.array(before)-np.array(after))));assert error<1e-10
        report={'name':link['name'],'original_bone_anchor_nodes':original,'original_direct_span_mm':length,
            'effective_reference_gauge_span_mm':span,'gauge_nodes':link['nodes'],
            'bone_owners_in_endpoint_order':[b['name'] for b in owners],
            'k_n_per_mm_unchanged':link['generalized_stiffness_n_per_mm'],
            'initial_motion_jacobian_max_difference':error,'zero_reference_force':True,
            'scope':'kinematic equivalent CL gauge, not reconstructed or measured capsule fibres; virtual endpoints are rigid offsets from unchanged bone landmarks',
            'span_prior':'6.54mm single CL spring reference length in Appendix A of https://www.mdpi.com/2076-3417/12/20/10256 ; network geometry/law not reproduced'}
        link['capsular_equivalent_gauge']=report;reports.append(report)
    m['geometry_report']['capsular_equivalent_gauges']=reports
    return m
