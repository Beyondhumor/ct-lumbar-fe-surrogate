"""Versioned bridge: explicitly constrain both rigid bone contact surfaces.

Keep the original shared solver unchanged. Native PILO target kinematics remain
in use for established planar cartilage reference pairs. For the new irregular
bone stop, both surface carriers use the same audited MPC184 bone kinematics;
the target is then a flexible-style surface on a fully constrained shell host.
"""
def patch(text):
    edits=[
      ('if contact["master_material"] is None:\n            target_managed_nodes.update',
       'if contact["master_material"] is None and not contact.get("external_rigid_target"):\n            target_managed_nodes.update'),
      ('physical_contacts=[contact for contact in state["contacts"] if contact["normal_stiffness_mpa_per_mm"] is not None]',
       '''physical_contacts=[]
    for contact in state["contacts"]:
        if contact["normal_stiffness_mpa_per_mm"] is None:continue
        physical_contacts.append(contact)
        if contact.get("external_rigid_target"):
            target_host=dict(contact,slave_faces=contact["master_faces"],slave_rigid_body=next(b["name"] for b in state["rigid_bodies"] if set(np.unique(contact["master_faces"])).issubset(set(b["nodes"]))))
            target_host["name"]+="_target_host"
            physical_contacts.append(target_host)'''),
      ('int(contact["master_material"] is None),contact_et,interaction_mid)',
       'int(contact["master_material"] is None and not contact.get("external_rigid_target")),contact_et,interaction_mid)'),
      ('if contact.get("target_pilot_node") is not None:\n            stream.write("TSHAP,PILO',
       'if contact.get("target_pilot_node") is not None and not contact.get("external_rigid_target"):\n            stream.write("TSHAP,PILO')
    ]
    for old,new in edits:
        assert text.count(old)==1,old
        text=text.replace(old,new,1)
    return text
