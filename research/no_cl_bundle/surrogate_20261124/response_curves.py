"""Explore segment-level DHI response throughout the evaluated proxy domain."""
import json
import numpy as np
import joblib
import train
from render_summary import prep,style,core,ink,muted,plt

fe=train.fe
root=fe.HERE
native=fe.study.no_cl.read(root/"native_check.json")
acc=fe.study.no_cl.read(root/"accuracy.json")
assert native["passed"] and acc["all_project_heads_pass"]
bundle=joblib.load(root/"surrogate_model.joblib")
anchor=dict.fromkeys(fe.FEATURES,1.)
for i,suffix in enumerate(("34","45")):
    scale=fe.FROZEN["disc_E_scale"][i]
    anchor["AF_E"+suffix+"_mpa"]=3*scale
    anchor["NP_E"+suffix+"_mpa"]=scale
data={}
for level,suffix in zip(fe.DISCS,("34","45")):
    for mode in ("fixed","inverse"):
        rows=[]
        for ratio in np.linspace(.90,1.44,49):
            inputs={**anchor,"DHI_ratio"+suffix:float(ratio)}
            if mode=="inverse":
                for tissue in ("AF","NP"):
                    key=f"{tissue}_E{suffix}_mpa"
                    inputs[key]=anchor[key]/float(ratio)
            y=train.predict(bundle,{"inputs":inputs})
            rows.append({"ratio":float(ratio),"DHI":float(ratio*fe.study.geom.dhi(fe.study.geom.BASE_MEASURE[level])),
                         "outputs":{k:v for k,v in y.items() if k.startswith(level+"/")}})
        data[level+"/"+mode]=rows
fe.write(root/"DHI_response_curves.json",{"scope":"model response with other level held at reference",
         "prediction_source":"validated parametric-FE surrogate","rows_by_segment_and_material_rule":data})
fig,axs=prep("DHI 改变时的力学响应","每次改变一个节段的 DHI，另一节段保持参考值 · 10 N·m 纯力矩与计划书工况")
for ax,(key,title,unit,scope) in zip(axs.flat,core):
    for level,color in zip(fe.DISCS,("#147e85","#d38049")):
        for mode,ls in (("fixed","-"),("inverse","--")):
            rows=data[level+"/"+mode]
            y=[np.mean([v for h,v in row["outputs"].items() if f"/{scope}" in h and h.endswith("/"+key)]) for row in rows]
            ax.plot([r["ratio"] for r in rows],y,color=color,ls=ls,lw=2,
                    label=level.replace("_","–")+" · "+("固定模量" if mode=="fixed" else "逆比模量"))
    ax.set_xlabel("患者 DHI / 参考 DHI",fontsize=9,color=muted)
    ax.set_ylabel("%" if unit=="百分点" else unit,color=muted,fontsize=9)
    style(ax,title)
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,bbox_to_anchor=(.974,.875),loc="upper right",frameon=False,ncol=4,fontsize=9)
fig.text(.06,.028,"逆比模量采用 E = E0 × 参考 DHI / 患者 DHI。纯力矩 ROM 曲线汇总四个方向。",fontsize=9.5,color=muted)
fig.savefig(root/"DHI_response_curves.png",dpi=165)
plt.close(fig)

