"""Plot FE sensitivity and independent surrogate/CT comparison results."""
from pathlib import Path
from statistics import mean
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text(encoding="utf-8-sig"))

for font in ("msyh.ttc","msyhbd.ttc"):
    font_manager.fontManager.addfont('external_data/'+font)
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
bg,ink,muted="#f4f7f8","#173344","#4f6472"
core=[
    ("ROM_deg","10 N·m 纯力矩 ROM","°","rom_"),
    ("sROM_deg","压缩载荷下 sROM","°","study_summary"),
    ("posterior_bulge_mm","椎间盘后方最大膨出","mm","study_summary"),
    ("af_posterior_peak_vm_mpa","后方纤维环峰值应力","MPa","study_summary"),
    ("np_peak_vm_mpa","髓核峰值等效应力","MPa","study_summary"),
    ("af_posterior_peak_principal_pct","后方纤维环最大主应变","百分点","study_summary"),
]
levels=("L3_L4","L4_L5")
acc=read("accuracy.json")
external=read("external_surrogate.json")["statistics"]
patient=read("patient_comparison.json")["absolute_difference_by_head"]["fixed"]
sensitivity=read("sensitivity.json")["mean_absolute_response_rank_by_output"]

def matching(items,key,scope,level=None):
    return [value for name,value in items.items() if name.endswith("/"+key)
            and f"/{scope}" in name and (level is None or name.startswith(level+"/"))]

def prep(title,subtitle,hspace=.48):
    fig,axs=plt.subplots(2,3,figsize=(15.8,8.1),facecolor=bg)
    fig.subplots_adjust(left=.085,right=.976,top=.80,bottom=.115,wspace=.29,hspace=hspace)
    fig.text(.058,.941,title,color=ink,fontsize=25,weight="bold")
    fig.text(.06,.894,subtitle,color=muted,fontsize=11.5)
    return fig,axs

def style(ax,title):
    ax.set_facecolor(bg)
    ax.grid(axis="y",color="#dce6ea",linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_title(title,loc="left",fontsize=13,pad=10,color=ink,weight="bold")
    ax.tick_params(length=0,labelcolor=muted)
    for spine in ax.spines.values():spine.set_visible(False)

fig,axs=prep("代理精度与患者几何差异","32 组留出参数化模型 · 14 例独立病例 · 各面板显示对应指标的平均绝对差")
for ax,(key,title,unit,scope) in zip(axs.flat,core):
    sources=(acc["held_out_test"],external["parametric_FE"],patient)
    vals=[mean(v["MAE"] for v in matching(s,key,scope)) for s in sources]
    high=max(vals)
    ax.bar(range(3),vals,color=["#8aa4b6","#197d87","#d78054"],width=.57)
    for x,value in enumerate(vals):
        ax.text(x,value+high*.03,f"{value:.3g}",ha="center",va="bottom",color=ink,fontsize=10)
    ax.set_ylim(0,high*1.24)
    ax.set_xticks(range(3),["留出代理\n对参数化 FE","病例代理\n对参数化 FE","病例参数化 FE\n对自身 CT"],fontsize=9)
    ax.set_ylabel("平均绝对差 / "+unit,color=muted,fontsize=9)
    style(ax,title)
fig.text(.059,.024,"病例对照使用相同输入、模量和载荷。图中每项合并两个节段。",fontsize=9.5,color=muted)
fig.savefig(root/"accuracy_and_ct_comparison.png",dpi=165)
plt.close(fig)

fig,axs=prep("DHI 各测量量与弹性模量的敏感度","P11、P06、P22 三个参数化输入点 · 各输入单独增加 1% 时的平均绝对响应")
for ax,(key,title,unit,scope) in zip(axs.flat,core):
    for i,(level,suf,color) in enumerate(zip(levels,("34","45"),("#147e85","#d38049"))):
        ranks=matching(sensitivity,key,scope,level)
        vars=[f"{level}/{m}" for m in ("a","c","n","o")]+[f"AF_E{suf}_mpa",f"NP_E{suf}_mpa"]
        values=[mean(dict(r)[factor] for r in ranks) for factor in vars]
        ax.bar(np.arange(6)+(i-.5)*.34,values,width=.32,color=color,label=level.replace("_","–"))
    ax.set_xticks(range(6),["a","c","n","o","纤维环 E","髓核 E"],fontsize=9)
    ax.set_ylabel(unit+" / 输入变化 1%",color=muted,fontsize=9)
    style(ax,title)
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.97,.886),frameon=False,ncol=2)
fig.text(.059,.033,"a、c 为前后缘盘高，n、o 为上下终板前后径。四项测量通过 DHI 比值传递。每组柱显示同节段输入。",fontsize=9.5,color=muted)
fig.savefig(root/"input_sensitivity.png",dpi=165)
plt.close(fig)

