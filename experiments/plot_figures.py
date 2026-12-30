"""Recreate the Phase 4 figures solely from persisted measurements."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"_spark_tmp"/"mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, GREEN, PURPLE, SKY, GOLD = "#0072B2","#D55E00","#009E73","#CC79A7","#56B4E9","#E69F00"
INK = "#162B3A"
COLORS = [BLUE, ORANGE, GREEN, PURPLE, GOLD]
mpl.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":12,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":13,
    "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
    "axes.edgecolor":"#B4C0CA", "axes.labelcolor":INK, "text.color":INK,
    "xtick.color":INK, "ytick.color":INK, "ytick.major.size":0,
    "axes.axisbelow":True, "axes.grid":True,"axes.grid.axis":"y",
    "grid.color":"#DEE6EB","grid.linewidth":.7, "lines.linewidth":2,
    "lines.markersize":5, "legend.frameon":False,"legend.fontsize":9,
    "axes.labelpad":7,"figure.facecolor":"white","axes.facecolor":"white"})


def read(name):
    return pd.read_csv(RESULTS / (name+".csv"), float_precision="round_trip")


def panels(n=2, size=(12,4.8)):
    fig, axes = plt.subplots(1,n,figsize=size,layout="constrained")
    fig.get_layout_engine().set(w_pad=.13,h_pad=.13,wspace=.055)
    return fig, axes


def save(fig, name):
    out = RESULTS/"figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out/(name+".png"), dpi=300)
    if os.environ.get("PHASE4_PREVIEWS"):
        fig.savefig(ROOT/"_spark_tmp"/(name+".png"), dpi=85)
    plt.close(fig)
    print(name)


def line(ax,x,y,i,label,**kwargs):
    ax.plot(x,y,marker="osD^v"[i],color=COLORS[i],label=label,**kwargs)


def exp1():
    df = read("exp1_accuracy")
    fig,(a,b) = panels()
    for i,(key,label) in enumerate([("rf","Random forest"),("lr","Logistic regression"),("mlp","MLP")]):
        t = df[df.model==key]
        line(a,t.m,t.mae,i,label)
    t = df[df.model=="rf"]
    for i,(col,label) in enumerate([("hoeffding","Hoeffding"),("mp1_mean","MP, fixed"),
                                    ("mp6_mean","MP, six looks"),("sym_mean","Block, symmetric"),
                                    ("prpl_mean","Block, weighted")]):
        line(b,t.m,t[col],i,label,linestyle="--" if i==4 else "-")
    for ax in (a,b):
        ax.set(xscale="log",yscale="log",xlabel="Cumulative permutations")
        ax.set_xticks(t.m, ["100","250","500","1k","2.5k","5k","10k"])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=3)
    a.set_yticks([.0004,.001,.002,.004,.008])
    b.set_yticks([.004,.01,.025,.05,.10,.20,.40])
    a.set(title="A   Error against exact SHAP",ylabel="Mean absolute error")
    b.set(title="B   Confidence radii for the random forest",ylabel="Mean radius across ten features")
    save(fig,"exp1_accuracy")


def exp2():
    df=read("exp2_coverage").set_index("method")
    assert (df.trials==200).all()
    fig,(a,b)=panels(size=(12,4.5))
    for ax,keys,labels in [
        (a,["hoeffding","mp1","prpl","precision","sign_or_precision"],
         ["Hoeffding","MP","Block","Block · precision","Block · sign or precision"]),
        (b,["wald_fixed","wald_anytime","bonf_wald_fixed","bonf_wald_anytime",
            "elevation_fixed","elevation_anytime"],
         ["Ten features · fixed","Ten features · peek","Bonferroni · fixed","Bonferroni · peek",
          "Elevation · fixed","Elevation · peek"])]:
        ax.grid(False)
        ax.axvline(95,ls="--",color=INK,lw=1.1)
        for i,key in enumerate(keys):
            r=df.loc[key]
            color=ORANGE if key.endswith("anytime") else (GREEN if i>=3 and ax==a else BLUE)
            ax.errorbar(r.coverage*100,i,xerr=[[100*(r.coverage-r.low)],[100*(r.high-r.coverage)]],
                        color=color,fmt="o",capsize=4,markersize=6)
        ax.set_yticks(range(len(labels)),labels)
        ax.set_ylim(len(labels)-.5,-.5)
        ax.set_xlabel("Coverage (%) with 95% Wilson intervals")
        ax.grid(axis="y",linewidth=.5)
    a.set(xlim=(94.5,100.4),title="A   Fixed and adaptive bounds")
    b.set(xlim=(-3,103),title="B   Wald intervals over 200 trials")
    b.set_xticks([0,20,40,60,80,95])
    save(fig,"exp2_coverage")


def exp3():
    df=read("exp3_parallel")
    t=df[(df.k==20)&(df.backend!="numpy")]
    assert len(t)==48
    fig,(a,b)=panels()
    for ax,path,title in [(a,"A","A   Native MLlib"),(b,"B","B   NumPy partitions")]:
        for i,core in enumerate([1,2,4,8]):
            part=t[(t.cores==core)&(t.backend==path)].sort_values("partitions")
            line(ax,part.partitions,part.speedup,i,f"local[{core}]")
        ax.axhline(1,color=INK,lw=1,ls="--")
        ax.set(xscale="log",xlabel="Partitions",ylabel="Speedup vs P = 1 on the same master",title=title)
        ax.set_xticks([1,2,4,8,16,32],["1","2","4","8","16","32"])
        ax.minorticks_off()
        ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,-.22))
        ax.set_ylim(0,1.12*t.speedup.max())
    save(fig,"exp3_speedup")

    fig,(a,b)=panels(size=(12,5))
    p=t[t.cores==8].sort_values("partitions")
    for i,(key,label) in enumerate([("numpy","Sequential"),("A","Native MLlib"),("B","NumPy partitions")]):
        rows=df[df.backend==key]
        if key!="numpy":
            rows=rows[(rows.cores==8)&(rows.partitions==8)]
        line(a,range(3),rows.sort_values("k").seconds,i,label)
    a.set_xticks(range(3),["1 × 200","5 × 500","20 × 5,000"])
    a.set(title="A   RF runtime at matched sample counts",yscale="log",xlabel="Plots × permutations",
          ylabel="Wall time (seconds)")
    a.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))
    pa,pb=p[p.backend=="A"],p[p.backend=="B"]
    line(b,pa.partitions,pa.sql_write.replace(0,np.nan)/1e6,1,"A · SQL writes")
    if pa[pa.partitions==1].sql_write.item()==0:
        b.text(.02,.55,"A wrote 0 bytes at P = 1",transform=b.transAxes,color=ORANGE,fontsize=9)
    line(b,pb.partitions,pb.edge_bytes/1e6,2,"B · serialized summaries")
    line(b,pb.partitions,pb.raw_bytes/1e6,0,"Raw draws",linestyle="--")
    b.set(xscale="log",yscale="log",title="B   Traffic for 20 plots × 5,000 draws",
          xlabel="Partitions",ylabel="Megabytes (decimal)")
    b.set_xticks([1,2,4,8,16,32],["1","2","4","8","16","32"])
    b.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))
    for ax in (a,b):
        ax.minorticks_off()
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2)
    save(fig,"exp3_crossover")


def exp4():
    raw=read("exp4_instances")
    summary=read("exp4_adaptive")
    matched=read("exp4_matched")
    assert len(raw)==900 and len(summary)==18
    methods=[("mp6","MP · six looks"),("precision","Block · precision"),
             ("sign_or_precision","Block · sign or precision")]
    taus=[.03,.02,.01]
    fig,axes=plt.subplots(2,3,figsize=(13,6.6),layout="constrained",sharey=True)
    stages=[500,1000,2000,4000,8000,16000]
    for i,paired in enumerate([False,True]):
        for j,tau in enumerate(taus):
            a=axes[i,j]
            for h,(method,label) in enumerate(methods):
                sub=raw[(raw.paired==paired)&(raw.tau==tau)&(raw.method==method)]
                counts=sub.units.value_counts().reindex(stages,fill_value=0)
                a.bar(np.arange(6)+(h-1)*.26,counts,width=.245,color=COLORS[h],label=label)
            a.set_xticks(range(6),["500","1k","2k","4k","8k","16k"])
            a.set(ylim=(0,53),title=("Paired" if paired else "Standard")+f"   ·   τ = {tau:.2f}")
            if tau==.01:
                capped=raw[(raw.paired==paired)&(raw.tau==tau)&(~raw.certified)]
                if len(capped)==100:
                    a.text(.015,.88,"MP and precision\nhit the cap",transform=a.transAxes,
                           va="top",color=INK,fontsize=9)
            if not j:
                a.set_ylabel("Plots stopping or capped")
            if i:
                a.set_xlabel("Independent units")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=3)
    save(fig,"exp4_stopping")

    fig,(a,b)=panels(size=(12,4.9))
    for i,(method,label) in enumerate(methods):
        t=summary[(~summary.paired)&(summary.method==method)].set_index("tau").loc[taus]
        a.bar(np.arange(3)+(i-1)*.25,t.eval_saved_pct,.24,color=COLORS[i],label=label)
    a.set_xticks(range(3),[f"{tau:.2f}" for tau in taus])
    a.set(title="A   Standard sampling vs 16,000 draws",xlabel="Target radius τ",
          ylabel="Model evaluations saved (%)",ylim=(0,100))
    for i,key in enumerate([False,True]):
        t=matched[(matched.paired==key)&(matched.tau==.02)].sort_values("evaluations")
        line(b,t.evaluations/1e6,t.mean_sym,i,"Paired" if key else "Standard")
    b.set(title="B   Equal evaluation budgets",xlabel="Total RF evaluations (millions)",
          ylabel="Mean symmetric radius",xscale="log",yscale="log")
    ticks=t.evaluations.to_numpy()/1e6
    b.set_xticks(ticks,[f"{v:.2f}" for v in ticks])
    b.set_yticks([.005,.01,.02,.05,.1,.2])
    b.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))
    b.minorticks_off()
    for ax in (a,b):
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.21),ncol=2)
    save(fig,"exp4_savings")


def exp5():
    t=read("exp5_scalability")
    assert len(t)==40
    t=t[t.partitions==8].sort_values("rows")
    fig,(a,b,c)=panels(3,(14,4.9))
    for i,d in enumerate([10,14,30,54,12]):
        group=t[t.players==d]
        x=group.rows/1000
        label="12 grouped" if d==12 else f"{d} raw"
        if d!=12:
            line(a,x,group.fit_seconds,i,label)
        line(b,x,group.shap_seconds,i,label)
        line(c,x,group.peak_driver_bytes/(1024**3),i,label)
    a.set(title="A   RF training",ylabel="Fit time (seconds)")
    b.set(title="B   Backend B",ylabel="SHAP time (seconds)")
    c.set(title="C   Driver memory",ylabel="Peak Python + JVM RSS (GiB)")
    for ax in (a,b,c):
        ax.set_xticks([50,100,250,495],["50","100","250","495"])
        ax.set_xlabel("Training rows (thousands)")
        ax.set_ylim(bottom=0)
    fig.legend(*b.get_legend_handles_labels(),loc="outside lower center",ncol=5)
    save(fig,"exp5_scalability")


if __name__=="__main__":
    for draw in (exp1,exp2,exp3,exp4,exp5):
        draw()
