"""Build the complete and selected-case PDFs from the verified synthetic dispatch sweep.

Usage: python report.py RUN_DIR (requires matplotlib, numpy, pandas and PyMuPDF).
"""
from pathlib import Path
import argparse
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd
import pymupdf

SPR = "SPR auto"
METHODS = [SPR, "cuBLAS", "cuSPARSE", "RSR-core", "TCSC"]
BASE = METHODS[1:]
COLORS = dict(zip(METHODS, ["#006859", "#223f78", "#ba6612", "#895890", "#566778"]))
MARKS = dict(zip(METHODS, ["o", "s", "^", "D", "v"]))
STYLES = dict(zip(METHODS, ["-", "--", "-.", ":", "--"]))
INK, MUTED, LINE = "#192e3b", "#4d6370", "#dbe3e5"
FONT = 'DejaVu Sans'
plt.rcParams.update({"font.family": FONT, "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": LINE, "axes.axisbelow": True})


def read_run(run):
    df = pd.read_csv(run / "measurements.csv")
    raw = pd.read_csv(run / "samples.csv.gz")
    plan = pd.read_csv(run / "metadata/design.csv")
    status = json.loads((run / "status.json").read_text())
    keys = ["case_id", "method"]
    dims = ["K", "N", "M", "target_zero_pct"]
    assert status["state"] == "complete" and len(plan) == 672
    assert not plan.duplicated(dims).any() and not plan.case_id.duplicated().any()
    assert len(df) == status["verified_measurements"] == 3360 and len(raw) == status["timing_samples"]
    assert set(raw.method) == set(df.method) == set(METHODS)
    assert not df.duplicated(keys).any() and not raw.duplicated(keys+["round"]).any()
    assert set(plan.case_id) == set(df.case_id) and df.groupby("case_id").size().eq(5).all()
    verify = df.merge(plan, on="case_id", suffixes=("", "_plan"), validate="many_to_one")
    for col in [*dims, "zero_count", "selected_kernel", "selected_k", "seed"]:
        assert verify[col].eq(verify[col+"_plan"]).all()
    assert np.isfinite(raw.ms).all() and (raw.ms > 0).all()
    assert (df.max_error >= 0).all() and (df.max_error <= 0.002*np.sqrt(df.K)).all()
    assert df.verified_rows.eq(df.M.clip(upper=4)).all()
    group = raw.groupby(keys).ms
    indexed = df.set_index(keys).sort_index()
    for val, ref in [(group.median(), "median_ms"), (group.size(), "rounds"),
                     (group.quantile(.25), "q1_ms"), (group.quantile(.75), "q3_ms")]:
        assert val.index.equals(indexed.index) and np.allclose(val, indexed[ref], atol=1e-12, rtol=1e-12)
    w = df.pivot(index="case_id", columns="method", values="median_ms").join(plan.set_index("case_id"))
    for name in METHODS:
        for field in ["q1_ms","q3_ms"]:
            w[name+field] = df[df.method == name].set_index("case_id")[field]
    w["ratio"] = w[BASE].min(axis=1) / w[SPR]
    w["rival"] = w[BASE].idxmin(axis=1)
    w["winner"] = w[METHODS].idxmin(axis=1)
    w["route"] = w.selected_kernel.str.extract(r"spr\.(v\d+)\.cuda")[0]+"/"+w.selected_k.astype(str)
    assert set(w.job_id) == {9718} if "job_id" in w else set(df.job_id) == {9718}
    return df, raw, w.sort_values(dims)


def fig(title, sub, section):
    f=plt.figure(figsize=(12,8.45),facecolor="white")
    f.text(.066,.952,section.upper(),fontsize=9,color=COLORS[SPR],weight="bold")
    f.text(.065,.889,title,fontsize=23,weight="bold")
    f.text(.066,.843,sub,fontsize=10.4,color=MUTED)
    f.add_artist(Line2D([.066,.953],[.08,.08],transform=f.transFigure,color=LINE,lw=.9))
    f.text(.066,.043,"SPR    /    RTX 5060 Ti     •     Synthetic FP32 sweep     •     Job 9718",fontsize=8,color=MUTED)
    return f


def table(f, bounds, headers, rows, widths=None, small=10, emphasize=()):
    ax=f.add_axes(bounds);ax.axis("off")
    t=ax.table(cellText=rows,colLabels=headers,colWidths=widths,loc="center",bbox=[0,0,1,1],cellLoc="right")
    t.auto_set_font_size(False);t.set_fontsize(small)
    for (i,j),cell in t.get_celld().items():
        cell.PAD=.08
        cell.set_linewidth(.55);cell.set_edgecolor("white")
        cell.set_facecolor(("#e5efed" if i==0 else ("#f0f4f4" if i%2 else "#fafbfb")))
        cell.get_text().set_ha("left" if j==0 else "right")
        if i==0 or j in emphasize:cell.get_text().set_weight("bold")
        if j in emphasize and i: cell.get_text().set_color(COLORS[SPR])
    return t


def legend(f, y=.784):
    handles=[Line2D([],[],color=COLORS[m],marker=MARKS[m],ls=STYLES[m],lw=2,ms=5,label=m) for m in METHODS]
    f.legend(handles=handles,ncol=5,loc="center",bbox_to_anchor=(.51,y),frameon=False,fontsize=10)


def lines(ax,t,labels,ms=True,band=True):
    scale=1 if ms else 1000
    x=np.arange(len(t))
    for m in METHODS:
        c=COLORS[m]
        if band:
            ax.fill_between(x,t[m+"q1_ms"].to_numpy()*scale,t[m+"q3_ms"].to_numpy()*scale,color=c,alpha=.12,lw=0)
        ax.plot(x,t[m].to_numpy()*scale,STYLES[m],marker=MARKS[m],color=c,lw=2.25 if m==SPR else 1.45,
                ms=5 if m==SPR else 4, zorder=6 if m==SPR else 3)
    ax.set_yscale("log")
    ax.grid(axis="y",which="major",color=LINE)
    ax.set_xticks(x,labels);ax.tick_params(axis="both",labelsize=8.5,length=3)
    ax.set_xlim(-.22,len(t)-.78)


def num(v):
    return f"{v:.4g}"


class Book:
    def __init__(self,path):
        self.path=path
        self.tmp=path.with_suffix(".work.pdf")
        self.pdf=PdfPages(self.tmp,metadata={"Title":path.stem.replace("_"," "),"Author":"Sparse ternary matrix multiplication project"})
        self.toc=[]
    def add(self,f,title,level=1):
        self.toc.append([level,title,len(self.toc)+1])
        f.text(.951,.043,f"{len(self.toc):02d}",fontsize=9,ha="right",color=MUTED)
        self.pdf.savefig(f);plt.close(f)
    def finish(self,files):
        self.pdf.close()
        with pymupdf.open(self.tmp) as doc:
            doc.set_toc(self.toc)
            for name,data in files.items():doc.embfile_add(name,data,filename=name)
            doc.save(self.path,garbage=4,deflate=True)
        self.tmp.unlink()


def overview(book,w,raw):
    f=fig("Where the dispatcher wins","Each of the 672 workloads contributes once. The comparison uses median synchronized latency.",
          "Complete results   /   synthetic sparse ternary multiplication")
    for x,big,caption in [(.067,"242 / 672","SPR wins against all four"),(.385,"78 / 84","SPR wins at 99% zeros"),(.685,"2.11×","Peak lead over fastest rival")]:
        f.text(x,.73,big,fontsize=28,weight="bold",color=COLORS[SPR]);f.text(x,.686,caption,fontsize=10)
    rows=[]
    for m in BASE:
        z=w[m]/w[SPR]
        rows.append([m,f"{sum(z>1)} / {len(z)}",f"{np.median(z):.2f}×",f"{z.max():.2f}×",str((w.winner==m).sum())])
    table(f,[.067,.36,.88,.246],["Baseline","SPR faster","Median speedup","Peak speedup","Baseline wins outright"],rows)
    f.text(.068,.288,"Small M and high sparsity favor SPR",weight="bold",fontsize=13)
    f.text(.068,.234,"At M = 1 and M = 8, SPR wins 47 of 56 cases at each size. At M = 4096 it wins 6 of 56.\n"
           "cuBLAS wins 378 cases outright. Across all cases the median speedup against the fastest rival is 0.79×.",
           linespacing=1.6,fontsize=11)
    f.text(.068,.135,"Speedup = baseline median / SPR median. Values above 1 favor SPR. Individual baseline peaks may occur in different cases.",fontsize=9,color=MUTED)
    book.add(f,"Results at a glance")

    f=fig("How the sweep was measured","One RTX 5060 Ti (16 GB class)    •    CUDA 12.9    •    driver 615.71.09    •    revision 30a16b9","Methods and data coverage")
    entries=[
     ("Workload","Y = XW with row count M, inner dimension K and output width N. IID ternary weights have equally likely nonzero\nsigns. The seven (K, N) pairs, 12 row counts and eight target zero fractions form a full factorial grid."),
     ("Matched inputs","X uses seed 2401 and W uses 2402. All five methods see identical inputs per case. The same W is reused\nacross M for each shape and zero fraction. Results describe one realization of each weight condition."),
     ("Methods","SPR selects v9, v11 or v12 and width k from shape and measured zero fraction. RSR-core uses k = 2 and one\nGEMV per row. TCSC uses GEMV or tiled SpMM. cuBLAS and cuSPARSE use the repository’s FP32 settings."),
     ("Timing","Three warmups precede 3–11 timed calls. Method order rotates across rounds. Timings include CPU submission\nand GPU synchronization. Preprocessing, binding, transfers, and selector lookup are outside the timed call."),
     ("Verification",f"All 3,360 method results passed the repository’s error threshold on all N columns of the first min(M, 4) rows.\nThe report independently recomputed all medians and quartiles from {len(raw):,} positive individual timings."),
     ("Reading the figures","Shading shows the within-case timing interquartile range (IQR). A win uses strict median ordering; 65 cases\nare within ±5% of parity with the fastest rival. Small margins warrant repetition on fresh inputs."),
     ("Navigating the PDF","The next pages summarize performance by shape and workload. Each shape then has a speedup map and\neight latency curves. The appendix lists every case; the embedded CSV files preserve full precision and every round.")]
    for i,(h,b) in enumerate(entries):
        y=.765-i*.098;f.text(.068,y,h,weight="bold",fontsize=11,color=COLORS[SPR]);f.text(.242,y,b,fontsize=9.8,va="top",linespacing=1.45)
    book.add(f,"Methods, verification and reading guide")

    f=fig("Two dimensions explain much of the spread","Each bar counts cases where SPR beats all four baselines on median latency.","Grid overview")
    for j,(col,xlabel) in enumerate([("M","Input rows M"),("target_zero_pct","Target zero weights (%)")]):
        ax=f.add_axes([.095+j*.47,.22,.385,.49])
        counts=w.groupby(col).ratio.agg(lambda v: (v>1).mean()*100)
        ax.bar(range(len(counts)),counts.values,color=COLORS[SPR],width=.72)
        ax.set_ylim(0,104);ax.set_xticks(range(len(counts)),list(counts.index),rotation=45 if j==0 else 0,ha="right" if j==0 else "center")
        ax.tick_params(labelsize=9);ax.grid(axis="y",color=LINE);ax.set_xlabel(xlabel);ax.set_ylabel("SPR wins (%)")
        ax.set_title("56 cases per row count" if j==0 else "84 cases per sparsity",loc="left",fontsize=12)
    f.text(.067,.113,"The grid gives each tested shape and sparsity equal weight. A deployed workload may have a different distribution.",fontsize=9,color=MUTED)
    book.add(f,"Win rate by M and sparsity")

    f=fig("Shape and route breakdown","Ratios use the fastest non-SPR method in each individual case.","Grid overview")
    rows=[]
    for (k,n),t in w.groupby(["K","N"]):
        rows.append([f"{k:,} × {n:,}",str(len(t)),str(sum(t.ratio>1)),f"{t.ratio.median():.2f}×",f"{t.ratio.max():.2f}×"])
    table(f,[.067,.45,.88,.32],["K × N","Cases","SPR wins","Median ratio","Peak ratio"],rows,emphasize=(2,))
    rows=[]
    for route,t in w.groupby("selected_kernel"):
        rows.append([route,str(len(t)),str(sum(t.ratio>1)),f"{t.ratio.median():.2f}×",f"{t.ratio.max():.2f}×"])
    table(f,[.067,.185,.88,.18],["Selected SPR kernel","Cases","SPR wins","Median ratio","Peak ratio"],rows,emphasize=(2,))
    f.text(.067,.117,"Routes served different workloads. These figures cannot rank v9, v11 and v12 on identical inputs.",fontsize=9,color=MUTED)
    book.add(f,"Shape and dispatcher breakdown")


def setup_page(book,df):
    f=fig("Preparation and timing variability","Equal-weight summaries across 672 cases per method. Preparation was measured separately from execution.","Measurement context")
    rows=[]
    for method in METHODS:
        t=df[df.method==method]; spread=(t.q3_ms-t.q1_ms)/t.median_ms*100
        rows.append([method,f"{t.prep_ms.median():.2f}",f"{t.packed_bytes.median()/2**20:.2f}",
                     f"{spread.median():.2f}%",f"{spread.quantile(.9):.2f}%",f"{t.max_error.max():.3g}"])
    table(f,[.067,.435,.88,.30],["Method","Prep (ms)¹","Bytes (MiB)¹","Relative IQR¹","90th pct. rel. IQR","Max abs. error"],rows)
    f.text(.067,.345,"¹ Median across cases. Relative IQR = (Q3 − Q1) / median within each method and case.",fontsize=10)
    f.text(.067,.264,"Preparation was sampled once and can include library initialization. Kernel-reported storage has method-specific\n"
           "semantics; it does not measure peak device memory or DRAM traffic. These results apply to resident FP32\n"
           "multiplication on one GPU. Full LLM generation, transfer-inclusive latency and other GPUs require separate tests.",
           fontsize=11,linespacing=1.6)
    book.add(f,"Preparation, variability and error")


def shapes(book,w):
    cmap=LinearSegmentedColormap.from_list("performance",["#865126","#eac69d","#faf9f5","#a1d3c8","#006859"])
    norm=TwoSlopeNorm(vmin=-2.15,vcenter=0,vmax=1.15)
    for (k,n),t in w.groupby(["K","N"]):
        label=f"K = {k:,}    N = {n:,}"
        f=fig(label,f"SPR speedup over the fastest of cuBLAS, cuSPARSE, RSR-core and TCSC in each cell. SPR leads in {sum(t.ratio>1)} of 96 cells.","Shape atlas   /   speedup over fastest baseline")
        mat=t.pivot(index="target_zero_pct",columns="M",values="ratio")
        ax=f.add_axes([.11,.25,.82,.49]);im=ax.imshow(np.log2(mat),cmap=cmap,norm=norm,aspect="auto")
        ax.set_xticks(range(len(mat.columns)),mat.columns);ax.set_yticks(range(len(mat)),[f"{z}%" for z in mat.index])
        ax.set_xlabel("Input rows M");ax.set_ylabel("Target zero weights")
        for i,row in enumerate(mat.to_numpy()):
            for j,v in enumerate(row):
                ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=9.3,
                        weight="bold" if v>1 else "normal",color="white" if v<.32 or v>1.77 else INK)
        cax=f.add_axes([.255,.157,.49,.021])
        cb=f.colorbar(im,cax=cax,orientation="horizontal",ticks=np.log2([.25,.5,1,1.5,2]))
        cb.ax.set_xticklabels(["0.25×","0.50×","1.00×","1.50×","2.00×"])
        f.text(.5,.098,"Baseline median / SPR median    •    Green and values above 1 favor SPR",ha="center",fontsize=9,color=MUTED)
        book.add(f,f"{k} × {n} | speedup map")
        for zs in ([0,35,50,60],[70,80,90,99]):
            f=fig(label,"Median synchronized latency in ms on a logarithmic scale. Shading spans Q1–Q3. M values are discrete sweep points.","Shape atlas   /   all five implementations")
            legend(f,.792)
            # Consistent vertical range across all eight panels for this weight shape.
            lo=min(t[m+"q1_ms"].min() for m in METHODS)*.78
            hi=max(t[m+"q3_ms"].max() for m in METHODS)*1.23
            for j,z in enumerate(zs):
                v=t[t.target_zero_pct==z].sort_values("M")
                ax=f.add_axes([.088+(j%2)*.473,.478-(j//2)*.328,.395,.232])
                lines(ax,v,v.M);ax.set_ylim(lo,hi)
                ax.set_title(f"{z}% zero weights",loc="left",fontsize=10,weight="bold")
                ax.set_ylabel("Latency (ms)",fontsize=9)
                ax.tick_params(axis="x",labelsize=7.6,rotation=33)
                if j>=2: ax.set_xlabel("Input rows M",fontsize=9)
            book.add(f,f"Latency curves | {zs[0]}–{zs[-1]}% zeros",2)


def timing_table(f,t,bounds,first,labels):
    rows=[]
    for lab,(_,r) in zip(labels,t.iterrows(),strict=True):
        rows.append([str(lab),r.route,*[num(r[m]) for m in METHODS],r.rival,f"{r.ratio:.3f}×"])
    tab=table(f,bounds,[first,"SPR / k",*METHODS,"Fastest rival","Ratio"],rows,
              widths=[.09,.105,.115,.115,.115,.115,.105,.15,.09],small=8.8,emphasize=(2,))
    for i,(_,r) in enumerate(t.iterrows(),1):
        cell=tab[i,2+METHODS.index(r.winner)]
        cell.set_facecolor("#d4e8e3");cell.get_text().set_weight("bold")


def appendix(book,w):
    for (k,n),t in w.groupby(["K","N"]):
        for offset in range(0,8,2):
            zs=sorted(t.target_zero_pct.unique())[offset:offset+2]
            f=fig(f"K = {k:,}    N = {n:,}","Median latency in ms. Tinted cell marks the fastest method. Ratio = fastest rival / SPR.","Numerical appendix   /   all 672 workloads")
            for j,z in enumerate(zs):
                subset=t[t.target_zero_pct==z].sort_values("M")
                top=.793-.351*j
                f.text(.067,top,f"{z}% target zeros",weight="bold",fontsize=11)
                timing_table(f,subset,[.065,top-.32,.89,.305],"M",subset.M)
            book.add(f,f"Tables {k} × {n} | {zs[0]}% and {zs[1]}%",1 if offset==0 else 2)


def highlight_specs(w):
    def pick(**kw):
        t=w
        for key,v in kw.items(): t=t[t[key]==v]
        return t
    return [
        ("01_peak_square","The peak all-baseline speedup","K = N = 4,096   •   M = 8   •   all eight sparsities",
         pick(K=4096,N=4096,M=8).sort_values("target_zero_pct"),"zeros",
         "At 99% zeros, SPR takes 19.21 µs versus 40.57 µs for cuSPARSE, the closest rival.\nSPR leads at every measured sparsity in this slice; the margin at 35% is only 1.02×."),
        ("02_small_batch","A win at moderate sparsity","K = 1,024   •   N = 4,096   •   M = 2   •   all eight sparsities",
         pick(K=1024,N=4096,M=2).sort_values("target_zero_pct"),"zeros",
         "SPR leads in seven of eight cases, including 1.74× at 0% and 1.76× at 35% zeros.\nAt 99% zeros a baseline pulls ahead. Higher sparsity does not guarantee a larger SPR lead."),
        ("03_wide_scaling","Scaling the widest projection","K = 4,096   •   N = 14,336   •   99% zeros   •   all twelve row counts",
         pick(K=4096,N=14336,target_zero_pct=99).sort_values("M"),"M",
         "SPR leads at 11 of 12 row counts. Its largest margin is 1.74× at M = 32.\nAt M = 4,096 the lead is 1.12× over cuSPARSE; at M = 2 the fastest baseline wins."),
        ("04_weight_shapes","High-sparsity results across weight shapes","M = 8   •   99% zeros   •   all seven weight shapes",
         pick(M=8,target_zero_pct=99).sort_values(["K","N"]),"shape",
         "The square 4,096 shape shows the largest margin, followed by the square 2,560 shape.\nComparing the entire shape sweep shows how much that advantage varies with K and N."),
        ("05_maximum_problem","The crossover at maximum size","M = 4,096   •   K = 4,096   •   N = 14,336   •   all eight sparsities",
         pick(M=4096,K=4096,N=14336).sort_values("target_zero_pct"),"zeros",
         "At 50% zeros, cuBLAS takes 28.02 ms and SPR takes 80.26 ms. At 99%, SPR takes\n4.455 ms versus 4.992 ms for cuSPARSE and 26.16 ms for cuBLAS."),
    ]


def axis_labels(t,key):
    if key=="zeros":return [f"{z}%" for z in t.target_zero_pct],"Target zero weights"
    if key=="M":return list(t.M),"Input rows M"
    return [f"{k:,} ×\n{n:,}" for k,n in zip(t.K,t.N)],"Weight shape K × N"


def highlights(run,w,df,raw):
    dest=run/"plots";dest.mkdir(exist_ok=True)
    book=Book(run/"SPR_highlights.pdf");specs=highlight_specs(w)
    chosen=w.loc[w.index.isin(set().union(*(set(x[3].index) for x in specs)))]
    f=fig("Five views of SPR’s strongest results","Selected slices from the 672-workload sweep. Each figure includes every measured point on its chosen axis.","Selected results   /   companion to the plot folder")
    rows=[[name.split("_")[0],title,str(len(t)),f"{sum(t.ratio>1)} / {len(t)}",f"{t.ratio.max():.2f}×"]
          for name,title,_,t,_,_ in specs]
    table(f,[.066,.47,.886,.29],["Figure","Measurement slice","Points","SPR wins","Max vs fastest rival"],rows,widths=[.10,.43,.13,.16,.18],emphasize=(3,))
    f.text(.068,.375,f"The five plots cover {len(chosen)} distinct workloads. The square case with the global peak anchors the selection.\n"
           "The other views show a moderate-sparsity win, scaling in M, sensitivity to weight shape, and the\n"
           "largest tested multiplication. Losses along these slices are retained.",fontsize=11,linespacing=1.5)
    f.text(.068,.205,"Latencies are synchronized FP32 wall times with resident data on one RTX 5060 Ti. Shading shows Q1–Q3.\n"
           "Speedup divides the fastest rival’s median by SPR’s median at each point. These selected cases describe\n"
           "specific strengths; the complete grid gives 242 outright SPR wins in 672 workloads.",fontsize=10,linespacing=1.5)
    book.add(f,"Selection and scope")
    for name,title,sub,t,key,caption in specs:
        labels,xlabel=axis_labels(t,key)
        f=fig(title,sub,"Selected results   /   figure "+name[:2])
        legend(f,.789)
        ax=f.add_axes([.097,.346,.525,.359]); lines(ax,t,labels)
        if key=="M":ax.tick_params(axis="x",rotation=35)
        ax.set_ylabel("Median latency (ms, log scale)");ax.set_xlabel(xlabel)
        ax2=f.add_axes([.710,.346,.228,.359])
        ax2.plot(range(len(t)),t.ratio,"o-",lw=2,color=COLORS[SPR],ms=4)
        ax2.axhline(1,color="#858585",ls="--",lw=1)
        ax2.set_ylim(0,max(1.6,t.ratio.max()*1.17))
        ax2.set_xlim(-.25,len(t)-.75);ax2.yaxis.set_major_locator(MaxNLocator(5))
        ax2.set_title("Lead over fastest rival",loc="left",fontsize=10,weight="bold")
        ax2.grid(axis="y",color=LINE)
        ax2.set_ylabel("Speedup (×)",fontsize=9)
        show=np.unique(np.linspace(0,len(t)-1,3,dtype=int));ax2.set_xticks(show,[labels[i] for i in show],fontsize=8)
        ax2.set_xlabel(xlabel,fontsize=9)
        f.text(.068,.205,caption,fontsize=11,linespacing=1.55)
        f.text(.068,.112,"Median of timed calls; shading spans the middle 50%. Discrete sweep points are equally spaced.",fontsize=9,color=MUTED)
        f.savefig(dest/(name+".pdf"));f.savefig(dest/(name+".png"),dpi=180)
        book.add(f,title)
    for name,title,sub,t,key,_ in specs:
        labels,xlabel=axis_labels(t,key)
        f=fig(title,sub,"Selected numerical results   /   figure "+name[:2])
        labels=[str(q).replace("\n"," ") for q in labels]
        timing_table(f,t,[.065,.28,.89,.46],{"M":"M","shape":"K × N","zeros":"Zeros"}[key],labels)
        f.text(.067,.178,"All times in ms. SPR / k identifies kernel and block width. Ratio = fastest rival’s median / SPR’s median.",fontsize=10)
        book.add(f,"Data | "+title)
    sub_df=df[df.case_id.isin(chosen.index)]
    sub_raw=raw[raw.case_id.isin(chosen.index)]
    book.finish({"selected_measurements.csv":sub_df.to_csv(index=False).encode(),
                 "selected_samples.csv.gz":gzip.compress(sub_raw.to_csv(index=False).encode())})
    return book,chosen


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);run=p.parse_args().run
    df,raw,w=read_run(run)
    complete=Book(run/"SPR_complete.pdf")
    overview(complete,w,raw);setup_page(complete,df);shapes(complete,w);appendix(complete,w)
    complete.finish({file:(run/file).read_bytes() for file in ["measurements.csv","samples.csv.gz","metadata/design.csv","status.json"]})
    chosen_book,chosen=highlights(run,w,df,raw)
    print(f"{len(complete.toc)} full-report pages; {len(chosen_book.toc)} highlights pages; "
          f"{len(chosen)} unique highlighted cases; {len(df)} verified medians; {len(raw)} rounds.")

if __name__=="__main__":
    main()
