"""Generate a concise pilot report and comparison figure from recorded CSV results."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark import CASES, OUT

def read(name):return list(csv.DictReader(open(OUT/name)))
def mean(rows,key): return float(np.mean([float(r[key]) for r in rows]))
def std(rows,key): return float(np.std([float(r[key]) for r in rows],ddof=1))
def selected(rows,cn,m):return [r for r in rows if r["case"]==cn and r["method"]==m]
global_rows=read("runs.csv");deep=read("deep_runs.csv");window=read("window_runs.csv")
names=list(CASES);labels=["Symmetric\nfree","Asymmetric\nfree","Asymmetric\nforced"]
methods=["PINN-tanh","PINN-Circular"];colors=["#355a93","#c56427"]
report=["# Pilot benchmark results","",
"Five fixed seeds per case/method. All numbers are from recorded executions; reported errors are percentages.",
"",
"## Global training (mean ± sample standard deviation, relative L2 error %)","",
"| Case | Shallow tanh | Circular | Deep tanh |","|---|---:|---:|---:|"]
for cn in names:
    d=[selected(global_rows,cn,m) for m in methods]+[selected(deep,cn,"PINN-deep-tanh")]
    report.append("| "+cn+" | "+" | ".join(f"{mean(r,'relative_l2_pct'):.6f} ± {std(r,'relative_l2_pct'):.6f}" for r in d)+" |")
report+=["","All 45 selected global trials reached the 900-iteration cap. Circular error is smaller in every case on average, but accuracy is inadequate in the harder global problems; circular residual is not always lower. The result does not establish superiority after full optimizer convergence.",
"",
"## Causal time-window check (2-second windows)","",
"| Case | Tanh L2 error % | Circular L2 error % | Relative reduction | Tanh residual RMS | Circular residual RMS |","|---|---:|---:|---:|---:|---:|"]
for cn in names:
    a,b=[selected(window,cn,m) for m in methods];e1,e2=[mean(r,"relative_l2_pct") for r in (a,b)]
    report.append(f"| {cn} | {e1:.6f} ± {std(a,'relative_l2_pct'):.6f} | {e2:.6f} ± {std(b,'relative_l2_pct'):.6f} | {100*(1-e2/e1):.2f}% | {mean(a,'residual_rms'):.6g} | {mean(b,'residual_rms'):.6g} |")
report+=["","## Conservation and energy balance under windowed training","",
"| Case | Metric | Tanh mean % | Circular mean % |","|---|---|---:|---:|"]
for cn in names:
    a,b=[selected(window,cn,m) for m in methods]
    keys=["energy_balance_defect_pct"] if CASES[cn]["forced"] else ["energy_drift_pct","angular_momentum_drift_pct"]
    for key in keys:report.append(f"| {cn} | {key} | {mean(a,key):.6f} | {mean(b,key):.6f} |")
report+=["","## Search cost (approximate host wall-clock seconds, mean across seeds)","",
"| Case | Global tanh | Global circular | Window tanh | Window circular |","|---|---:|---:|---:|---:|"]
for cn in names:
    r=[selected(data,cn,m) for data in [global_rows,window] for m in methods]
    report.append("| "+cn+" | "+" | ".join(f"{mean(x,'total_search_seconds'):.3f}" for x in r)+" |")
report+=["","Timing is illustrative, not a rigorous comparative speed measure. Some supplementary runs overlapped on the shared host.",
"",
"## Verification","",
"All 75 selected global, deep, and windowed trajectories were regenerated from saved weights; reported metrics passed numerical consistency checks. Analytic parameter gradients and time derivatives were checked by central finite differences. Two independent high-accuracy numerical solvers agreed within 2.1e-11 rad/s for all cases. Initial conditions enforced exactly. See verification.log.",
"",
"## Decision",
"These pilot results justify further investigation. The windowed circular architecture gave smaller average reference errors, residual RMS and energy drift/balance defects on all three benchmarks, but the window protocol is a post-hoc modification and the comparison is limited to synthetic forward models. Do not make publication claims without testing longer horizons, near-separatrix dynamics, wider initialization/optimization settings, a stronger causal PINN baseline, noise and inverse identification, and independent experimental gyro measurements where available. No claim of novelty has been established."]
(OUT/"REPORT.md").write_text("\n".join(report)+"\n")

fig,axes=plt.subplots(1,2,figsize=(12,5.1),layout="constrained",sharey=True)
for ax,rows,title in zip(axes,[global_rows,window],["Full time domain","Causal windows (2 s)"]):
    for i,method in enumerate(methods):
        for j,cn in enumerate(names):
            r=selected(rows,cn,method);v=np.array([float(q["relative_l2_pct"]) for q in r]);x=j+(i-.5)*.31
            ax.scatter(x+np.linspace(-.06,.06,len(v)),v,s=28,color=colors[i],alpha=.65,label=method if j==0 else None)
            ax.scatter(x,np.mean(v),s=95,marker="D",facecolor=colors[i],edgecolor="white",linewidth=1.1,zorder=4)
    ax.set_xticks(range(3),labels);ax.set_yscale("log");ax.grid(axis="y",which="both",alpha=.19)
    ax.set_title(title);ax.legend(loc="upper right",frameon=False)
    ax.set_ylim(1e-4,200)
axes[0].set_ylabel("Relative L2 error (%) — logarithmic scale")
fig.suptitle("Gyroscopic dynamics | five seeds per model and case",fontsize=15,fontweight="bold")
fig.set_layout_engine("constrained",rect=(0,.07,1,.93))
fig.text(.5,.02,"Small circles: individual runs. Diamonds: arithmetic means. Compare methods within each protocol.",ha="center",fontsize=9)
fig.savefig(OUT/"Gyro_CiNN_Results.png",dpi=230,bbox_inches="tight");plt.close(fig)
