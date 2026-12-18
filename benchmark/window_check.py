"""Causal time-domain decomposition sensitivity: both architectures, identical windows."""
import time,argparse
import numpy as np
from scipy.optimize import minimize
from benchmark import CASES, METHODS, Network, reference,metrics,write_csv,OUT
import matplotlib.pyplot as plt

def main(args):
    rows=[]; candidates=[]
    for cn,case in CASES.items():
        nwin=round(case["T"]/args.window)
        edges=np.linspace(0,case["T"],nwin+1)
        t=np.linspace(0,case["T"],2001);ref=reference(t,case)
        trajectories={"t":t,"reference":ref}
        for method in METHODS:
            for seed in args.seeds:
                actual=np.zeros_like(ref);derivative=np.zeros_like(ref)
                initial=np.asarray(case["w0"])
                total=0.; selected=0.; energies=[]; params=[]; max_jump=0.
                for j,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
                    cc={**case,"T":right-left,"w0":initial,"t_offset":left}
                    net=Network(method,cc)
                    train=np.linspace(0,cc["T"],args.points);val=(train[:-1]+train[1:])/2
                    best=None
                    for scale in args.scales:
                        tic=time.perf_counter()
                        res=minimize(net.loss_grad,net.init(seed+100*j,scale),args=(train,),jac=True,
                            method="L-BFGS-B",options={"maxiter":args.iters,"maxfun":args.iters*3,"maxls":50,
                                "ftol":1e-13,"gtol":1e-9,"maxcor":20})
                        seconds=time.perf_counter()-tic;total+=seconds
                        v=net.loss(res.x,val)
                        candidates.append(dict(case=cn,method=method,seed=seed,window=j,left=left,right=right,init_scale=scale,
                            train_loss=res.fun,val_loss=v,iterations=res.nit,evaluations=res.nfev,
                            seconds=seconds,success=bool(res.success)))
                        if best is None or v<best[0]:best=(v,res,scale,seconds)
                    v,res,scale,seconds=best;selected+=seconds;params.append(res.x);energies.append(v)
                    # Use left-closed intervals and include right endpoint only in final window.
                    mask=(t>=left)&((t<right) if j<nwin-1 else (t<=right))
                    actual[mask],derivative[mask],_=net.forward(res.x,t[mask]-left)
                    end,_,_=net.forward(res.x,np.array([cc["T"]]))
                    start,_,_=net.forward(res.x,np.array([0.]))
                    max_jump=max(max_jump,float(np.max(np.abs(start[0]-initial))))
                    initial=end[0]
                m=metrics(t,actual,derivative,ref,case)
                row=dict(case=cn,method=method,seed=seed,windows=nwin,parameters_per_window=163,
                    total_parameters=163*nwin,points_per_window=args.points,
                    validation_loss_mean=float(np.mean(energies)),selected_run_seconds=selected,
                    total_search_seconds=total,initial_condition_jump=max_jump,**m)
                rows.append(row);trajectories[f"{method}_{seed}"]=actual
                print(f"{cn:20s} {method:14s} seed={seed} windows={nwin} L2={m['relative_l2_pct']:.4f}% residual={m['residual_rms']:.4g} total={total:.2f}s",flush=True)
                np.savez_compressed(OUT/f"window_{cn}_{method}_{seed}_weights.npz",p=params,edges=edges)
                write_csv(OUT/"window_runs.csv",rows);write_csv(OUT/"window_candidates.csv",candidates)
        np.savez_compressed(OUT/f"window_{cn}_trajectories.npz",**trajectories)
    summary=[]
    for cn in CASES:
        for method in METHODS:
            rr=[r for r in rows if r["case"]==cn and r["method"]==method]
            item=dict(case=cn,method=method,n_runs=len(rr))
            for key in ["relative_l2_pct","rmse","max_abs_error","residual_rms","selected_run_seconds","total_search_seconds"]+(
                ["energy_balance_defect_pct"] if CASES[cn]["forced"] else ["energy_drift_pct","angular_momentum_drift_pct"]):
                val=[r[key] for r in rr]
                item[key+"_mean"]=float(np.mean(val));item[key+"_std"]=float(np.std(val,ddof=1));item[key+"_median"]=float(np.median(val))
            summary.append(item)
    write_csv(OUT/"window_summary.csv",summary)
    fig,axes=plt.subplots(1,3,figsize=(11,4.2),layout="constrained")
    for ax,cn in zip(axes,CASES):
        d=[r for r in summary if r["case"]==cn]
        ax.bar([0,1],[r["relative_l2_pct_mean"] for r in d],yerr=[r["relative_l2_pct_std"] for r in d],
            capsize=4,color=["#355a93","#c56427"])
        for i,method in enumerate(METHODS):
            v=[r["relative_l2_pct"] for r in rows if r["case"]==cn and r["method"]==method]
            ax.scatter(i+np.linspace(-.08,.08,len(v)),v,c="black",s=12,zorder=5)
        ax.set_xticks([0,1],["tanh","Circular"]);ax.set_title(cn.replace("_"," "));ax.set_ylabel("Relative L2 error (%)");ax.grid(axis="y",alpha=.2)
    fig.suptitle("Matched causal time-window training")
    fig.savefig(OUT/"window_comparison.png",dpi=200);plt.close(fig)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seeds",type=int,nargs="+",default=[11,22,33,44,55])
    ap.add_argument("--window",type=float,default=2.);ap.add_argument("--points",type=int,default=96)
    ap.add_argument("--iters",type=int,default=500);ap.add_argument("--scales",type=float,nargs="+",default=[1.,4.])
    main(ap.parse_args())
