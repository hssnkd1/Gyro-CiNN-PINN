"""Reproducible physics-informed gyro benchmark, NumPy/SciPy only."""
import argparse, json, time, platform
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.integrate import solve_ivp, cumulative_trapezoid
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
CASES = {
    "symmetric_free": dict(I=[1., 1., 1.8], w0=[.8, .2, 2.], T=10., forced=False),
    "asymmetric_free": dict(I=[1., 1.5, 2.1], w0=[1., .8, 2.], T=12., forced=False),
    "asymmetric_forced": dict(I=[1., 1.4, 1.9], w0=[.7, -.5, 1.7], T=12., forced=True),
}
METHODS = {"PINN-tanh": 32, "PINN-Circular": 20}
H = 163  # 32*5+3 == 20*8+3 == 163 parameters
def torque(t, case):
    t = np.atleast_1d(t) + case.get('t_offset', 0.)
    return (np.column_stack([.18*np.sin(1.3*t), .13*np.cos(.8*t), .09*np.sin(.6*t+.4)])
            if case["forced"] else np.zeros((len(t),3)))

def rhs(t, y, case):
    I = np.asarray(case["I"])
    c = (np.roll(I,-1)-np.roll(I,-2))/I
    return c*y[:,[1,2,0]]*y[:,[2,0,1]]+torque(t,case)/I

def reference(t,case):
    sol=solve_ivp(lambda s,y: rhs(s,y[None,:],case)[0],(0,case["T"]),
                  case["w0"],t_eval=t,rtol=1e-12,atol=1e-14,method="DOP853")
    if not sol.success: raise RuntimeError(sol.message)
    return sol.y.T

class Network:
    def __init__(self, name, case):
        self.name=name; self.case=case; self.n=METHODS[name]
        self.circular = name=="PINN-Circular"
        self.k=self.n*(2 if self.circular else 1)
        self.T=case["T"]; self.w0=np.asarray(case["w0"])
        self.c=(np.roll(case["I"],-1)-np.roll(case["I"],-2))/np.asarray(case["I"])
        assert 2*self.n+3*self.k+3==H
    def init(self, seed, scale):
        rng=np.random.default_rng(seed)
        a=rng.uniform(-scale,scale,self.n)
        b=rng.uniform(-1,1,self.n)
        W=rng.normal(0,.15/np.sqrt(self.k),(self.k,3))
        return np.concatenate([a,b,W.ravel(),np.zeros(3)])
    def unpack(self,p):
        n=self.n
        return p[:n],p[n:2*n],p[2*n:-3].reshape(self.k,3),p[-3:]
    def forward(self,p,t):
        a,b,W,d=self.unpack(p)
        x=(2*t/self.T-1)[:,None]; g=(t/self.T)[:,None]
        z=x*a+b
        if self.circular:
            S,C=np.sin(z),np.cos(z)
            F=np.concatenate([S,C],axis=1)
            D=np.concatenate([C,-S],axis=1)
            DD=-F
            A=np.tile(a,2)
        else:
            F=np.tanh(z); D=1-F*F; DD=-2*F*D; A=a
        Ft=D*A*(2/self.T)
        h=F@W+d
        y=self.w0+g*h
        yt=h/self.T+g*(Ft@W)
        return y,yt,(x,g,F,D,DD,A,Ft,W)
    def loss(self,p,t):
        y,yt,cache=self.forward(p,t)
        r=yt-rhs(t,y,self.case)
        return np.mean(r*r)
    def loss_grad(self,p,t):
        y,yt,(x,g,F,D,DD,A,Ft,W)=self.forward(p,t)
        r=yt-rhs(t,y,self.case)
        Q=2*r/r.size
        # derivative of r wrt y: -Jacobian of Euler RHS
        Y=np.zeros_like(y)
        for i in range(3):
            j,k=(i+1)%3,(i+2)%3
            Y[:,j]-=Q[:,i]*self.c[i]*y[:,k]
            Y[:,k]-=Q[:,i]*self.c[i]*y[:,j]
        Gh=g*Y+Q/self.T
        Ght=g*Q
        GW=F.T@Gh+Ft.T@Ght
        Gb=Gh.sum(axis=0)
        GF=Gh@W.T
        GFt=Ght@W.T
        Z=GF*D+GFt*DD*A*(2/self.T)
        ga=np.sum(Z*x+GFt*D*(2/self.T),axis=0)
        gb=np.sum(Z,axis=0)
        if self.circular:
            ga=ga[:self.n]+ga[self.n:]; gb=gb[:self.n]+gb[self.n:]
        grad=np.concatenate([ga,gb,GW.ravel(),Gb])
        return float(np.mean(r*r)),grad

def metrics(t,y,dy,ref,case):
    I=np.asarray(case["I"]); E=.5*np.sum(I*y*y,axis=1); L=np.linalg.norm(I*y,axis=1)
    r=dy-rhs(t,y,case)
    err=y-ref
    m=dict(relative_l2_pct=100*np.linalg.norm(err)/np.linalg.norm(ref),
           rmse=float(np.sqrt(np.mean(err**2))),max_abs_error=float(np.max(np.abs(err))),
           residual_rms=float(np.sqrt(np.mean(r**2))),
           initial_error=float(np.max(np.abs(y[0]-case["w0"]))))
    if not case["forced"]:
        m.update(energy_drift_pct=100*np.max(np.abs(E-E[0]))/E[0],
                 angular_momentum_drift_pct=100*np.max(np.abs(L-L[0]))/L[0])
    else:
        work=cumulative_trapezoid(np.sum(torque(t,case)*y,axis=1),t,initial=0)
        m.update(energy_balance_defect_pct=100*np.max(np.abs(E-E[0]-work))/E[0])
    return m

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def run(args):
    # Homogeneous sampling; tuning on staggered unseen physics points, not reference labels.
    rows=[]; candidates=[]; histories={}
    for cn,case in CASES.items():
        train=np.linspace(0,case["T"],args.points)
        val=(train[:-1]+train[1:])/2
        test=np.linspace(0,case["T"],2001)
        ref=reference(test,case)
        listing={"t":test,"reference":ref}
        if cn=="symmetric_free":
            # Analytic symmetric-top check (sign follows Euler's equations).
            p=case["w0"]; freq=(case["I"][2]-case["I"][0])*p[2]/case["I"][0]
            analytic=np.column_stack([p[0]*np.cos(freq*test)-p[1]*np.sin(freq*test),
                p[0]*np.sin(freq*test)+p[1]*np.cos(freq*test),np.full_like(test,p[2])])
            assert np.max(np.abs(analytic-ref))<1e-9
        for method in METHODS:
            net=Network(method,case)
            # Analytic gradient directional-difference checks, on each case/method.
            p0=net.init(999,2.)
            v=np.random.default_rng(100).normal(size=H);v/=np.linalg.norm(v)
            d=(net.loss(p0+1e-5*v,train)-net.loss(p0-1e-5*v,train))/(2e-5)
            a=net.loss_grad(p0,train)[1]@v
            assert abs(a-d)<1e-7,(a,d)
            for seed in args.seeds:
                best=None
                elapsed=0.
                for scale in args.scales:
                    p=net.init(seed,scale)
                    tic=time.perf_counter()
                    hist=[float(net.loss(p,train))]
                    def callback(p):
                        if len(hist)<10000: hist.append(float(net.loss(p,train)))
                    res=minimize(net.loss_grad,p,args=(train,),jac=True,method="L-BFGS-B",
                        options={"maxiter":args.iters,"maxfun":args.iters*3,"maxls":50,"ftol":1e-13,"gtol":1e-9,"maxcor":20},callback=callback)
                    seconds=time.perf_counter()-tic;elapsed+=seconds
                    vloss=net.loss(res.x,val)
                    candidates.append(dict(case=cn,method=method,seed=seed,init_scale=scale,
                        train_loss=res.fun,val_loss=vloss,iterations=res.nit,evaluations=res.nfev,
                        seconds=seconds,success=bool(res.success),status=str(res.message)))
                    if best is None or vloss<best[0]:
                        best=(vloss,res,scale,seconds,hist)
                vl,res,scale,seconds,hist=best
                y,dy,_=net.forward(res.x,test)
                m=metrics(test,y,dy,ref,case)
                row=dict(case=cn,method=method,seed=seed,parameters=H,collocation_points=len(train),
                    selected_init_scale=scale,train_loss=float(res.fun),validation_loss=vl,
                    selected_run_seconds=seconds,total_search_seconds=elapsed,
                    iterations=res.nit,evaluations=res.nfev,optimizer_success=bool(res.success),**m)
                rows.append(row)
                key=f"{method}_{seed}"
                listing[key]=y
                histories[f"{cn}_{key}"]=np.array(hist)
                print(f"{cn:20s} {method:14s} seed={seed:2d} scale={scale:g} L2={m['relative_l2_pct']:.4f}% residual={m['residual_rms']:.4g} total={elapsed:.2f}s",flush=True)
                np.savez_compressed(OUT/f"{cn}_{method}_{seed}_weights.npz",p=res.x)
                write_csv(OUT/"runs.csv", rows);write_csv(OUT/"candidates.csv", candidates)
        np.savez_compressed(OUT/f"{cn}_trajectories.npz",**listing)
    np.savez_compressed(OUT/"training_history.npz",**histories)
    summary=[]
    for cn in CASES:
        for method in METHODS:
            rr=[r for r in rows if r["case"]==cn and r["method"]==method]
            keys=["relative_l2_pct","rmse","max_abs_error","residual_rms","selected_run_seconds","total_search_seconds"]
            keys+=["energy_balance_defect_pct"] if CASES[cn]["forced"] else ["energy_drift_pct","angular_momentum_drift_pct"]
            item=dict(case=cn,method=method,n_runs=len(rr))
            for key in keys:
                values=[r[key] for r in rr]
                item[key+"_mean"]=float(np.mean(values))
                item[key+"_std"]=float(np.std(values,ddof=1)) if len(values)>1 else 0.
                item[key+"_median"]=float(np.median(values))
            summary.append(item)
    write_csv(OUT/"summary.csv",summary)
    (OUT/"config.json").write_text(json.dumps(dict(cases=CASES,methods=METHODS,parameters=H,points=args.points,
         iters=args.iters,scales=args.scales,seeds=args.seeds,numpy=np.__version__,scipy=scipy.__version__,
         python=platform.python_version(),platform=platform.platform()),indent=2))
    plot(rows,summary,args)

def plot(rows,summary,args):
    colors={"PINN-tanh":"#355a93","PINN-Circular":"#c56427"}
    names=list(CASES); labels=["Symmetric free","Asymmetric free","Asymmetric forced"]
    fig,ax=plt.subplots(figsize=(9,4.6),layout="constrained")
    for mi,method in enumerate(METHODS):
        data=[next(r for r in summary if r["case"]==cn and r["method"]==method) for cn in names]
        pos=np.arange(3)+(mi-.5)*.35
        ax.bar(pos,[r["relative_l2_pct_mean"] for r in data],width=.34,
            yerr=[r["relative_l2_pct_std"] for r in data],capsize=3,color=colors[method],label=method,alpha=.85)
        for i,cn in enumerate(names):
            v=[r["relative_l2_pct"] for r in rows if r["case"]==cn and r["method"]==method]
            ax.scatter(np.full(len(v),pos[i])+np.linspace(-.07,.07,len(v)),v,color="black",s=12,zorder=5)
    ax.set_xticks(range(3),labels);ax.set_ylabel("Relative L2 error (%)");ax.legend();ax.grid(axis="y",alpha=.2)
    ax.set_title("Gyroscopic dynamics: independent reference trajectory error")
    fig.savefig(OUT/"comparison.png",dpi=200);plt.close(fig)
    for cn,label in zip(names,labels):
        data=np.load(OUT/f"{cn}_trajectories.npz")
        fig,ax=plt.subplots(3,1,figsize=(9,7),sharex=True,layout="constrained")
        for i in range(3):
            ax[i].plot(data["t"],data["reference"][:,i],c="black",lw=2,label="Reference DOP853")
            for method in METHODS:
                rr=sorted([r for r in rows if r["case"]==cn and r["method"]==method],key=lambda r:r["relative_l2_pct"])
                seed=rr[len(rr)//2]["seed"]
                ax[i].plot(data["t"],data[f"{method}_{seed}"][:,i],ls="--" if method=="PINN-tanh" else ":",lw=1.8,
                           c=colors[method],label=f"{method}, median-error run")
            ax[i].set_ylabel(f"ω{i+1} (rad/s)");ax[i].grid(alpha=.2)
        ax[0].legend(ncol=1);ax[-1].set_xlabel("Time (s)");fig.suptitle(label)
        fig.savefig(OUT/f"{cn}_trajectories.png",dpi=200);plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=[11,22,33,44,55])
    parser.add_argument("--scales",type=float,nargs="+",default=[1.,4.,8.])
    parser.add_argument("--points",type=int,default=256)
    parser.add_argument("--iters",type=int,default=900)
    run(parser.parse_args())
