"""Matched-parameter deeper tanh baseline sensitivity check."""
import argparse,time
import numpy as np
from scipy.optimize import minimize
from benchmark import CASES, H, rhs, reference, metrics, write_csv, OUT

class DeepTanh:
    def __init__(self,case):
        self.case=case;self.T=case["T"];self.w0=np.asarray(case["w0"])
        self.c=(np.roll(case["I"],-1)-np.roll(case["I"],-2))/np.asarray(case["I"])
    def init(self,seed,scale):
        rng=np.random.default_rng(seed)
        return np.concatenate([rng.uniform(-scale,scale,10),rng.uniform(-1,1,10),
            rng.normal(0,np.sqrt(1/10),100),np.zeros(10),
            rng.normal(0,.15/np.sqrt(10),30),np.zeros(3)])
    def forward(self,p,t):
        a,b=p[:10],p[10:20];B=p[20:120].reshape(10,10);c=p[120:130]
        W=p[130:160].reshape(10,3);d=p[160:]
        x=(2*t/self.T-1)[:,None]; g=(t/self.T)[:,None]
        F=np.tanh(x*a+b);D=1-F*F;Ft=D*a*(2/self.T)
        G=np.tanh(F@B+c);J=1-G*G;qt=Ft@B;Gt=J*qt
        h=G@W+d
        y=self.w0+g*h;yt=h/self.T+g*(Gt@W)
        return y,yt,(x,g,a,B,W,F,D,Ft,G,J,qt,Gt)
    def loss(self,p,t):
        y,yt,_=self.forward(p,t)
        return np.mean((yt-rhs(t,y,self.case))**2)
    def loss_grad(self,p,t):
        y,yt,(x,g,a,B,W,F,D,Ft,G,J,qt,Gt)=self.forward(p,t)
        r=yt-rhs(t,y,self.case);Q=2*r/r.size
        Y=np.zeros_like(y)
        for i in range(3):
            j,k=(i+1)%3,(i+2)%3
            Y[:,j]-=Q[:,i]*self.c[i]*y[:,k]
            Y[:,k]-=Q[:,i]*self.c[i]*y[:,j]
        Gh=g*Y+Q/self.T;Ght=g*Q
        GW=G.T@Gh+Gt.T@Ght;Gd=Gh.sum(axis=0)
        GG=Gh@W.T;GGt=Ght@W.T
        Gq=GG*J+GGt*(-2*G*J)*qt
        Gqt=GGt*J
        GB=F.T@Gq+Ft.T@Gqt;Gc=Gq.sum(axis=0)
        GF=Gq@B.T;GFt=Gqt@B.T
        Z=GF*D+GFt*(-2*F*D)*a*(2/self.T)
        ga=np.sum(Z*x+GFt*D*(2/self.T),axis=0);gb=np.sum(Z,axis=0)
        return float(np.mean(r*r)),np.concatenate([ga,gb,GB.ravel(),Gc,GW.ravel(),Gd])

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seeds",nargs="+",type=int,default=[11,22,33,44,55]);ap.add_argument("--iters",type=int,default=900);args=ap.parse_args()
    rows=[];candidates=[]
    for cn,case in CASES.items():
        train=np.linspace(0,case["T"],256);val=(train[:-1]+train[1:])/2
        test=np.linspace(0,case["T"],2001);ref=reference(test,case);net=DeepTanh(case)
        p=net.init(999,2.);assert len(p)==H
        v=np.random.default_rng(100).normal(size=H);v/=np.linalg.norm(v)
        d=(net.loss(p+1e-5*v,train)-net.loss(p-1e-5*v,train))/(2e-5)
        assert abs(net.loss_grad(p,train)[1]@v-d)<1e-7
        for seed in args.seeds:
            best=None;elapsed=0.
            for scale in [1.,4.,8.]:
                tic=time.perf_counter()
                res=minimize(net.loss_grad,net.init(seed,scale),args=(train,),jac=True,method="L-BFGS-B",
                    options={"maxiter":args.iters,"maxfun":args.iters*3,"maxls":50,"ftol":1e-13,"gtol":1e-9,"maxcor":20})
                seconds=time.perf_counter()-tic;elapsed+=seconds
                vl=net.loss(res.x,val)
                candidates.append(dict(case=cn,method="PINN-deep-tanh",seed=seed,init_scale=scale,train_loss=res.fun,
                    val_loss=vl,iterations=res.nit,evaluations=res.nfev,seconds=seconds,success=bool(res.success),status=str(res.message)))
                if best is None or vl<best[0]:best=(vl,res,scale,seconds)
            vl,res,scale,seconds=best
            y,dy,_=net.forward(res.x,test)
            m=metrics(test,y,dy,ref,case)
            rows.append(dict(case=cn,method="PINN-deep-tanh",seed=seed,parameters=H,collocation_points=len(train),
                selected_init_scale=scale,train_loss=float(res.fun),validation_loss=vl,selected_run_seconds=seconds,total_search_seconds=elapsed,
                iterations=res.nit,evaluations=res.nfev,optimizer_success=bool(res.success),**m))
            print(f"{cn:20s} deep-tanh seed={seed} L2={m['relative_l2_pct']:.4f}% residual={m['residual_rms']:.4g} total={elapsed:.2f}s",flush=True)
            np.savez_compressed(OUT/f"{cn}_PINN-deep-tanh_{seed}_weights.npz",p=res.x,t=test,prediction=y)
            write_csv(OUT/"deep_runs.csv",rows);write_csv(OUT/"deep_candidates.csv",candidates)
