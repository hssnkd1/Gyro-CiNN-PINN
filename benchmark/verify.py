"""Independent gradient, reference, saved-weight, and metric consistency checks."""
from pathlib import Path
import csv
import numpy as np
from scipy.integrate import solve_ivp
from benchmark import CASES, METHODS, Network, reference, rhs, metrics, OUT
from deep_check import DeepTanh

def check_model(net,seed=102):
    t=np.linspace(.01,net.T-.01,31)
    p=net.init(seed,3.)
    rng=np.random.default_rng(seed)
    for _ in range(4):
        v=rng.normal(size=len(p));v/=np.linalg.norm(v)
        fd=(net.loss(p+1e-5*v,t)-net.loss(p-1e-5*v,t))/(2e-5)
        exact=net.loss_grad(p,t)[1]@v
        np.testing.assert_allclose(exact,fd,atol=1e-8,rtol=1e-5)
    y,dy,_=net.forward(p,t)
    fd=(net.forward(p,t+1e-5)[0]-net.forward(p,t-1e-5)[0])/(2e-5)
    np.testing.assert_allclose(dy,fd,atol=1e-8,rtol=1e-5)
    np.testing.assert_allclose(net.forward(p,np.array([0.]))[0][0],net.w0,atol=0,rtol=0)

def check_metrics(row,case,t,y,dy,ref):
    actual=metrics(t,y,dy,ref,case)
    for k,v in actual.items():
        np.testing.assert_allclose(v,float(row[k]),rtol=1e-9,atol=1e-12,err_msg=k)

def main():
    refs={}
    for cn,case in CASES.items():
        for method in METHODS: check_model(Network(method,case))
        check_model(DeepTanh(case))
        # Forced window's shifted time RHS must also pass the gradient test.
        shifted={**case,"T":2.,"t_offset":3.}
        for method in METHODS: check_model(Network(method,shifted))
        t=np.linspace(0,case["T"],2001);ref=reference(t,case)
        # Independent integration algorithm and strict tolerances.
        sol=solve_ivp(lambda s,y:rhs(s,y[None,:],case)[0],(0,case["T"]),case["w0"],t_eval=t,
                      method="RK45",rtol=2e-12,atol=2e-14)
        assert sol.success
        maxdiff=np.max(np.abs(sol.y.T-ref))
        assert maxdiff<5e-9
        refs[cn]=(t,ref)
        if not case["forced"]:
            I=np.asarray(case["I"]);E=.5*np.sum(I*ref**2,axis=1);L=np.linalg.norm(I*ref,axis=1)
            assert np.max(np.abs(E/E[0]-1))<1e-9
            assert np.max(np.abs(L/L[0]-1))<1e-9
        print(f"{cn}: gradient, derivatives, exact IC, independent reference checks PASSED (max reference difference {maxdiff:.3e})")
    for filename in ["runs.csv","deep_runs.csv","window_runs.csv"]:
        rows=list(csv.DictReader(open(OUT/filename)))
        for r in rows:
            cn,method,seed=r["case"],r["method"],int(r["seed"]);case=CASES[cn];t,ref=refs[cn]
            if filename=="window_runs.csv":
                data=np.load(OUT/f"window_{cn}_{method}_{seed}_weights.npz"); edges=data["edges"];params=data["p"]
                pred=np.zeros_like(ref);der=np.zeros_like(ref);initial=np.asarray(case["w0"])
                for j,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
                    net=Network(method,{**case,"T":right-left,"w0":initial,"t_offset":left})
                    mask=(t>=left)&((t<right) if j<len(params)-1 else (t<=right))
                    pred[mask],der[mask],_=net.forward(params[j],t[mask]-left)
                    initial=net.forward(params[j],np.array([right-left]))[0][0]
            else:
                data=np.load(OUT/f"{cn}_{method}_{seed}_weights.npz")
                net=DeepTanh(case) if method=="PINN-deep-tanh" else Network(method,case)
                pred,der,_=net.forward(data["p"],t)
            check_metrics(r,case,t,pred,der,ref)
        print(f"{filename}: {len(rows)} saved runs and metric checks PASSED")
if __name__=="__main__":main()
