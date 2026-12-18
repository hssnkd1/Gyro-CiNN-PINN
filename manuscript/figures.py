from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Ellipse
import csv
root=Path(__file__).resolve().parent; out=root/'figures'; orig=root.parent/'benchmark'/'results'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
blue='#285980'; orange='#BC641D'; grey='#5A6572'; teal='#247E79'
def save(fig,name):fig.savefig(out/(name+'.png'),dpi=260,bbox_inches='tight',facecolor='white');plt.close(fig)
def box(ax,x,y,w,h,txt,col=blue,fs=10):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025',fc=col+'16',ec=col,lw=1.3));ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color='#152b3c')
def arr(ax,x,y,X,Y,col=grey):ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=12,color=col,lw=1.2))
fig,ax=plt.subplots(figsize=(8,3.25));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
ax.add_patch(Ellipse((2.75,1.9),3.2,1.15,angle=18,fc='#dce9f1',ec=blue,lw=2))
ax.add_patch(Ellipse((2.75,2.13),3.2,1.15,angle=18,fc='#eff6fa',ec=blue,lw=1.5))
ax.plot([2.75,2.75],[.3,3.75],color=grey,lw=3)
for x,y,label in [(4.85,2.45,'$e_1$'),(1.0,.8,'$e_2$'),(2.75,3.75,'$e_3$')]:
 arr(ax,2.75,2.13,x,y,teal);ax.text(x+.1,y+.08,label,color=teal)
ax.annotate(r'$\boldsymbol{\omega}$',(3.75,3.3),(4.6,3.7),arrowprops=dict(arrowstyle='->',color=orange),color=orange)
ax.text(2.7,.08,'Body-fixed principal axes',ha='center');box(ax,5.7,2.5,3.9,1.05,'Inertia: $I_1,I_2,I_3$\nAngular velocity: $\\omega_1,\\omega_2,\\omega_3$')
box(ax,5.7,.65,3.9,1.05,'Applied body torque: $\\tau_1,\\tau_2,\\tau_3$\nEuler balance in principal axes',teal)
arr(ax,7.65,2.5,7.65,1.72);save(fig,'physical')
def arch(name,layers,caption):
 fig,ax=plt.subplots(figsize=(9,3.1));ax.set(xlim=(0,12),ylim=(0,4));ax.axis('off')
 n=len(layers); widths=[1.3]+[1.75]*(n-2)+[1.65]; xs=np.linspace(.2,10.2,n)
 for i,(label,detail,color) in enumerate(layers):
  box(ax,xs[i],1.25,widths[i],1.55,label+'\n'+detail,color,9)
  if i<n-1:arr(ax,xs[i]+widths[i],2.03,xs[i+1],2.03)
 ax.text(6,3.65,caption,ha='center',fontsize=11,fontweight='bold');ax.text(6,.48,'Hard initial state:  ω̂(t) = ω₀ + (t/T) h(x)   |   Euler residual → L-BFGS-B',ha='center',fontsize=10,color=grey)
 save(fig,name)
arch('shallow',[('Input','x = 2t/T − 1',grey),('Affine angles','32 × (a,b)',blue),('tanh','32 activations',blue),('Linear output','h ∈ ℝ³',teal)],'Shallow tanh PINN — 64 + 96 + 3 = 163 trainable scalars')
arch('circular',[('Input','x = 2t/T − 1',grey),('Shared angles','20 × (a,b)',orange),('Paired features','20 sin + 20 cos',orange),('Linear output','h ∈ ℝ³',teal)],'Circular PINN — 40 + 120 + 3 = 163 trainable scalars')
arch('deep',[('Input','x = 2t/T − 1',grey),('Hidden 1','10 tanh units',blue),('Hidden 2','10 tanh units',blue),('Linear output','h ∈ ℝ³',teal)],'Deep tanh control — 20 + 110 + 33 = 163 trainable scalars')
fig,ax=plt.subplots(figsize=(9,3));ax.set(xlim=(0,12),ylim=(0,4));ax.axis('off')
for i,(x,txt) in enumerate([(0.3,'Window 1\n$[0,2]$'),(3.3,'Window 2\n$[2,4]$'),(6.3,'Window 3\n$[4,6]$'),(9.3,'Window K\n$[T-2,T]$')]):
 box(ax,x,1.4,2.35,1.2,txt,orange if i%2==0 else blue)
 if i<3:arr(ax,x+2.35,2,x+3,2);ax.text(x+2.67,2.46,'state',fontsize=8,ha='center',color=grey)
ax.text(6,3.3,'Fit residual on each interval; freeze weights before advancing',ha='center',fontweight='bold')
ax.text(6,.65,'Exact continuity of angular velocity at interfaces; derivative continuity not imposed.',ha='center',color=grey)
save(fig,'windows')
cases=['symmetric_free','asymmetric_free','asymmetric_forced']; titles=['Symmetric free','Asymmetric free','Asymmetric forced']; methods=['PINN-tanh','PINN-Circular']; colors=[blue,orange]
fig,ax=plt.subplots(3,3,figsize=(9,6),sharex='col',layout='constrained')
for j,c in enumerate(cases):
 p=np.load(orig/f'{c}_trajectories.npz')
 for i in range(3):
  a=ax[i,j];a.plot(p['t'],p['reference'][:,i],c='black',label='Reference',lw=1.5)
  for m,col in zip(methods,colors):a.plot(p['t'],p[f'{m}_11'][:,i],c=col,ls='--',label=m,lw=1)
  if i==0:a.set_title(titles[j])
  if j==0:a.set_ylabel(f'ω{i+1} (rad/s)')
  if i==2:a.set_xlabel('Time (s)')
  a.grid(alpha=.15)
ax[0,0].legend(fontsize=7,loc='best');save(fig,'global_trajectories')
fig,axes=plt.subplots(1,3,figsize=(9,3.3),layout='constrained')
for a,c,title in zip(axes,cases,titles):
 p=np.load(orig/f'window_{c}_trajectories.npz'); t=p['t']
 for m,col in zip(methods,colors):
  err=np.array([np.linalg.norm(p[f'{m}_{s}']-p['reference'],axis=1) for s in [11,22,33,44,55]])
  a.plot(t,np.median(err,axis=0),c=col,label=m);a.fill_between(t,np.min(err,axis=0),np.max(err,axis=0),color=col,alpha=.14)
 a.set(title=title,xlabel='Time (s)',yscale='log',ylim=(1e-7,1e-2));a.grid(alpha=.2)
axes[0].set_ylabel('Pointwise vector error (rad/s)');axes[0].legend(fontsize=7);save(fig,'window_errors')
fig,axes=plt.subplots(1,3,figsize=(9,3.3),layout='constrained')
for a,c,title in zip(axes,cases,titles):
 p=np.load(orig/f'window_{c}_trajectories.npz'); t=p['t']
 for m,col in zip(methods,colors):
  a.plot(t,p[f'{m}_11'][:,0],c=col,ls='--',lw=1,label=m)
 a.plot(t,p['reference'][:,0],c='black',lw=.8,label='Reference')
 a.set(title=title,xlabel='Time (s)');a.grid(alpha=.2)
axes[0].set_ylabel('ω₁ (rad/s), seed 11');axes[0].legend(fontsize=7);save(fig,'window_trajectories')
