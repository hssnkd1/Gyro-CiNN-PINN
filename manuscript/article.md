# Causal Time-Windowed Circular Physics-Informed Neural Networks for Nonlinear Gyroscopic Dynamics

**Author:** Hassan K. Al-Mahdawi

**Affiliation:** Electronic and Computer Center, University of Diyala, Diyala, Iraq

**Corresponding author:** hssnkd@gmail.com; ORCID: 0000-0001-9845-6599

## Abstract

The numerical solution of the nonlinear Euler equations for rigid-body rotation requires simultaneous approximation of three angular-velocity components. A physics-informed neural network (PINN) trained over the entire time interval may generate a small differential residual without adequately reproducing the rotational trajectory. This work investigates a circular physics-informed network in which trainable angular arguments generate paired sine and cosine features. The initial angular velocity is imposed exactly through a constrained trial function. To reduce the difficulty of optimization over a long interval, separate networks are trained successively on two-second time windows, with the predicted terminal state supplied to the next window. Three synthetic gyroscopic problems are considered: torque-free symmetric rotation, torque-free asymmetric rotation, and asymmetric rotation under time-dependent torque. The shallow hyperbolic-tangent and circular models each contain 163 trainable parameters per network. The mean relative solution errors obtained with global circular training are 0.1361%, 29.9518%, and 13.8021%, respectively. With sequential time windows, these errors decrease to 0.000943%, 0.007523%, and 0.002597%, compared with 0.018942%, 0.019007%, and 0.008196% for the corresponding tanh networks. The circular representation also reduces the measured energy and angular-momentum defects in the windowed experiments. All measurements are calculated against independently integrated synthetic trajectories, without reference labels during training. The results demonstrate the potential of paired periodic features within a sequential physics-informed approximation; they do not establish superiority over converged classical integration or measured gyroscope data.

**Keywords:** Euler equations; gyroscopic dynamics; circular neural network; physics-informed neural network; temporal domain decomposition; conservation laws.

## 1. Introduction

The angular velocity of a rigid body about its centre of mass is governed by a system of three nonlinear ordinary differential equations (ODEs). If the moments of inertia are known and an external torque is prescribed, the problem is an initial-value problem. The solution describes the evolution of rotation in the principal frame. In the absence of an external torque, the kinetic energy and magnitude of angular momentum are conserved [1,2]. These quantities provide independent physical checks on a numerical approximation.

Conventional integration methods are well established for this problem [3]. The motivation for employing a neural approximation is therefore not the absence of a classical solver, but the possibility of representing a differentiable trajectory with a parameterized function subject to the governing law. Early work by Lagaris et al. [4] used constrained neural trial functions for differential equations. The PINN formulation of Raissi et al. [5] has subsequently stimulated wider investigation of physics-informed learning [6,7]. An important question is whether the choice of basis functions and training interval affects the fidelity of this representation independently of the number of trainable parameters.

A small residual at finite collocation points is not synonymous with small trajectory error. Analysis of PINN optimization has identified disparate convergence rates, gradient pathologies, and failure in challenging evolution equations [8–10]. For gyroscopic equations the residual contains products of angular velocities, and the discrepancy from the correct trajectory may accumulate in phase. The residual must consequently be studied together with the solution error and conservation defects. A comparison based only on final training loss would not be sufficient.

## 1.1. Related work and scope of the investigation

Causal training has been studied by Wang et al. [11], who introduced temporal weighting of residual contributions to account for evolution order. Domain decomposition also provides a means of distributing a difficult approximation among smaller subproblems. XPINNs employ space-time subdomains [12], while finite-basis PINNs combine local neural representations [13]. Sequential training has been applied to evolution equations [14]. The present procedure uses successive non-overlapping intervals, without a causal weighting function or overlap basis: the terminal value of one network determines the initial condition of the next.

Periodic features provide another route to modifying the approximation space. Fourier feature mappings improve representation of rapidly varying functions in certain learning problems [15]. Sinusoidal representation networks use periodic activations and their differentiability [16]. The spectral bias of conventional neural networks has also been investigated [17]. The approximation theorems for sigmoidal and other feedforward networks [18,19] establish representation properties under suitable hypotheses but do not imply that a particular finite-width model can be optimized efficiently for a nonlinear ODE. In the circular model considered here, each trainable angle generates a sine and cosine pair. These are not fixed Fourier frequencies, a radial basis, or an adaptive spectral-selection algorithm.

The contribution is a controlled numerical assessment combining this paired representation with hard initial conditions and sequential time windows for Euler rotation. Neither periodic activation nor temporal decomposition is claimed to be new in itself. The specific questions are whether the circular model is more accurate than a shallow tanh network with the same parameter count, whether the result persists under asymmetric inertia and prescribed forcing, and whether the resulting trajectories satisfy physical energy and momentum checks more closely. A deeper tanh model of equal parameter count is included as a global-training control.

The study deliberately separates global training from windowed training. The latter was introduced after observing the poor global results on difficult cases. It therefore represents a second, exploratory experimental protocol rather than a prespecified independent validation. Within each protocol, the two shallow architectures receive the same number of collocation points, candidate scales, and iteration limits. Numerical reference values are excluded from fitting and candidate selection. The relative performance of the methods is evaluated over five fixed random seeds.

## 2. Mathematical formulation

Let $\boldsymbol{\omega}(t)=(\omega_1,\omega_2,\omega_3)^T$ be the angular velocity in a body-fixed principal frame and let $I=\operatorname{diag}(I_1,I_2,I_3)$, where $I_i>0$. The torque $\boldsymbol{\tau}(t)$ is also specified in this frame. Figure 1 illustrates the idealized body and the principal axes; it is a schematic of the variables, not a specific experimental apparatus. By angular-momentum balance [1],

$$ I\dot{\boldsymbol{\omega}}+\boldsymbol{\omega}\times(I\boldsymbol{\omega})=\boldsymbol{\tau}(t).\qquad (1) $$

The components of Eq. (1) are

$$ I_1\dot\omega_1+(I_3-I_2)\omega_2\omega_3=\tau_1,\qquad (2) $$

$$ I_2\dot\omega_2+(I_1-I_3)\omega_3\omega_1=\tau_2,\qquad (3) $$

$$ I_3\dot\omega_3+(I_2-I_1)\omega_1\omega_2=\tau_3.\qquad (4) $$

![Figure 1. Schematic definition of body-fixed principal axes, angular velocity, inertia and prescribed torque.](figures/physical.png){width=96%}

Given $\boldsymbol{\omega}^0$, the initial condition is imposed as

$$ \boldsymbol{\omega}(0)=\boldsymbol{\omega}^0.\qquad (5) $$

Equations (2)–(5) define the forward problem studied in this paper. No attitude quaternion, gravity model, friction, or elastic deformation is included. Thus the term gyroscopic dynamics is used here in the restricted sense of the Euler angular-velocity system. Define $f_i(t,\boldsymbol\omega)=(\tau_i+(I_j-I_k)\omega_j\omega_k)/I_i$, with cyclic indices $(i,j,k)$. This gives $\dot{\boldsymbol\omega}=\boldsymbol f(t,\boldsymbol\omega)$, with a locally Lipschitz right-hand side. The applied torques are smooth and bounded on the finite time intervals considered.

## 2.1. Physical invariants and reference trajectory

The rotational kinetic energy and body-frame momentum magnitude are obtained from the state as

$$ E(t)=\tfrac12\boldsymbol\omega^T I\boldsymbol\omega,\qquad M(t)=\|I\boldsymbol\omega\|_2.\qquad (6) $$

Multiplication of Eq. (1) by $\boldsymbol\omega^T$ yields the exact power balance

$$ \frac{dE}{dt}=\boldsymbol\tau^T\boldsymbol\omega.\qquad (7) $$

The cross product is orthogonal to angular velocity and therefore performs no work. Similarly, multiplication of the angular-momentum equation in body coordinates by $I\boldsymbol\omega$ gives $d(M^2/2)/dt=(I\boldsymbol\omega)^T\boldsymbol\tau$. In a torque-free experiment, Eq. (7) and this identity imply $E(t)=E(0)$ and $M(t)=M(0)$. Under forcing, energy need not remain constant. We instead examine the discrepancy in the integral power balance,

$$ E(t)-E(0)=\int_0^t\boldsymbol\tau(s)^T\boldsymbol\omega(s)\,ds.\qquad (8) $$

These equalities are used only to diagnose the predicted trajectory; no energy or momentum penalty is present in the objective. This distinction matters because the observed conservation accuracy is an outcome of the residual fit and not a quantity directly constrained by training.

For the torque-free symmetric body, $I_1=I_2=I_\perp$, $I_3\ne I_\perp$. Equation (4) gives constant $\omega_3=\omega_3^0$. With $\nu=(I_3-I_\perp)\omega_3^0/I_\perp$, Eqs. (2)–(3) reduce to a two-dimensional linear system with the solution

$$ \omega_1(t)=\omega_1^0\cos\nu t-\omega_2^0\sin\nu t,\qquad (9) $$

$$ \omega_2(t)=\omega_1^0\sin\nu t+\omega_2^0\cos\nu t.\qquad (10) $$

The exact relation in Eqs. (9)–(10) motivates periodic features but cannot be assumed for the asymmetric or forced problems. In the general case the three components are coupled through quadratic terms. A single pair of trigonometric functions need not reproduce the solution, especially when modulation or varying torque is present.

A high-accuracy explicit Dormand–Prince implementation (DOP853) produces the common numerical reference. An independent RK45 integration and the analytical symmetric solution are used for verification. The resulting reference is a computational standard for assessing this experiment, not a competitor for neural training and not experimental sensor data.

## 3. Physics-informed approximation with exact initial values

Introduce the normalized variable $x=2t/T-1$ for $t\in[0,T]$. Let $\boldsymbol h_\theta(x)$ be the three-output neural function. We define the trial solution by

$$ \widehat{\boldsymbol\omega}_\theta(t)=\boldsymbol\omega^0+\frac{t}{T}\boldsymbol h_\theta(x).\qquad (11) $$

Substitution of $t=0$ into Eq. (11) proves exact satisfaction of Eq. (5) for arbitrary values of the network parameters. The time derivative is available in closed form:

$$ \dot{\widehat{\boldsymbol\omega}}_\theta(t)=\frac{\boldsymbol h_\theta(x)}{T}+\frac{2t}{T^2}\boldsymbol h'_\theta(x).\qquad (12) $$

At time $t_n$, define the strong-form residual

$$ r_i(t_n;\theta)=\dot{\widehat\omega}_i(t_n)-f_i(t_n,\widehat{\boldsymbol\omega}(t_n)).\qquad (13) $$

Using $N$ collocation points, the objective is

$$ J(\theta)=\frac{1}{3N}\sum_{n=1}^{N}\sum_{i=1}^{3}r_i(t_n;\theta)^2.\qquad (14) $$

The residual in Eq. (14) is not divided by a characteristic acceleration. All components are weighted equally, and the initial condition is enforced by Eq. (11) rather than a weighted penalty. This is particularly useful when comparing the architectures, since the loss contains no tunable weighting coefficients that might favor one model. Derivatives of the objective with respect to the parameters are evaluated analytically in double precision. The use of a differentiable trial function avoids approximating time derivatives by differences over the collocation grid.

For a bounded solution and a bounded differentiable approximation, a simple stability argument clarifies why defects can accumulate. Let $e=\widehat{\boldsymbol\omega}-\boldsymbol\omega$. If $f$ is Lipschitz in the region traversed by both trajectories, with constant $L$, then $\dot e=f(t,\widehat{\boldsymbol\omega})-f(t,\boldsymbol\omega)+\boldsymbol r$. Grönwall's inequality implies

$$ \|e(t)\|\le e^{Lt}\|e(0)\|+\int_0^t e^{L(t-s)}\|\boldsymbol r(s)\|\,ds.\qquad (15) $$

Equation (15) concerns the continuous residual, whereas Eq. (14) samples it at finitely many times. It is an explanatory stability bound, not an a posteriori numerical error certificate or a proof of convergence. In a long interval, even a comparatively small residual may be associated with substantial trajectory discrepancy.

## 3.1. Conventional shallow tanh PINN

The conventional architecture employs a scalar normalized input, one hidden layer containing 32 hyperbolic-tangent neurons, and three linear outputs. The function can be written as

$$ \boldsymbol h_\theta(x)=\boldsymbol d+\sum_{j=1}^{32}\boldsymbol c_j\tanh(a_jx+b_j).\qquad (16) $$

Here $a_j,b_j\in\mathbb R$, $\boldsymbol c_j\in\mathbb R^3$ and $\boldsymbol d\in\mathbb R^3$. Therefore the number of trainable parameters is $32(2+3)+3=163$. The derivative in Eq. (12) follows from

$$ \boldsymbol h'_\theta(x)=\sum_{j=1}^{32}\boldsymbol c_j a_j\left[1-\tanh^2(a_jx+b_j)\right].\qquad (17) $$

Figure 2 gives the architecture and how its output enters the trial solution. All hidden variables and output coefficients are optimized simultaneously. Each output depends on the same hidden features, allowing the approximation to exploit relationships between the three components.

![Figure 2. Conventional shallow PINN with 32 tanh activation units, three output components and hard initial-state construction.](figures/shallow.png){width=100%}

With sufficiently many units, tanh networks can approximate smooth functions on bounded domains [18,19]. However, the present assessment concerns a finite representation and a limited optimizer budget. The tanh derivative in Eq. (17) becomes small when its argument has large magnitude. Larger slopes may improve local variation yet increase saturation away from the transition region. Consequently, increasing the initialization scale does not necessarily have the same effect as increasing the scale of a periodic feature.

The baseline is not a deliberately weakened unconstrained PINN: it uses the exact same hard initial state, differential residual and candidate-selection procedure as the circular model. Its depth, feature count and parameter structure differ, but the trainable scalar budget is matched. A separate deep control is described in Section 3.3. Matching the number of parameters does not equate the representational capacity of the two architectures; it controls one important source of variation in their empirical comparison.

## 3.2. Circular PINN

Consider $q$ trainable angular arguments $z_j=a_jx+b_j$. Instead of a single tanh value, each argument produces two features:

$$ \boldsymbol\phi_j(x)=\begin{pmatrix}\sin z_j\\\cos z_j\end{pmatrix},\qquad \|\boldsymbol\phi_j(x)\|_2=1.\qquad (18) $$

The pair lies on the unit circle for all values of $x$. The circular output is expressed as

$$ \boldsymbol h_\theta(x)=\boldsymbol d+\sum_{j=1}^{q}\left[\boldsymbol c_j\sin z_j+\boldsymbol e_j\cos z_j\right].\qquad (19) $$

The weights $\boldsymbol c_j,\boldsymbol e_j\in\mathbb R^3$ are distinct, while the angular arguments are shared within each pair. For $q=20$, the number of parameters is $20(2+3+3)+3=163$. This matches Eq. (16) without requiring the same hidden feature count. Differentiation of Eq. (19) yields

$$ \boldsymbol h'_\theta(x)=\sum_{j=1}^{20}a_j\left[\boldsymbol c_j\cos z_j-\boldsymbol e_j\sin z_j\right].\qquad (20) $$

Figure 3 illustrates the actual pairing used by the implementation. It is not a layer of independent sine and cosine neurons with separately trained frequencies.

![Figure 3. Circular PINN: 20 trainable shared angles produce 40 sine–cosine features before the three-output linear layer.](figures/circular.png){width=100%}

The bounded periodic features in Eq. (18) and their continuous derivatives make the model a natural representation to test for rotational motion. Nevertheless, the factor $t/T$ in Eq. (11) means the trial solution itself is not required to be periodic. This permits a transient or forced response. Unlike a fixed-frequency Fourier approximation, the slopes and phases in Eq. (19) are optimized along with the output coefficients.

The phase of a pair is not uniquely identifiable: a phase shift can be compensated by rotating the corresponding output coefficient pair. The parameter count therefore counts trainable scalars, not necessarily independent identifiable degrees of freedom. No orthogonality, frequency regularization, adaptive feature allocation, or rank selection is imposed.

## 3.3. Deep tanh control and optimization

To examine whether the shallow tanh results merely reflect the chosen depth, a second tanh model is trained on the global interval. It has architecture $1\rightarrow10\rightarrow10\rightarrow3$, with tanh in both hidden layers and a linear output:

$$ \boldsymbol h_\theta(x)=W_3\tanh\!\left(W_2\tanh(W_1x+\boldsymbol b_1)+\boldsymbol b_2\right)+\boldsymbol b_3.\qquad (21) $$

The first layer contains 20 parameters, the second 110 and the final layer 33. Figure 4 shows this matched-budget control. It is tested only for global training; windowed deep tanh is not evaluated.

![Figure 4. Deep tanh control, with two hidden layers of ten units and 163 trainable scalars.](figures/deep.png){width=100%}

The optimizer is the limited-memory BFGS method in its bound-constrained implementation, used here without explicit bounds [20,21]. SciPy provides the optimization and reference integration routines [22]. The implementation supplies the analytical objective gradient. For each candidate initialization, the objective (14) is minimized under the same per-candidate iteration cap. The candidate with the smallest residual on the validation grid is retained. Candidate selection therefore does not employ the reference solution error or numerical conservation metrics.

Initialization of the angular slopes is uniform over $[-s,s]$ and the phase or affine bias of the first layer is uniform over $[-1,1]$. The shallow output coefficients use zero-centred Gaussian values of standard deviation $0.15/\sqrt{k}$, where $k$ is the number of output features. Output biases are initialized to zero. The deep model additionally initializes the second-layer weights with standard deviation $\sqrt{1/10}$, and zero hidden bias. The initialization scale $s$ is screened over the same list for all architectures within a protocol. The seed fixes the random generation and does not imply identical individual weights between architectures of different shape.

The global search uses the scales 1, 4 and 8 with a cap of 900 optimizer iterations for each candidate. The tolerances are $10^{-13}$ and $10^{-9}$ for relative function and gradient stopping, respectively; memory length is 20. These choices define a fixed finite-budget experiment rather than a proof that each loss was minimized to a stationary point.

## 4. Causal time-windowed approximation

The global model is fitted over $[0,T]$ in one optimization. In the second protocol, we partition the domain into $K$ consecutive intervals of length $\Delta=2$ s (all selected horizons are integer multiples of $\Delta$). Write the endpoints as $t_k=k\Delta$. On window $[t_k,t_{k+1}]$ introduce the local coordinate $s=t-t_k$ and use the trial function

$$ \widehat{\boldsymbol\omega}_k(t)=\boldsymbol v_k+\frac{s}{\Delta}\boldsymbol h_{\theta_k}\left(\frac{2s}{\Delta}-1\right),\quad 0\le s\le\Delta.\qquad (22) $$

The initial state is defined recursively:

$$ \boldsymbol v_0=\boldsymbol\omega^0,\qquad \boldsymbol v_{k+1}=\widehat{\boldsymbol\omega}_k(t_{k+1}).\qquad (23) $$

Each subproblem minimizes Eq. (14) with local collocation times and the torque evaluated at the corresponding absolute time $t_k+s$. The next window is trained only after the preceding solution is fixed. Figure 5 illustrates this order and the transmission of the predicted terminal state. Reference values are not used at the interfaces.

![Figure 5. Sequential non-overlapping time windows and propagation of the predicted terminal angular velocity.](figures/windows.png){width=100%}

Equation (23) gives continuity of the predicted angular velocity at the common endpoint, independent of the accuracy of the preceding subproblem. Derivative continuity is not separately imposed; the differential residual is minimized independently on each interval. From Eq. (15), inherited interface error can still propagate. Thus domain decomposition changes the optimization problem, but does not eliminate the accumulation of error.

The local normalization reduces the length of the physical trajectory represented by each network. With five or six windows, the total parameter storage is 815 or 978 trainable scalar values per trajectory, respectively. These counts are identical for the two shallow architectures. They are larger than the global parameter count, so the change in accuracy cannot be attributed to causality alone. Every window uses 96 collocation points and 95 validation midpoints. Two initialization scales, 1 and 4, are considered, with 500 iterations per candidate. Both circular and tanh representations follow this protocol, which is exploratory and uses no adaptive window selection.

## 5. Numerical experiments and verification

The moments of inertia are prescribed in kg m², initial angular velocities in rad/s and torque in N m. Table 1 lists the three benchmark configurations. The symmetric case rotates at constant axial angular velocity; the asymmetric free case has coupled nonconstant components; the forced case includes time-varying body torque.

**Table 1. Parameters of the three synthetic Euler initial-value problems.**

| Case | Principal moments | Initial angular velocity | T (s) |
|:---|:---|:---|---:|
| S: symmetric free | (1, 1, 1.8) | (0.8, 0.2, 2) | 10 |
| A: asymmetric free | (1, 1.5, 2.1) | (1, 0.8, 2) | 12 |
| F: asymmetric forced | (1, 1.4, 1.9) | (0.7, −0.5, 1.7) | 12 |

For S and A the torque is zero. For F it is given by

$$ \boldsymbol\tau(t)=\left(0.18\sin(1.3t),\;0.13\cos(0.8t),\;0.09\sin(0.6t+0.4)\right)^T.\qquad (24) $$

The two shallow methods and the deep control use the parameter numbers shown in Table 2. No neural model uses measured angular-velocity labels or the reference trajectory while minimizing Eq. (14). A uniform grid including endpoints supplies training collocation times, and the interval midpoints form a separate physics-validation grid. Fixed uniform sampling is retained for both architectures, in contrast to residual-based adaptive sampling strategies surveyed in [23].

**Table 2. Matched training protocols and parameter counts.**

| Setting | Global | Windowed |
|:---|:---|:---|
| Models | Shallow tanh, circular, deep tanh | Shallow tanh, circular |
| Parameters | 163 | 163 per window |
| Training / validation nodes | 256 / 255 | 96 / 95 per window |
| Candidate slope scales | 1, 4, 8 | 1, 4 |
| Iteration cap per candidate | 900 | 500 |
| Seeds | 11, 22, 33, 44, 55 | Same; offset by 100k locally |
| Reference evaluation times | 2001 | 2001 over full horizon |

Five seeds generate a limited empirical distribution of performance, not a population-level statistical guarantee. The selected global runs number 45 (three cases, three models, five seeds); the selected windowed runs number 30 (three cases, two models, five seeds). The complete candidate-search logs contain 135 global and 340 local optimization runs, including unselected candidates. All calculations use double precision in NumPy and SciPy.

## 5.1. Error measures and reproducibility

The reference trajectory is evaluated at 2001 equally spaced points. With $\Omega$ and $\widehat\Omega$ denoting the respective arrays of shape $2001\times3$, the relative solution error and root mean squared error are

$$ \epsilon_2=100\frac{\|\widehat\Omega-\Omega\|_F}{\|\Omega\|_F},\qquad (25) $$

$$ \mathrm{RMSE}=\frac{\|\widehat\Omega-\Omega\|_F}{\sqrt{3\times2001}}.\qquad (26) $$

Equation (25) is a discrete vector relative error expressed as a percentage and is not a percentage of individual component values. The strong residual RMS is also computed on the evaluation grid:

$$ R=\sqrt{\frac{1}{3\times2001}\sum_{n,i}r_i(t_n)^2}.\qquad (27) $$

For the free cases the maximum relative drift in rotational kinetic energy and angular-momentum magnitude is calculated as

$$ D_E=100\max_n\frac{|\widehat E(t_n)-\widehat E(0)|}{\widehat E(0)},\qquad (28) $$

$$ D_M=100\max_n\frac{|\widehat M(t_n)-\widehat M(0)|}{\widehat M(0)}.\qquad (29) $$

For the forced case, the energy-balance defect $D_W$ is computed by replacing the numerator of Eq. (28) with $|\widehat E(t_n)-\widehat E(0)-\int_0^{t_n}\boldsymbol\tau^T\widehat{\boldsymbol\omega}\,dt|$; composite trapezoidal quadrature is used. Energy and momentum defects thus measure consistency in different regimes rather than reference energy errors.

All reported summary statistics are arithmetic means of the five selected runs, with sample standard deviations where indicated. Wall-clock search time includes all candidates for a seed and the relevant interval or intervals. Some runs overlapped on the available host; time is therefore descriptive and not a controlled speed test.

Verification included central finite-difference comparisons of the analytical parameter gradients and time derivatives, exact initial-state checks, invariant checks for the torque-free reference, and independent numerical integration. The maximum differences between DOP853 and RK45 references were $5.069\times10^{-12}$, $6.950\times10^{-12}$, and $2.075\times10^{-11}$ rad/s for S, A and F, respectively. The symmetric analytic reference was also checked. During preparation of the manuscript the 75 selected trajectories were regenerated from stored weights and every stored metric was recalculated and checked against the recorded CSV values. The references were never used for training.

## 6. Results: approximation over the full time interval

Table 3 presents the relative errors in the global experiment. In all three cases, the mean trajectory error of the circular model is below that of both tanh controls. However, all selected global optimizations reached their 900-iteration cap. These errors characterize finite-budget outcomes rather than the accuracy obtainable after converged optimization.

**Table 3. Mean relative solution error (%, mean ± sample standard deviation) for global training.**

| Case | Shallow tanh | Circular | Deep tanh |
|:---|---:|---:|---:|
| S | 24.3783 ± 4.6858 | 0.1361 ± 0.1007 | 25.0148 ± 5.3827 |
| A | 77.2464 ± 16.9723 | 29.9518 ± 19.6688 | 61.2934 ± 11.7218 |
| F | 21.7553 ± 8.0253 | 13.8021 ± 1.9700 | 34.2425 ± 20.0879 |

The symmetric free solution in Eqs. (9)–(10) has a simple oscillatory component. Its representation is especially compatible with Eq. (19). In case A, the three coupled angular velocities cannot be inferred from the symmetric form. Circular training improves the average error substantially but does not reproduce the full trajectory to acceptable accuracy. The forced case exhibits a smaller improvement than the symmetric case, with a mean error still exceeding 13%.

The global residual RMS, listed in Table 4, does not produce exactly the same ranking as the trajectory errors. For case F, the shallow tanh residual is smaller than the circular residual, despite a greater relative solution error. This observation supports the use of independently assessed trajectories and physical invariants when evaluating the solution.

**Table 4. Mean global strong residual RMS (rad/s²).**

| Case | Shallow tanh | Circular | Deep tanh |
|:---|---:|---:|---:|
| S | 0.020016 | 0.000757 | 0.021990 |
| A | 0.056450 | 0.042242 | 0.058550 |
| F | 0.012122 | 0.020037 | 0.017504 |

Figure 6 presents the three angular-velocity components for one predetermined seed (11), not the best-performing run. The differing trajectories in the global asymmetric problems motivate the second protocol; the global errors should not be excluded when interpreting the improvement. The deep baseline provides a limited depth sensitivity check, but the result does not rule out more favorable deep architectures or initialization schedules.

## 6.1. Global trajectories and distribution

The curves in Figure 6 are computed directly from the stored arrays. A black line represents the common reference, and the two shallow neural approximations are shown with differentiated colors. The complete seed distribution is assessed subsequently in Figure 7.

![Figure 6. Global predictions against DOP853 reference for all three angular-velocity components, seed 11 for both architectures.](figures/global_trajectories.png){width=100%}

As indicated in Table 3, the symmetric example is not by itself a strong test of the method's general performance. The inclusion of asymmetric and forced dynamics reveals that a trigonometric basis, although naturally suited to oscillatory signals, does not reliably resolve all nonlinear trajectories over the full horizon. The comparison also shows that increasing depth while holding the number of parameters fixed is not sufficient, under these specific settings, to consistently resolve those cases.

Equation (15) explains one feature of the results: errors accumulated at earlier times may have effects later in the interval. The objective in Eq. (14) does not distinguish between an error near the initial state and an error late in the trajectory. The associated optimization problem permits compromise over the entire interval. We do not infer from these experiments that spectral bias is the sole mechanism of failure, since the initialization scales, optimization budget and representations differ in ways not isolated by the present design. The observed discrepancies provide a practical reason to examine local training with explicitly transmitted initial values.

The global conservation statistics are also informative. The mean energy drift in the symmetric case was 20.1669% for the shallow tanh network and 0.1569% for the circular model. For the asymmetric free case the corresponding values were 55.1541% and 19.2225%. Both are substantial in the latter problem. Under applied torque the mean power-balance defects were 16.4264% and 15.1178%, respectively. These values reinforce the conclusion that better global relative error does not necessarily make an approximation adequate for physical use.

## 7. Results: sequential time-window training

The windowed experiment uses local networks and predicted interface states as specified by Eqs. (22)–(23). Table 5 summarizes the mean relative solution errors and their sample standard deviations. Both architectures improve markedly in this second protocol. Within the windowed protocol, the mean relative error is lower for the circular network in each benchmark.

**Table 5. Windowed error (%, mean ± sample standard deviation) and reduction in mean error relative to windowed tanh.**

| Case | Tanh | Circular | Reduction |
|:---|---:|---:|---:|
| S | 0.018942 ± 0.009329 | 0.000943 ± 0.000903 | 95.02% |
| A | 0.019007 ± 0.012927 | 0.007523 ± 0.007312 | 60.42% |
| F | 0.008196 ± 0.001954 | 0.002597 ± 0.000743 | 68.31% |

The magnitude of the improvement can be visualized using the seed distributions in Figure 7. The vertical logarithmic scale is necessary because the full-domain and windowed errors differ by several orders of magnitude. The small circles show every run, and the diamonds mark arithmetic means. The plot also reveals variability within the asymmetric case; the reduction in the mean should not be interpreted as a guarantee of the same improvement for every realization.

![Figure 7. Distribution of relative errors over five fixed random seeds for the two shallow architectures under global and causal-window training.](figures/comparison.png){width=100%}

The results in Table 5 indicate that paired sine–cosine features retain an advantage when the optimizer operates on short time intervals. However, the large improvement of both methods relative to Table 3 involves more than the ordering of time. Multiple local models replace a single global model, additional collocation nodes are used overall and the candidate budget is different. Direct cross-protocol comparisons do not isolate the causal contribution. The appropriate evidence for the circular representation is the matched comparison within a protocol.

## 7.1. Local error evolution and differential residual

Table 6 reports the evaluation-grid residual RMS for the same windowed runs. In contrast with the global forced case, the circular model now has a smaller average residual as well as a smaller average trajectory error in every benchmark.

**Table 6. Mean strong residual RMS on the evaluation grid (rad/s²), windowed protocol.**

| Case | Shallow tanh | Circular |
|:---|---:|---:|
| S | 0.000473394 | 0.000070815 |
| A | 0.000704145 | 0.000203102 |
| F | 0.000377276 | 0.000149366 |

The absolute discrepancy between prediction and reference in the Euclidean norm of the three components is displayed in Figure 8. At each time, the line represents the median of the five runs and the shaded range represents the observed minimum and maximum, not a confidence interval. The initial state is exact, so the value zero at the initial time is not visible on a logarithmic scale.

![Figure 8. Pointwise vector error across the windowed trajectory: median and full range of five seeds.](figures/window_errors.png){width=100%}

The three benchmarks show different patterns of error accumulation. While the circular model has lower mean relative error, fluctuations across windows remain possible because a local solution inherits the error of its predecessor. An interface value is continuous by construction, but its accuracy depends on the local residual and the preceding value. Better temporal defect resolution can therefore lead to improved global accuracy, without guaranteeing monotonically decreasing relative error over time.

The first component for seed 11 is shown in Figure 9. Its nearly indistinguishable predicted and reference curves are expected from the magnitude of the errors in Table 5; Figure 8 is needed to inspect deviations on a meaningful scale.

![Figure 9. Windowed prediction of the first angular-velocity component for seed 11, compared with the common reference.](figures/window_trajectories.png){width=96%}

## 7.2. Physical consistency and computational cost

The physical diagnostics were evaluated from Eqs. (28)–(29) and the forced energy-balance relation (8). Table 7 presents the mean maximum normalized defect. The circular model has smaller energy and momentum defects in the two torque-free cases, and a smaller power-balance defect in the forced case.

**Table 7. Mean maximum conservation or energy-balance defect (%) for windowed training.**

| Case | Quantity | Tanh | Circular |
|:---|:---|---:|---:|
| S | Energy drift | 0.028412 | 0.002140 |
| S | Momentum magnitude drift | 0.013781 | 0.000832 |
| A | Energy drift | 0.024318 | 0.007765 |
| A | Momentum magnitude drift | 0.012495 | 0.003864 |
| F | Energy-balance defect | 0.021191 | 0.007628 |

A noteworthy feature is that neither kinetic energy nor momentum is directly imposed on the neural approximation. The reduction is consistent with better approximation of Euler's equation, but does not mean the networks are exactly conservative. For case F the quadrature introduces a further numerical error into the power-balance diagnostic.

Table 8 gives the recorded mean wall-clock search times. The total includes candidate initialization searches, not inference cost. In the global protocol the circular implementation is slower, whereas in the windowed protocol it is faster in cases S and F but slower in A. The runs were carried out on a shared CPU host and some supplemental runs overlapped. Thus these numbers are descriptive and should not be used to make hardware-independent efficiency claims.

**Table 8. Mean recorded candidate-search wall time (s).**

| Case | Global tanh | Global circular | Window tanh | Window circular |
|:---|---:|---:|---:|---:|
| S | 2.703 | 3.422 | 1.407 | 1.064 |
| A | 2.347 | 3.393 | 1.944 | 2.446 |
| F | 1.983 | 2.720 | 2.342 | 1.852 |

The principal practical conclusion concerns accuracy within the fixed experimental budgets rather than timing. A rigorous cost comparison would require synchronized measurements on identical hardware, counts of evaluations and memory usage, and comparisons at a common error target. A conventional ODE solver remains the appropriate reference for a known low-dimensional forward problem.

## 8. Discussion

The comparison demonstrates that the representation of the unknown state and the temporal training protocol both materially affect the behavior of the PINNs in Euler dynamics. The paired feature construction is especially suitable for the symmetric free case, whose solution contains a constant-frequency rotation. In the two more difficult cases a circular basis is still associated with lower mean errors, but the accuracy in global training remains poor. This is an important negative result: periodic activations alone do not solve the nonlinear optimization problem.

The sequential method changes the mathematical approximation from a single function fitted on the entire interval to a collection of local functions with consistent initial values. The essential condition is transmitted through Eq. (23), unlike schemes which independently train subdomains against known exact interface values. The global solution is continuous. Error accumulation is nevertheless possible and study of long-horizon errors is required before claiming stability. The estimates discussed in [24] highlight the role of underlying stability in connecting PINN defects to solution error. Stiff ODEs also exhibit distinct training challenges [25]; the cases in this study are not intended as a test of stiffness or chaotic rotation.

There are alternative strategies for encoding physical structure. For instance, Hamiltonian neural networks explicitly model an energy-based vector field [26]. Neural ODEs learn a parameterized evolution law integrated by an ODE solver [27]. Here the governing law is already known and the neural network directly approximates its trajectory. The comparison is therefore fundamentally different from learning an unknown vector field from noisy measurements. The conservation tests establish diagnostic consistency only. The role of a hard initial condition and the paired activation should be distinguished from approaches that enforce a Hamiltonian or invariant exactly.

The distinction between the forward problem and its possible inverse extensions is important. In inverse heat conduction, Al-Mahdawi [28] used Lavrentiev regularization following reduction to a first-kind integral equation; Al-Mahdawi and Alhumaima [29] investigated particle swarm optimization for selecting a Tikhonov regularization parameter. For hollow-cylinder heat exchange, Sidikova and Al-Mahdawi [30] combined projection regularization with Fourier truncation, whereas Al-Mahdawi and Sidikova [31] investigated iterated Lavrentiev regularization for finite-dimensional approximations involving non-injective operators. These studies motivate explicit stability analysis and parameter selection if the gyrating body's inertia or applied torque is subsequently to be recovered from incomplete or noisy observations. They are not numerical baselines for the known-parameter forward Euler problem, and no inverse reconstruction or regularization experiment is claimed here.

Several aspects remain open. The empirical assessment covers three synthetic problems, five seeds and fixed moments of inertia. The observation that the windowed model performs well is not an independent preregistered test of a general method. The interval length was chosen after the global experiments and was not varied in a sensitivity study. The deep tanh control was evaluated only for global training. A stronger follow-up would include a causal weighted PINN, deeper windowed tanh baseline, additional initial states near the unstable intermediate-axis regime, and longer horizons. The numerical effort could be matched by function evaluations or time rather than only the number of trainable scalars and iteration caps. Physical gyro measurements would be needed to assess noise, friction, calibration errors, and inverse estimation of unknown inertia. The present work makes no claims in these areas.

## 9. Conclusion

A paired sine–cosine physics-informed neural representation was examined for the nonlinear Euler initial-value problem. An exact initial-state trial function was common to the circular and tanh networks. Equal scalar parameter counts and a shared residual-based candidate-selection strategy established a controlled comparison of finite-budget global training, including a deep tanh control. The circular model reduced the mean full-domain errors in all three benchmarks, although the asymmetric and forced solutions were still insufficiently accurate.

Sequential training on two-second intervals improved the two shallow models. For the symmetric, asymmetric and forced problems, the circular representation gave relative errors of 0.000943%, 0.007523% and 0.002597%, corresponding to reductions of 95.02%, 60.42% and 68.31% against the matched windowed tanh network. The measured conservation and energy-balance defects were also smaller in the circular trials. These results support further investigation of periodic features in causal, local physics-informed approximations. They do not show that the approach is more efficient than high-order classical integration, or that the same accuracy will extend to noisy measurements, other inertias or long horizons.

**Data and code availability.** The complete Python implementation, configuration, candidate logs, selected weights, reference arrays, trajectory predictions and analysis scripts accompany this manuscript in the reproducibility package. The public repository for the reproducibility materials is https://github.com/hssnkd1/Gyro-CiNN-PINN. All data are synthetic and reproducible from the stated Euler equations. No third-party or personal data were used.

**Funding:** 

**Competing interests:** 

**Author contributions:** 

**Ethics statement.** This numerical study does not involve human participants or animals.

## References

[1] H. Goldstein, C. Poole and J. Safko, *Classical Mechanics*, 3rd ed., Addison-Wesley, 2002. ISBN 9780201657029. https://www.pearson.com/en-us/subject-catalog/p/classical-mechanics/P200000006871/9780201657029

[2] E. Hairer, C. Lubich and G. Wanner, *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations*, 2nd ed., Springer, 2006. https://doi.org/10.1007/3-540-30666-8

[3] E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed., Springer, 1993. https://doi.org/10.1007/978-3-540-78862-1

[4] I. E. Lagaris, A. Likas and D. I. Fotiadis, “Artificial neural networks for solving ordinary and partial differential equations,” IEEE Trans. Neural Networks, 9(5), 987–1000, 1998. https://pubmed.ncbi.nlm.nih.gov/18255782/

[5] M. Raissi, P. Perdikaris and G. E. Karniadakis, “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,” J. Comput. Phys., 378, 686–707, 2019. https://doi.org/10.1016/j.jcp.2018.10.045

[6] G. E. Karniadakis et al., “Physics-informed machine learning,” Nature Reviews Physics, 3, 422–440, 2021. https://doi.org/10.1038/s42254-021-00314-5

[7] L. Lu, X. Meng, Z. Mao and G. E. Karniadakis, “DeepXDE: A deep learning library for solving differential equations,” SIAM Review, 63(1), 208–228, 2021. https://doi.org/10.1137/19M1274067

[8] S. Wang, X. Yu and P. Perdikaris, “When and why PINNs fail to train: A neural tangent kernel perspective,” J. Comput. Phys., 449, 110768, 2022. https://www.sciencedirect.com/science/article/pii/S002199912100663X

[9] S. Wang, Y. Teng and P. Perdikaris, “Understanding and mitigating gradient flow pathologies in physics-informed neural networks,” SIAM J. Sci. Comput., 43(5), A3055–A3081, 2021. https://doi.org/10.1137/20M1318043

[10] A. Krishnapriyan et al., “Characterizing possible failure modes in physics-informed neural networks,” Advances in Neural Information Processing Systems, 34, 2021. https://arxiv.org/abs/2109.01050

[11] S. Wang, S. Sankaran and P. Perdikaris, “Respecting causality for training physics-informed neural networks,” Comput. Methods Appl. Mech. Eng., 421, 116813, 2024. https://doi.org/10.1016/j.cma.2024.116813

[12] A. D. Jagtap and G. E. Karniadakis, “Extended physics-informed neural networks (XPINNs): A generalized space-time domain decomposition based deep learning framework for nonlinear partial differential equations,” Commun. Comput. Phys., 28(5), 2002–2041, 2020. https://global-sci.org/index.php/cicp/article/download/6911/13757/14987

[13] B. Moseley, A. Markham and T. Nissen-Meyer, “Finite basis physics-informed neural networks (FBPINNs): A scalable domain decomposition approach for solving differential equations,” Adv. Comput. Math., 49, 62, 2023. https://doi.org/10.1007/s10444-023-10065-9

[14] R. Mattey and S. Ghosh, “A novel sequential method to train physics informed neural networks for Allen Cahn and Cahn Hilliard equations,” Comput. Methods Appl. Mech. Eng., 390, 114474, 2022. https://www.sciencedirect.com/science/article/pii/S0045782521006939

[15] M. Tancik et al., “Fourier features let networks learn high frequency functions in low dimensional domains,” Advances in Neural Information Processing Systems, 33, 2020. https://arxiv.org/abs/2006.10739

[16] V. Sitzmann, J. Martel, A. Bergman, D. Lindell and G. Wetzstein, “Implicit neural representations with periodic activation functions,” Advances in Neural Information Processing Systems, 33, 2020. https://proceedings.neurips.cc/paper/2020/hash/53c04118df112c13a8c34b38343b9c10-Abstract.html

[17] N. Rahaman et al., “On the spectral bias of neural networks,” Proc. ICML, PMLR 97, 5301–5310, 2019. https://proceedings.mlr.press/v97/rahaman19a.html

[18] G. Cybenko, “Approximation by superpositions of a sigmoidal function,” Math. Control Signals Systems, 2, 303–314, 1989. https://doi.org/10.1007/BF02551274

[19] K. Hornik, “Approximation capabilities of multilayer feedforward networks,” Neural Networks, 4(2), 251–257, 1991. https://doi.org/10.1016/0893-6080(91)90009-T

[20] D. C. Liu and J. Nocedal, “On the limited memory BFGS method for large scale optimization,” Math. Programming, 45, 503–528, 1989. https://users.iems.northwestern.edu/~nocedal/Abstracts/limited-memory.html

[21] R. H. Byrd, P. Lu, J. Nocedal and C. Zhu, “A limited memory algorithm for bound constrained optimization,” SIAM J. Sci. Comput., 16(5), 1190–1208, 1995. https://doi.org/10.1137/0916069

[22] P. Virtanen et al., “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” Nature Methods, 17, 261–272, 2020. https://arxiv.org/abs/1907.10121

[23] C. Wu, M. Zhu, Q. Tan, Y. Kartha and L. Lu, “A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks,” Comput. Methods Appl. Mech. Eng., 403, 115671, 2023. https://arxiv.org/abs/2207.10289


[24] S. Mishra and R. Molinaro, “Estimates on the generalization error of physics-informed neural networks for approximating PDEs,” IMA J. Numer. Anal., 43(1), 1–43, 2023. https://doi.org/10.1093/imanum/drab093

[25] W. Ji, W. Qiu, Z. Shi, S. Pan and S. Deng, “Stiff-PINN: Physics-informed neural network for stiff chemical kinetics,” J. Phys. Chem. A, 125, 8098–8106, 2021. https://pubmed.ncbi.nlm.nih.gov/34463510/

[26] S. Greydanus, M. Dzamba and J. Yosinski, “Hamiltonian neural networks,” Advances in Neural Information Processing Systems, 32, 2019. https://arxiv.org/abs/1906.01563

[27] R. T. Q. Chen, Y. Rubanova, J. Bettencourt and D. Duvenaud, “Neural ordinary differential equations,” Advances in Neural Information Processing Systems, 31, 2018. https://arxiv.org/abs/1806.07366

[28] H. K. Al-Mahdawi, “Solving of an inverse boundary value problem for the heat conduction equation by using Lavrentiev regularization method,” J. Phys.: Conf. Ser., 1715(1), 012032, 2021. https://doi.org/10.1088/1742-6596/1715/1/012032

[29] H. K. Al-Mahdawi and A. S. Alhumaima, “Particle swarm optimization method for parameter selecting in Tikhonov regularization method for solving inverse problems,” e-Prime – Advances in Electrical Engineering, Electronics and Energy, 10, 100750, 2024. https://doi.org/10.1016/j.prime.2024.100750

[30] A. I. Sidikova and H. K. Al-Mahdawi, “The solution of inverse boundary problem for the heat exchange for the hollow cylinder,” AIP Conf. Proc., 2398(1), 060050, 2022. https://doi.org/10.1063/5.0094343

[31] H. K. Al-Mahdawi and A. I. Sidikova, “Iterated Lavrent’ev regularization with the finite-dimensional approximation for inverse problem,” AIP Conf. Proc., 2398(1), 060080, 2022. https://doi.org/10.1063/5.0093361
