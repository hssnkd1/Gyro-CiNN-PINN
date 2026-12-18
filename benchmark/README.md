# Gyroscopic dynamics: circular versus tanh physics-informed networks
Preliminary reproducibility package. No manuscript, trained on synthetic physics only; no clinical or experimental sensor data.

## Reproduce (Python 3.11+; NumPy/SciPy, no PyTorch or GPU required)
Create a virtual environment, install requirements, then run from project directory:
```
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows cmd: .venv\Scripts\activate.bat
pip install -r requirements.txt
python benchmark.py
python deep_check.py
python window_check.py
python verify.py
python summarize.py
```
For comparable CPU timings set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.
In Windows cmd: `set OPENBLAS_NUM_THREADS=1` and `set OMP_NUM_THREADS=1`.
Commands overwrite results in the results folder. Archive these first if desired.

## Formulation
Euler angular-velocity equations in the body-fixed principal axes:
`dω_i/dt = ((I_j - I_k) ω_j ω_k + τ_i(t))/I_i`, with cyclic (i,j,k).
The forced case uses torque `[0.18 sin(1.3t), 0.13 cos(0.8t), 0.09 sin(0.6t+0.4)]` N m; free cases use zero torque.
Moments of inertia, initial angular velocity, and durations are in benchmark.py and results/config.json.
Both solvers enforce the initial state exactly: `ω_hat(t)=ω_0+(t/T)h(2t/T-1)`.
Shallow tanh uses 32 trainable scalar preactivations, each followed by tanh. Circular uses 20 trainable scalar preactivations, each generating paired sin and cos features, projected linearly to the three outputs. Both have 163 parameters. This is a specific pilot definition of a circular PINN—not an implementation of the user's previous radial, Ritz or spectral-defect adaptive methods.
The loss is the mean squared strong Euler residual across all three equations and all collocation times.
Analytic derivatives with respect to time and parameters are implemented in float64.
Reference trajectory: SciPy DOP853 (rtol 1e-12, atol 1e-14) at 2001 points, used only for evaluation, never for training or model selection. Symmetric case checked against analytical solution.
Global: 256 training points (including endpoints), 255 physics-validation midpoint nodes; 5 seeds; per seed each architecture tries three initialization slope scales 1,4,8 and selects minimum validation residual. L-BFGS-B (unconstrained), 900 iteration cap per candidate.
Deep tanh check: 1-10-10-3 architecture with 163 parameters, same global settings.
Window check: 2 s nonoverlapping windows; each enforces the preceding predicted terminal value as its initial state (no reference state resets), 5 or 6 local networks per trajectory; 96 collocation and 95 validation midpoint nodes per window; same seeds; two initial scales 1 and 4; 500 iteration cap per candidate. Fewer parameters per local model are not implied: both use 163 per window, 815 or 978 per trajectory. This is a separate post-hoc engineering sensitivity check, not the original global-budget comparison.

## Outputs
- results/runs.csv, candidates.csv, summary.csv: global individual runs, all candidate optimizer records, grouped mean/std/median.
- results/deep_runs.csv, deep_candidates.csv: deep tanh control.
- results/window_runs.csv, window_candidates.csv, window_summary.csv: causal windowed comparisons.
- results/*trajectories.npz and *_weights.npz: evaluation arrays and selected weights.
- results/training_history.npz: selected global optimization traces (one value per iteration).
- results/*.png: accuracy and trajectory graphics.
- results/REPORT.md: consolidated pilot result summary.
- run.log, deep.log, window.log, verification.log: execution records.

## Metrics
Relative L2 error (%) = 100 ||prediction-reference||_F / ||reference||_F on the dense time grid.
RMSE and maximum absolute angular velocity error in rad/s. Physics residual RMS in rad/s².
Energy drift (%) and angular momentum magnitude drift (%) are maximum absolute deviations from initial value, normalized by initial value, for torque-free cases.
For forced motion, the energy-balance defect compares kinetic-energy change against integrated external power using composite trapezoid integration on the dense grid.
Timing is elapsed CPU-host wall-clock per hyperparameter search; it is implementation- and load-dependent, not a rigorous speed benchmark (some supplemental runs overlapped). Global results and windowed results differ in total training budgets and total parameters; only compare architectures within each protocol.
No assumption of converged optimizer when iteration cap is reached. Do not infer accuracy from residual alone. No validation on physical sensor measurements, no noise/parameter-identification or comparative study with modern causal/adaptive PINNs yet. The pilot does not establish novelty or superiority over general ODE solvers.
