# Pilot benchmark results

Five fixed seeds per case/method. All numbers are from recorded executions; reported errors are percentages.

## Global training (mean ± sample standard deviation, relative L2 error %)

| Case | Shallow tanh | Circular | Deep tanh |
|---|---:|---:|---:|
| symmetric_free | 24.378302 ± 4.685835 | 0.136123 ± 0.100694 | 25.014757 ± 5.382741 |
| asymmetric_free | 77.246418 ± 16.972335 | 29.951752 ± 19.668818 | 61.293360 ± 11.721819 |
| asymmetric_forced | 21.755300 ± 8.025345 | 13.802089 ± 1.969989 | 34.242544 ± 20.087850 |

All 45 selected global trials reached the 900-iteration cap. Circular error is smaller in every case on average, but accuracy is inadequate in the harder global problems; circular residual is not always lower. The result does not establish superiority after full optimizer convergence.

## Causal time-window check (2-second windows)

| Case | Tanh L2 error % | Circular L2 error % | Relative reduction | Tanh residual RMS | Circular residual RMS |
|---|---:|---:|---:|---:|---:|
| symmetric_free | 0.018942 ± 0.009329 | 0.000943 ± 0.000903 | 95.02% | 0.000473394 | 7.08152e-05 |
| asymmetric_free | 0.019007 ± 0.012927 | 0.007523 ± 0.007312 | 60.42% | 0.000704145 | 0.000203102 |
| asymmetric_forced | 0.008196 ± 0.001954 | 0.002597 ± 0.000743 | 68.31% | 0.000377276 | 0.000149366 |

## Conservation and energy balance under windowed training

| Case | Metric | Tanh mean % | Circular mean % |
|---|---|---:|---:|
| symmetric_free | energy_drift_pct | 0.028412 | 0.002140 |
| symmetric_free | angular_momentum_drift_pct | 0.013781 | 0.000832 |
| asymmetric_free | energy_drift_pct | 0.024318 | 0.007765 |
| asymmetric_free | angular_momentum_drift_pct | 0.012495 | 0.003864 |
| asymmetric_forced | energy_balance_defect_pct | 0.021191 | 0.007628 |

## Search cost (approximate host wall-clock seconds, mean across seeds)

| Case | Global tanh | Global circular | Window tanh | Window circular |
|---|---:|---:|---:|---:|
| symmetric_free | 2.703 | 3.422 | 1.407 | 1.064 |
| asymmetric_free | 2.347 | 3.393 | 1.944 | 2.446 |
| asymmetric_forced | 1.983 | 2.720 | 2.342 | 1.852 |

Timing is illustrative, not a rigorous comparative speed measure. Some supplementary runs overlapped on the shared host.

## Verification

All 75 selected global, deep, and windowed trajectories were regenerated from saved weights; reported metrics passed numerical consistency checks. Analytic parameter gradients and time derivatives were checked by central finite differences. Two independent high-accuracy numerical solvers agreed within 2.1e-11 rad/s for all cases. Initial conditions enforced exactly. See verification.log.

## Decision
These pilot results justify further investigation. The windowed circular architecture gave smaller average reference errors, residual RMS and energy drift/balance defects on all three benchmarks, but the window protocol is a post-hoc modification and the comparison is limited to synthetic forward models. Do not make publication claims without testing longer horizons, near-separatrix dynamics, wider initialization/optimization settings, a stronger causal PINN baseline, noise and inverse identification, and independent experimental gyro measurements where available. No claim of novelty has been established.
