# Causal Time-Windowed Circular Physics-Informed Neural Networks for Nonlinear Gyroscopic Dynamics

This repository accompanies the revised manuscript (31 references). The complete benchmark, raw data, candidate records, selected weights, logs, and original analysis are provided in benchmark/. All prior numerical results remain unchanged.

## Reproduce
From benchmark/, run the commands in benchmark/README.md. In particular:
```bash
python -m pip install -r requirements.txt
python benchmark.py
python deep_check.py
python window_check.py
python verify.py
python summarize.py
```

To verify the shipped numerical results without retraining, run only
`python verify.py` using the supplied files. All 75 selected run metrics were recomputed successfully from stored weights.

To regenerate manuscript figures, run `python manuscript/figures.py` from the repository root. For the full comparison graphic, copy benchmark/results/Gyro_CiNN_Results.png to manuscript/figures/comparison.png. The editable manuscript source and Word/PDF editions are located in manuscript/. To rebuild the source using Pandoc, run from manuscript/:
```bash
pandoc article.md -f markdown+tex_math_dollars -o Gyro_CiNN_Manuscript.docx
python format_docx.py
```
Convert to PDF with LibreOffice. The provided DOCX already contains editable native equations and tables.

## Scope and provenance
Synthetic Euler ODEs only; no measured sensor data or reference trajectories in training. This is the paired sine–cosine circular architecture, not SDG-CiNN. Global and time-windowed protocols have different total budgets, so compare models within each protocol. See manuscript and benchmark/results/REPORT.md for details.

## Repository
https://github.com/hssnkd1/Gyro-CiNN-PINN

The revision adds four references on inverse problems and regularization to the Discussion and bibliography. All previous experiments, parameters, stored outputs and conclusions remain unchanged. The sole author is Hassan K. Al-Mahdawi; funding and competing-interest declarations remain to be confirmed.
