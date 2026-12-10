# ANN–HHO on the Hybrid AC/DC CIGRE LV Topology-3 Benchmark

Python implementation and numerical benchmark of **ANN–HHO**, standard **Harris Hawks Optimization (HHO)**, and **Particle Swarm Optimization (PSO)** for the coordination of voltage source converter (VSC) setpoints in the hybrid AC/DC CIGRE European low-voltage (LV) network with the fully parallel DC overlay (Topology-3).

The three methods are evaluated with the same design-oriented digital twin (DT), built on the PyDAE network model, under identical network constraints, variable limits, objective, and population/iteration budget. The repository contains the network model, the optimization code, the saved optimization runs, the 24-hour validation results, and the figures of the comparison.

---

## 1. Project overview

| Item | Content |
|---|---|
| Problem | Active/reactive power setpoints of eight VSCs (16 decision variables) that minimize the power imported from the upstream grid while respecting per-phase voltage and feeder-current limits |
| Network | Hybrid AC/DC CIGRE European LV benchmark, Topology-3 DC overlay (PyDAE model) |
| Methods | PSO, HHO, and ANN–HHO (HHO with adaptive objective weighting, ANN-weight-normalized penalties, and gradient-informed energy boosting) |
| Design scenario | Scenario-4 (high DC penetration) |
| Validation | Final setpoints of every run evaluated over 24 h in Scenarios 1–4 |
| Runs | 10 seeded runs per method (seeds 1001–1010), 2 search agents, 20 iterations |

## 2. Research problem and methodology

**Decision vector.** One fixed setpoint vector
`x = [P_1, Q_1, …, P_8, Q_8]`, in per unit of the rating `S_max` of each converter, with
`P ∈ [−1, 1] pu` and `Q ∈ [−0.4, 0.4] pu`. The active and reactive setpoints are divided equally among the three phases.

**Digital-twin evaluation (`evaluate_24h`).** Every candidate is simulated in PyDAE over the complete 24-hour load profile (hourly piecewise-constant loads, six evaluation points per hour). Its score is

```text
score = 24-h average active power imported at MV0
        + 1e12 × (largest instantaneous sum of squared per-phase voltage violations of the day)
        + 1e12 × (sum over the nine feeder-head phases of the largest daily current exceedance)
```

so that any constraint violation dominates the objective, and a feasible candidate is scored by its 24-hour average import.

**Constraints.**

- Bus voltages: 0.95–1.05 pu, all three phases, at 15 monitored buses
  (R01, R11, R15–R18, I02, C01, C12–C14, C17–C20).
- Feeder-head phase currents (residential R01, industrial I01, commercial C01): 500 kVA, 160 kVA, and 300 kVA divided by 690 V, i.e., 724.6 A, 231.9 A, and 434.8 A.

**Droop control.** All simulations, including candidate evaluations and validation, keep the decentralized AC/DC droop control of the eight converters active (`K_acdc = 1e6` W/pu); the optimized setpoints enter the droop law as converter references.

**Base Case.** The reference operating point uses the default active-power setpoints of the converters (`p_pu` in `ann_hho_topo3.vscs`) with zero reactive power and the same droop control.

**Scenarios.** Scenario-1 to Scenario-4 correspond to `Case 0`–`Case 3` of `model/cigre_lv.xlsx`: the original benchmark AC load, an AC stress case with additional charging loads, and 40% and 70% of the distributed-load demand transferred to the DC network.

## 3. Hybrid AC/DC CIGRE LV Topology-3 network

A DC network operating at 800 V (pole-to-pole) is installed in parallel with the residential, industrial, and commercial AC feeders of the CIGRE European LV benchmark. The converter at I01 regulates the voltage of the DC network (bus H01 at 800 V) and receives no setpoints. The eight dispatchable converters are:

| VSC (AC bus) | DC bus | Rating `S_max` (kVA) | Default `p_pu` (Base Case) |
|---|---|---|---|
| R01 | S01 | 150 | −1.0 |
| R10 | S10 | 50 | 1.0 |
| R14 | S14 | 20 | 1.0 |
| I02 | H02 | 50 | 0.5 |
| C01 | D01 | 150 | −1.0 |
| C09 | D09 | 20 | 0.5 |
| C11 | D11 | 50 | 1.0 |
| C16 | D16 | 20 | 1.0 |

Positive active power is delivered to the AC network. The PyDAE model has one differential state and 696 algebraic variables.

## 4. Compared methods

| Method | Search variables | Settings |
|---|---|---|
| PSO | 16 setpoints | `w = 0.85`, `c1 = c2 = 1.3`, positions clipped to the bounds |
| HHO | 16 setpoints | standard HHO phases, Lévy flights with `β = 1.5`, rapid dives |
| ANN–HHO | 30 weights of an ANN that generates the 16 setpoints | see below |

The PSO and HHO trial functions are taken unchanged from the implementation of the published digital-twin study.

**ANN–HHO.** The hawks encode the 30 weights (bounds `[−2, 2]`) of a 4–4–2 network with `tanh` units, shared by the eight converters. Its four inputs are standardized descriptors of each converter, computed from the Base-Case 24-hour run of the design scenario:

1. minimum phase-voltage magnitude at its AC bus (pu),
2. maximum feeder-head phase current of its feeder relative to the limit,
3. rating `S_max / 150 kVA`,
4. default active-power setpoint `p_pu`.

The two outputs are scaled to the `P` and `Q` limits. The three mechanisms of ANN–HHO are applied with
`κ = 0.44`, `Δf_th = 0.05`, `η_G = 0.6`, `ε = 0.01`, `μ = 1e-4`, and penalty factor `λ = 1e12`:

- variance-based adaptive weights of the three score components (imported power, voltage violation, current violation), with a lower bound of 0.05;
- ANN-weight-normalized constraint penalty `Ω = λ·violation / (‖W‖ + ε)`;
- gradient-informed escape-energy boosting `E_boost = E·B(t)`, with the gradient norm estimated from one random-direction perturbation per iteration.

All reported quantities use the unchanged digital-twin score, so the three methods are compared on the same objective.

## 5. Repository structure

```text
ANN-HHO_on_Topology-3/
├── ann_hho_topo3.py          Core module: model set-up, DT evaluation (evaluate_24h),
│                             PSO, HHO, ANN–HHO, run_trial, validate; command-line runner
├── analysis.py               Validation of all final setpoints, tables, and figures
├── profiles.py               Voltage, feeder-loading, and imported-power indicators
│                             of the Base Case and the final setpoints
├── ANN_HHO_Topology3.ipynb   Notebook that loads the model, reproduces the tables
│                             and Figures 1–2 from the saved results, and can rerun the study
├── make_notebook.py          Script that generates the notebook skeleton
├── model/                    PyDAE model of the hybrid CIGRE LV network
│   ├── cigre_eu_lv_acdc.py         generated model class
│   ├── solver_*.cp310-win_amd64.pyd   compiled solvers (Windows, Python 3.10)
│   ├── build/                      sparse Jacobians and generated C sources
│   ├── cigre_eu_lv_acdc.hjson/.json  network data
│   ├── cigre_eu_lv_acdc_tools.py   load-profile reader
│   ├── cigre_lv.xlsx               load profiles of the four scenarios
│   └── xy_0.json, xy_1.json        solver initialization files
├── reference/                Reference results of the published digital-twin study
│   ├── trials_pop2_iter20.json          ten stored HHO and PSO runs
│   ├── optimized_params_*_phase_current.json   published HHO and PSO setpoints
│   └── source_md5.txt                   checksums of the reference files
├── results/                  Saved results of this benchmark (see Section 9)
└── figures/                  Figures 1–3 (PDF and PNG)
```

## 6. Software requirements and installation

The compiled PyDAE solvers (`model/solver_*.cp310-win_amd64.pyd`) require **Windows (64-bit)** and **Python 3.10**. PyDAE itself is not needed to run the generated model.

| Package | Used by |
|---|---|
| numpy, scipy, cffi | PyDAE model and solvers |
| pandas, openpyxl | load profiles (`cigre_lv.xlsx`), tables |
| matplotlib | figures |
| jupyter | notebook |
| nbformat | only `make_notebook.py` |

```bash
conda create -n annhho python=3.10
conda activate annhho
pip install numpy scipy cffi pandas openpyxl matplotlib jupyter nbformat
git clone https://github.com/MustafaKamoona/ANN-HHO_on_Topology-3.git
cd ANN-HHO_on_Topology-3
```

The code has been checked with Python 3.10.9, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, matplotlib 3.10.3, cffi 2.0.0, and openpyxl 3.1.5.

`ann_hho_topo3.py` changes the working directory to `model/` on import, because the PyDAE model reads `xy_0.json` and `build/` relative to it; all result paths are absolute.

## 7. How to run

**Reproduce the tables and figures from the saved results (recommended).**
Open `ANN_HHO_Topology3.ipynb` and run all cells with `RUN = False` (default). The notebook loads `results/trials_*.json` and `results/validation.json`, prints the design-scenario statistics and Tables 1–2, and redraws Figures 1–2.

**Rerun the optimization.**

- In the notebook, set `RUN = True` (about one hour on a laptop). This overwrites `results/trials_*.json` and `results/validation.json`.
- From a terminal, one method at a time:
  ```bash
  python ann_hho_topo3.py PSO 10
  python ann_hho_topo3.py HHO 10
  python ann_hho_topo3.py ANN-HHO 10
  ```
  Run *k* uses seed `1000 + k`. The script appends to `results/trials_<METHOD>.json` and continues from the last completed run, so an existing file with ten runs is left unchanged; move or rename it to start a new series.

**Validate the final setpoints.**
```python
import analysis as A
val = A.run_validation(A.load_trials(), force=True)   # writes results/validation.json
```

**Voltage, loading, and power indicators (Figure 3).**
```bash
python profiles.py          # writes results/profiles.json
```
```python
import analysis as A
A.figure3(A.load_profiles())   # figures/Fig3_ANNHHO_voltage_current_power.pdf/.png
```
`profiles.py` runs every evaluation in a fresh process and accepts it only if its imported power reproduces `results/validation.json`.

**Regenerate the notebook skeleton.** `python make_notebook.py` rewrites `ANN_HHO_Topology3.ipynb` without outputs.

## 8. Optimization settings and reproducibility

| Setting | Value |
|---|---|
| Population / iterations | 2 / 20 for all methods (`POP`, `ITERS`) |
| Random seeds | 1001–1010, identical for all methods |
| Penalty coefficients | `1e12` (voltage and current) |
| Design scenario | Scenario-4 (`Case 3`) |
| Evaluation | 24 h, six evaluation points per hour |

The methods share the population size and the number of iterations, but not the number of digital-twin evaluations, which depends on their update rules (HHO rapid dives and the ANN–HHO gradient estimate add evaluations); the counter `N_EVALS` records every 24-hour evaluation.

The compiled PyDAE solver can terminate when several models are created in one process, and the load workbook can fail to load when it is read concurrently. `make_fresh_model` therefore retries the workbook read, and `profiles.py` runs each evaluation in a fresh process and repeats failed evaluations.

## 9. Generated results and figures

| File | Content |
|---|---|
| `results/trials_PSO.json`, `trials_HHO.json`, `trials_ANN-HHO.json` | Ten runs per method: final setpoint `x_best`, imported power, violations, iteration of first feasible solution, convergence histories, evaluation count, run time (ANN–HHO also: weights and adaptive-mechanism histories) |
| `results/validation.json` | 24-h validation in Scenarios 1–4 of every final setpoint, the Base Case (key `'Uncoord.'`), and the published digital-twin setpoints (keys `'Ch3-HHO'`, `'Ch3-PSO'`) |
| `results/profiles.json` | Voltage range, mean voltage deviation, feeder loading, and imported power of the Base Case and of every final setpoint |
| `results/ann_features.json` | ANN input descriptors of the eight converters (raw and standardized) |
| `results/Table1_scenarios.csv` | 24-h average imported power per scenario (mean ± std, feasible setpoints) |
| `results/Table2_summary.csv` | Objective, maximum violations, feasible cases, evaluations, and run time per method |
| `results/log_*.txt` | Console logs of the runs; `log_ANN-HHO_corrupted_run.txt` records an earlier run affected by a failed read of the load workbook and is not used in the results |
| `figures/Fig1_ANNHHO_scenarios` | Daily imported-energy reduction and worst current violation per scenario |
| `figures/Fig2_ANNHHO_convergence` | Best feasible imported power per iteration and share of runs with a feasible best solution |
| `figures/Fig3_ANNHHO_voltage_current_power` | Voltage range, feeder loading, and imported-power reduction relative to the Base Case |

In `validation.json` and in Figure 1, the reference labelled `'Uncoord.'` / "No coordination" is the Base Case described in Section 2: default setpoints with the droop control active.

**Summary (`results/Table2_summary.csv`; 10 final setpoints × 4 scenarios = 40 validation cases per method):**

| Method | Objective `P_MV0`, Scenario-4 (kW) | Max. voltage violation (V) | Max. current violation (A) | Feasible cases | DT evaluations / run | Time / run (min) |
|---|---|---|---|---|---|---|
| PSO | 505.45 ± 0.97 | 0.00 | 67.20 | 28/40 | 42 | 1.1 |
| HHO | 503.70 ± 0.17 | 0.00 | 4.56 | 39/40 | 94 | 2.4 |
| ANN–HHO | 504.02 ± 1.11 | 0.00 | 19.07 | 34/40 | 114 | 2.7 |

The reported setpoints are the best feasible solutions found under the stated budget; global optimality is not claimed.

## 10. Related publications and citation

The network, the digital-twin formulation, and the ANN–HHO method are described in the following publications. The Topology-3 comparison in this repository applies the published ANN–HHO method to the published digital-twin setpoint problem and has not been published as a separate article.

1. M. A. Kamoona and J. M. Mauricio, "Hybrid AC/DC Topologies for the CIGRE Low-Voltage Benchmark Performance Evaluation," *Eng*, vol. 7, no. 4, p. 147, 2026.
2. M. A. Kamoona and J. M. Mauricio, "Design-Oriented Digital Twin Framework for Optimal VSC Setpoint Synthesis in Hybrid AC/DC CIGRE Low-Voltage Networks," *IEEE Access*, vol. 14, pp. 97232–97255, 2026, doi: 10.1109/ACCESS.2026.3707637. Data and code: IEEE DataPort, doi: 10.21227/98rq-9a79.
3. M. A. Kamoona, A. L. Saleh, J. M. Mauricio, and L. Számel, "Adaptive ANN–HHO framework with gradient-informed energy boosting for voltage stability and power loss reduction in hybrid AC/DC microgrid," *Electric Power Systems Research*, vol. 260, p. 113273, 2026.

Related tools and methods:

- J. M. Mauricio, *PyDAE: Python-based Differential-Algebraic Equation Tools for Power System Modeling*, https://github.com/pydae/pydae.
- A. A. Heidari, S. Mirjalili, H. Faris, I. Aljarah, M. Mafarja, and H. Chen, "Harris hawks optimization: Algorithm and applications," *Future Generation Computer Systems*, vol. 97, pp. 849–872, 2019.
- K. Strunz et al., *Benchmark Systems for Network Integration of Renewable and Distributed Energy Resources*, CIGRE Technical Brochure 575, Task Force C6.04.02, 2014.

When using this code, please cite the publications above and this repository.

## 11. Author and contact

**Mustafa A. Kamoona**
Department of Electrical Engineering, Escuela Técnica Superior de Ingeniería, Universidad de Sevilla, Spain
GitHub: [MustafaKamoona](https://github.com/MustafaKamoona)

Questions and issues can be submitted through the issue tracker of this repository.
