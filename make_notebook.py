"""Builds ANN_HHO_Topology3.ipynb (run once; the notebook is then edited/run in Jupyter)."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# ANN–HHO on CIGRE LV Topology-3 (digital-twin setpoint problem)

PSO, HHO and ANN–HHO are compared on **the same** design-oriented digital twin as the published digital-twin study:
same Topology-3 model, VSC setpoint problem (8 VSCs, 16 variables), four load scenarios,
objective (24-h average imported power at MV0 + $10^{12}\\times$ violation penalties),
voltage limits (0.95–1.05 pu), phase-current limits, variable limits
($P\\in[-1,1]$ pu, $Q\\in[-0.4,0.4]$ pu of $S_{max}$) and population/iteration budget
($N_{pop}=2$, $T=20$, design scenario = Scenario-4).

Files: `model/` (PyDAE model of the digital-twin study, unchanged), `reference/` (read-only copy of the published digital-twin results),
`ann_hho_topo3.py` (DT evaluation + PSO/HHO copied verbatim, ANN–HHO added), `analysis.py`
(validation, tables, figures), `results/`, `figures/`."""),

md("## 1. Load the Topology-3 model"),
code("""%matplotlib inline
import json, inspect
import numpy as np, pandas as pd
import ann_hho_topo3 as m
import analysis as A
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)

model, load, params = m.make_fresh_model(m.EXCEL_FILE, m.CASE, m.params_0, m.vscs)
print('Model:', type(model).__module__, '| working dir:', m.MODEL_DIR)
print(pd.DataFrame(m.vscs)[['name','bus_ac','bus_dc','S_max','p_pu','K_acdc']].to_string(index=False))
print('Decision vector: 16 = 8 VSC x (P, Q);  bounds per VSC:', m.bounds[:2])
print('Voltage band:', m.V_min, '-', m.V_max, 'pu of', round(m.V_base, 2), 'V')
print('Phase-current limits (A):', {k: round(v, 1) for k, v in m.phase_limits.items()})
print('Penalties:', m.voltage_penalty, m.current_penalty, '| monitored buses:', len(m.monitored_buses))"""),

md("## 2. Load the four scenarios\n"
   "Scenario-1…4 = `Case 0…3` of `cigre_lv.xlsx`. The Base Case (default setpoints, Q = 0, same droop as the optimised cases; key `'Uncoord.'`) is evaluated with the same 24-h simulation."),
code("""val = A.run_validation(A.load_trials())      # cached in results/validation.json
pd.DataFrame({s: {k: v for k, v in val['Uncoord.'][s].items() if k in
             ('avg_p_kw','energy_kwh','v_viol_V','i_viol_A','feasible')} for s in A.SCEN})"""),

md("## 3. PSO / HHO reference setup\n"
   "`run_pso_trial` and `run_hho_trial` are copied unchanged from `HHO_PSO_Sensitivity_Analysis.ipynb` "
   "(PSO: w = 0.85, c1 = c2 = 1.3; HHO: Lévy β = 1.5, rapid dives). "
   "Check: the stored setpoints of the published digital-twin study, re-evaluated here, reproduce the published values "
   "(HHO 503.70 kW and PSO 504.69 kW in Scenario-4; PSO residual 0.2 A in Scenario-2)."),
code("""chk = {k: {s: {kk: val[k][s][kk] for kk in ('avg_p_kw','v_viol_V','i_viol_A','feasible')}
            for s in A.SCEN} for k in ('Ch3-HHO', 'Ch3-PSO')}
display(pd.concat({k: pd.DataFrame(v) for k, v in chk.items()}))
print('Stored Ch3 trial statistics (unseeded, 10 runs):')
display(A.table_design(A.load_trials(), A.stored_reference()).loc[['HHO (Ch3 stored, unseeded)', 'PSO (Ch3 stored, unseeded)']])"""),

md("""## 4. ANN–HHO implementation
The hawks are the 30 weights of a 4–4–2 tanh ANN shared by the eight VSCs. Its inputs are four static
descriptors of each VSC, taken from the Base-Case 24-h run of the design scenario (analogue of the
inputs of the ANN controller in the published ANN–HHO study, $V_{bus}, I_{bus}, P_{ref}, Q_{ref}$); its outputs are $(P, Q)$ scaled to the same limits.
The three ANN–HHO enhancements are kept: variance-based adaptive weights $\\alpha,\\beta,\\gamma$;
normalised penalty $\\Omega=\\lambda\\,\\mathrm{viol}/(\\lVert W\\rVert+\\epsilon)$ ($\\lambda=10^{12}$, as the DT penalty,
$\\epsilon=0.01$); gradient-informed boosting $E_{boost}=E\\,B(t)$ with $\\kappa=0.44$, $\\Delta_f^{th}=0.05$,
$\\eta_G=0.6$, plus $\\mu\\lVert W\\rVert^2$ ($\\mu=10^{-4}$). Results are reported with the unchanged DT score."""),
code("""raw, z = m.get_features()
display(pd.DataFrame(raw, index=[v['name'] for v in m.vscs],
        columns=['V_min (pu)', 'I_area/I_lim', 'S_max/150kVA', 'p_pu default']).round(3))
print(inspect.getsource(m.ann_decode))
print(inspect.getsource(m.run_ann_hho_trial))"""),

md("## 5. Run the comparison\n"
   "10 runs per method on Scenario-4, seed = 1000 + run number for every method (same initial population for PSO and HHO). "
   "`RUN = True` repeats the runs (~1 h); otherwise the saved results are loaded. "
   "From a terminal the runs can also be made with `python ann_hho_topo3.py <PSO|HHO|ANN-HHO> 10`."),
code("""RUN = False
if RUN:
    import os
    for a in A.METHODS:
        out = os.path.join(m.RESULTS_DIR, f'trials_{a}.json'); res = []
        for k in range(1, 11):
            r = m.run_trial(a, seed=1000 + k); r['trial_num'] = k; res.append(r)
            json.dump(res, open(out, 'w'), indent=1)
    val = A.run_validation(A.load_trials(), force=True)
trials = A.load_trials()
for a in A.METHODS:
    print(a.ljust(8), ' '.join(f"{r['final_power_kw']:.2f}{'' if A.feasible(r) else '*'}" for r in trials[a]))
print('* = best solution of the run violates a constraint')"""),

md("## 6. Tables"),
code("""print('Design scenario (Scenario-4), 10 seeded runs per method:')
display(A.table_design(trials, A.stored_reference()).round(2))
print('Table 1 - 24-h average imported power at MV0 (kW), mean ± std over the 10 final setpoints '
      '(feasible setpoints in brackets); † = constraint violated')
T1 = A.table1(val); display(T1)
print('Table 2 - Validation of the 10 final setpoints of each method in the 4 scenarios (40 cases)')
T2 = A.table2(trials, val); display(T2)
T1.to_csv(m.RESULTS_DIR + '/Table1_scenarios.csv'); T2.to_csv(m.RESULTS_DIR + '/Table2_summary.csv')"""),

md("## 7. Figures (saved as PDF and PNG in `figures/`)"),
code("""fig1 = A.figure1(val)"""),
code("""fig2 = A.figure2(trials)"""),

md("## Verification checklist\n"
   "The first check compares the files in `reference/` with the original digital-twin project at the "
   "local path given in the cell; where that project is not available, the check prints `False`."),
code("""import hashlib, os
src = r'E:/PhD/OFO_paper/HHO_&_PSO_Last_updated_Final_2/ACDC_CIGRE_PSO_HHO_CODES_DATA_V2'
ref = dict(l.split(' *')[::-1] for l in open(m.HERE + '/reference/source_md5.txt').read().split(chr(10)) if l)
for f, h in ref.items():
    p = os.path.join(src, f)
    now = hashlib.md5(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else 'missing'
    print(f'{f:45s} original DT file unchanged: {now == h}')
print('Same topology/model files  : model/ is a byte copy of the DT project')
print('Same scenarios             :', m.SCENARIOS)
print('Same objective/constraints : evaluate_24h copied verbatim; penalties', m.voltage_penalty, m.current_penalty)
print('Same limits                : P', m.bounds[0], 'Q', m.bounds[1], '| V', m.V_min, m.V_max)
print('Same budget                : pop', m.POP, 'iter', m.ITERS, '| seeds 1001-1010 for all methods')
print('Evaluations per run (mean) :', {a: np.mean([r['n_evals'] for r in trials[a]]) for a in A.METHODS})"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'display_name': 'base', 'language': 'python', 'name': 'python3'}
nb.metadata['language_info'] = {'name': 'python', 'version': '3.10.9'}
nbf.write(nb, 'ANN_HHO_Topology3.ipynb')
print('written')
