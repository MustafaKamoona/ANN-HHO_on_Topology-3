"""Validation, tables and figures for the ANN-HHO / HHO / PSO comparison on Topology-3."""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import ann_hho_topo3 as m

METHODS = ['PSO', 'HHO', 'ANN-HHO']
LABEL   = {'PSO': 'PSO', 'HHO': 'HHO', 'ANN-HHO': 'ANN–HHO', 'Uncoord.': 'No coordination'}
COLOR   = {'HHO': '#1f77b4', 'PSO': '#d62728', 'ANN-HHO': '#2ca02c', 'Uncoord.': '#7f7f7f'}
MARKER  = {'HHO': 'o', 'PSO': 's', 'ANN-HHO': '^'}
SCEN    = list(m.SCENARIOS)                       # Scenario-1 ... Scenario-4
RES, FIG = m.RESULTS_DIR, m.FIG_DIR

# same look as the figures of the digital-twin study (matplotlib default font, dotted grid)
STYLE = {'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 12,
         'legend.fontsize': 10, 'xtick.labelsize': 12, 'ytick.labelsize': 12}


def load_trials():
    return {a: json.load(open(os.path.join(RES, f'trials_{a}.json'))) for a in METHODS}

def stored_reference():
    """Stored HHO/PSO runs of the published digital-twin study (read-only reference copy)."""
    d = json.load(open(os.path.join(m.HERE, 'reference', 'trials_pop2_iter20.json')))
    return {a: [r for r in d if r['algo'] == a] for a in ('HHO', 'PSO')}

def x_from_params(p):
    """Optimised-parameter json of the DT study -> 16-element setpoint vector (pu)."""
    return np.array([v for vsc in m.vscs for v in
                     (3*p[f'p_vsc_a_ref_{vsc["name"]}']/vsc['S_max'],
                      3*p[f'q_vsc_a_{vsc["name"]}']/vsc['S_max'])])

def feasible(r):
    return r['max_voltage_violation'] == 0 and r['max_current_violation'] == 0


def run_validation(trials, force=False):
    """Every final setpoint (10 per method), the Base Case (key 'Uncoord.': default
    setpoints, Q = 0, droop active) and the published digital-twin setpoints
    (keys 'Ch3-HHO', 'Ch3-PSO'), evaluated over 24 h in the four scenarios.
    Cached in results/."""
    f = os.path.join(RES, 'validation.json')
    if os.path.exists(f) and not force:
        return json.load(open(f))
    out = {'Uncoord.': {}, 'Ch3-HHO': {}, 'Ch3-PSO': {}}
    ch3 = {k: x_from_params(json.load(open(os.path.join(m.HERE, 'reference',
           f'optimized_params_{k[-3:]}_phase_current.json')))) for k in ('Ch3-HHO', 'Ch3-PSO')}
    for s, case in m.SCENARIOS.items():
        out['Uncoord.'][s] = m.validate(m.X_UNCOORD, case)
        for k in ch3:
            out[k][s] = m.validate(ch3[k], case)
    for a in METHODS:
        out[a] = [{s: m.validate(np.array(r['x_best']), case) for s, case in m.SCENARIOS.items()}
                  for r in trials[a]]
    json.dump(out, open(f, 'w'), indent=1)
    return out


# ── tables ──────────────────────────────────────────────────────────────────
def table_design(trials, ref=None):
    """Design-scenario (Scenario-4) optimisation statistics over the 10 seeded runs."""
    rows = []
    for a in METHODS:
        T = trials[a]
        P = np.array([r['final_power_kw'] for r in T])
        fe = np.array([feasible(r) for r in T])
        rows.append({'Method': LABEL[a],
                     'Mean P (kW)': P.mean(), 'Std P (kW)': P.std(),
                     'Best P (kW)': P[fe].min() if fe.any() else np.nan,
                     'Mean P feasible (kW)': P[fe].mean() if fe.any() else np.nan,
                     'Feasible runs': f'{fe.sum()}/{len(T)}',
                     'Iter. to feasibility (mean)': np.mean([r['converged_iter'] for r in T if feasible(r)]) if fe.any() else np.nan,
                     'Evaluations (mean)': np.mean([r['n_evals'] for r in T]),
                     'Time (min, mean)': np.mean([r['elapsed_sec'] for r in T])/60})
    if ref:
        for a, T in ref.items():
            P = np.array([r['final_power_kw'] for r in T])
            fe = np.array([feasible(r) for r in T])
            rows.append({'Method': f'{a} (Ch3 stored, unseeded)',
                         'Mean P (kW)': P.mean(), 'Std P (kW)': P.std(),
                         'Best P (kW)': P[fe].min(), 'Mean P feasible (kW)': P[fe].mean(),
                         'Feasible runs': f'{fe.sum()}/{len(T)}',
                         'Iter. to feasibility (mean)': np.mean([r['converged_iter'] for r in T if feasible(r)]),
                         'Evaluations (mean)': np.nan,
                         'Time (min, mean)': np.mean([r['elapsed_sec'] for r in T])/60})
    return pd.DataFrame(rows).set_index('Method')

def table1(val):
    """Table 1: 24-h average imported power at MV0 (kW) per scenario, mean +- std
    over the ten final setpoints of each method, with the number of feasible ones."""
    rows = {}
    rows['No coordination'] = {s: f"{val['Uncoord.'][s]['avg_p_kw']:.2f}"
                               + ('' if val['Uncoord.'][s]['feasible'] else ' †') for s in SCEN}
    for a in METHODS:
        row = {}
        for s in SCEN:
            P = np.array([v[s]['avg_p_kw'] for v in val[a]])
            nf = sum(v[s]['feasible'] for v in val[a])
            row[s] = f'{P.mean():.2f} ± {P.std():.2f} ({nf}/{len(P)})'
        rows[LABEL[a]] = row
    return pd.DataFrame(rows).T

def table2(trials, val):
    """Table 2: Method / objective performance / voltage violation / current
    violation / feasible cases (10 setpoints x 4 scenarios = 40 cases)."""
    rows = []
    for a in METHODS:
        P = np.array([r['final_power_kw'] for r in trials[a]])
        V = [v[s]['v_viol_V'] for v in val[a] for s in SCEN]
        I = [v[s]['i_viol_A'] for v in val[a] for s in SCEN]
        nf = sum(v[s]['feasible'] for v in val[a] for s in SCEN)
        rows.append({'Method': LABEL[a],
                     'Objective P_MV0, Scen.-4 (kW)': f'{P.mean():.2f} ± {P.std():.2f}',
                     'Max voltage violation (V)': f'{max(V):.2f}',
                     'Max current violation (A)': f'{max(I):.2f}',
                     'Feasible cases': f'{nf}/{len(V)}',
                     'DT evaluations / run': f"{np.mean([r['n_evals'] for r in trials[a]]):.0f}",
                     'Time / run (min)': f"{np.mean([r['elapsed_sec'] for r in trials[a]])/60:.1f}"})
    return pd.DataFrame(rows).set_index('Method')


# ── figures ─────────────────────────────────────────────────────────────────
def _save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '.png'), bbox_inches='tight', dpi=400)

def figure1(val, name='Fig1_ANNHHO_scenarios'):
    """(a) daily imported-energy reduction vs. no coordination, (b) worst current
    violation; mean over the ten setpoints, bars = min-max."""
    plt.rcParams.update(STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(wspace=0.28)
    x = np.arange(len(SCEN)); w = 0.26
    for k, a in enumerate(METHODS):
        dE = np.array([[val['Uncoord.'][s]['energy_kwh'] - v[s]['energy_kwh'] for s in SCEN]
                       for v in val[a]])
        mu = dE.mean(0)
        ax1.bar(x + (k-1)*w, mu, w, color=COLOR[a], alpha=0.85, label=LABEL[a],
                yerr=[mu - dE.min(0), dE.max(0) - mu], capsize=3,
                error_kw={'elinewidth': 1, 'ecolor': 'k'})
        Iv = np.array([[v[s]['i_viol_A'] for s in SCEN] for v in val[a]])
        ax2.bar(x + (k-1)*w, Iv.mean(0), w, color=COLOR[a], alpha=0.85, label=LABEL[a],
                yerr=[Iv.mean(0) - Iv.min(0), Iv.max(0) - Iv.mean(0)], capsize=3,
                error_kw={'elinewidth': 1, 'ecolor': 'k'})
    for ax in (ax1, ax2):
        ax.set_xticks(x); ax.set_xticklabels([s.replace('Scenario-', 'Scen. ') for s in SCEN])
        ax.grid(True, axis='y', linestyle=':', linewidth=1.0, alpha=0.9)
    ax1.set_ylabel('Imported Energy Reduction (kWh/day)')
    ax1.set_title('Energy Reduction vs. No Coordination', pad=10)
    ax2.set_ylabel('Max. Current Violation (A)')
    ax2.set_title('Worst Phase-Current Violation', pad=10)
    unc = [val['Uncoord.'][s]['i_viol_A'] for s in SCEN]
    ax2.plot(x, unc, 'D--', color=COLOR['Uncoord.'], linewidth=1.5, markersize=6,
             label=LABEL['Uncoord.'])
    ax1.set_ylim(top=175)
    ax1.legend(loc='upper center', ncol=3, framealpha=0.9)
    ax2.set_ylim(0, 85)
    ax2.legend(loc='upper center', ncol=2, framealpha=0.9)
    _save(fig, name)
    return fig

def figure2(trials, name='Fig2_ANNHHO_convergence'):
    """(a) best imported power of every run vs. iteration (feasible part solid),
    (b) share of runs whose best solution satisfies all constraints."""
    plt.rcParams.update(STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(wspace=0.28)
    it = np.arange(1, m.ITERS + 1)
    for a in METHODS:
        P = np.array([r['iter_power_kw'] for r in trials[a]])
        F = np.array([[v == 0 and c == 0 for v, c in zip(r['iter_vviol'], r['iter_cviol'])]
                      for r in trials[a]])
        Pf = np.where(F, P, np.nan)
        with np.errstate(all='ignore'):
            med = np.nanmedian(Pf, axis=0)
        ax1.plot(it, med, color=COLOR[a], marker=MARKER[a], linewidth=1.8,
                 markersize=5, label=f'{LABEL[a]} median')
        ax1.fill_between(it, np.nanmin(Pf, 0), np.nanmax(Pf, 0), color=COLOR[a], alpha=0.12)
        ax2.plot(it, 100*F.mean(0), color=COLOR[a], marker=MARKER[a], linewidth=1.8,
                 markersize=5, label=LABEL[a])
    ax1.set_xlabel('Iteration'); ax1.set_ylabel('Average Power at MV0 (kW)')
    ax1.set_title('Best Feasible Power (median, min–max band)', pad=10)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    ax2.set_xlabel('Iteration'); ax2.set_ylabel('Runs with Feasible Best (%)')
    ax2.set_title('Constraint Satisfaction During the Search', pad=10)
    ax2.set_ylim(-5, 105)
    for ax in (ax1, ax2):
        ax.set_xticks([1, 5, 10, 15, 20]); ax.grid(True, linestyle=':', linewidth=1.0, alpha=0.9)
        ax.legend(loc='best', framealpha=0.9)
    _save(fig, name)
    return fig


# ── voltage, current, and active-power indicators (results/profiles.json) ──
BASE_LABEL = 'Base Case'

def load_profiles():
    """Base Case and final setpoints re-evaluated with voltage and feeder-loading
    indicators (profiles.py); imported power identical to validation.json."""
    return json.load(open(os.path.join(RES, 'profiles.json')))

def table_power(prof):
    """24-h average imported power of the Base Case and reduction
    dP = P_base - P_opt (kW and %), mean +- std over the ten final setpoints."""
    rows = {}
    for s in SCEN:
        pb = prof['Base'][s]['avg_p_kw']
        row = {'P_base (kW)': f'{pb:.2f}'}
        for a in METHODS:
            dp = np.array([pb - v[s]['avg_p_kw'] for v in prof[a]])
            row[LABEL[a]] = f'{dp.mean():.2f} ± {dp.std():.2f} ({100*dp.mean()/pb:.2f}%)'
        rows[s] = row
    return pd.DataFrame(rows).T

def table_vi(prof, val):
    """Minimum/maximum monitored bus voltage (pu), mean |V-1| (pu), maximum feeder
    phase-current loading (% of limit), and feasible setpoints per scenario."""
    rows = []
    for s in SCEN:
        b = prof['Base'][s]
        rows.append({'Scenario': s, 'Case': BASE_LABEL,
                     'V_min (pu)': f"{b['v_min_pu']:.3f}", 'V_max (pu)': f"{b['v_max_pu']:.3f}",
                     'mean |V-1| (pu)': f"{b['v_mean_absdev_pu']:.4f}",
                     'Max loading (%)': f"{b['max_loading_pct']:.1f}",
                     'Feasible': 'no' if not val['Uncoord.'][s]['feasible'] else 'yes'})
        for a in METHODS:
            g = lambda key: np.array([v[s][key] for v in prof[a]])
            nf = sum(v[s]['feasible'] for v in val[a])
            rows.append({'Scenario': s, 'Case': LABEL[a],
                         'V_min (pu)': f"{g('v_min_pu').mean():.3f}", 'V_max (pu)': f"{g('v_max_pu').mean():.3f}",
                         'mean |V-1| (pu)': f"{g('v_mean_absdev_pu').mean():.4f}",
                         'Max loading (%)': f"{g('max_loading_pct').mean():.1f} [{g('max_loading_pct').min():.1f}-{g('max_loading_pct').max():.1f}]",
                         'Feasible': f'{nf}/10'})
    return pd.DataFrame(rows).set_index(['Scenario', 'Case'])

def figure3(prof, name='Fig3_ANNHHO_voltage_current_power'):
    """(a) monitored bus-voltage range, (b) maximum feeder phase-current loading,
    (c) active-power reduction relative to the Base Case; bars = mean over the ten
    final setpoints, error bars = min-max."""
    plt.rcParams.update(STYLE)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(wspace=0.32)
    x = np.arange(len(SCEN)); w = 0.2
    cases = ['Base'] + METHODS
    col = {'Base': COLOR['Uncoord.'], **COLOR}
    lab = {'Base': BASE_LABEL, **LABEL}
    for k, c in enumerate(cases):
        off = (k - 1.5)*w
        get = (lambda key: np.array([[prof['Base'][s][key]] for s in SCEN])) if c == 'Base' else \
              (lambda key, c=c: np.array([[v[s][key] for v in prof[c]] for s in SCEN]))
        lo, hi = get('v_min_pu').mean(1), get('v_max_pu').mean(1)
        ax1.bar(x + off, hi - lo, w, bottom=lo, color=col[c], alpha=0.85, label=lab[c])
        L = get('max_loading_pct')
        ax2.bar(x + off, L.mean(1), w, color=col[c], alpha=0.85, label=lab[c],
                yerr=[L.mean(1) - L.min(1), L.max(1) - L.mean(1)] if c != 'Base' else None,
                capsize=3, error_kw={'elinewidth': 1, 'ecolor': 'k'})
        if c != 'Base':
            pb = np.array([prof['Base'][s]['avg_p_kw'] for s in SCEN])[:, None]
            dp = 100*(pb - get('avg_p_kw'))/pb
            ax3.bar(x + (k - 2)*w*1.3, dp.mean(1), w*1.3, color=col[c], alpha=0.85, label=lab[c],
                    yerr=[dp.mean(1) - dp.min(1), dp.max(1) - dp.mean(1)], capsize=3,
                    error_kw={'elinewidth': 1, 'ecolor': 'k'})
    for v in (0.95, 1.05):
        ax1.axhline(v, color='r', linestyle='--', linewidth=1.3)
    ax1.set_ylim(0.93, 1.085); ax1.set_ylabel('Monitored Bus Voltage (pu)')
    ax1.set_title('Voltage Range (min–max over 24 h)', pad=10)
    ax2.axhline(100, color='r', linestyle='--', linewidth=1.3)
    ax2.set_ylim(0, 150); ax2.set_ylabel('Max. Feeder Phase Current (% of limit)')
    ax2.set_title('Feeder Current Loading', pad=10)
    ax3.set_ylim(0, 2.05); ax3.set_ylabel('Active Power Reduction (%)')
    ax3.set_title('Imported Power Reduction vs. Base Case', pad=10)
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(x); ax.set_xticklabels([s.replace('Scenario-', 'Scen. ') for s in SCEN])
        ax.grid(True, axis='y', linestyle=':', linewidth=1.0, alpha=0.9)
    ax1.legend(loc='upper center', ncol=2, framealpha=0.9, fontsize=9)
    ax2.legend(loc='upper center', ncol=2, framealpha=0.9, fontsize=9)
    ax3.legend(loc='upper center', ncol=3, framealpha=0.9, fontsize=9)
    _save(fig, name)
    return fig
