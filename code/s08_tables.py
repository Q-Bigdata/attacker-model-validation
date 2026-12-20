"""s08_tables.py -- write the LaTeX table bodies paper/tab_*.tex from output/."""
import re
import numpy as np
import pandas as pd
from s00_build_panel import SCHEMES, SOURCE_TYPES, CLASS_LABELS
from s06_figures import wilson

LAB = {'BR': 'BR', 'BR2': 'BR2', 'QR': 'QR', 'QRu': 'QR$_\\pm$', 'QRu2': 'QR$_\\pm$2',
       'LK': 'LK', 'SF': 'SF', 'SFb': 'SFb', 'EQ': 'EQ', 'EQb': 'EQb'}


def m(x, d=4, sign=True, keep_neg_zero=False):
    if pd.isna(x):
        return '---'
    if round(x, d) == 0:
        if keep_neg_zero and sign and x < -1e-12:
            return f'$-$0.{"0" * d}' if d > 0 else '$-$0'
        x = 0.0
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return s.replace('-', '$-$')


def clean_variant_label(lab):
    lab = re.sub(r'^Ten classes\b.*', 'Ten-class scheme', lab)
    lab = re.sub(r'(\d{4})-(\d{4})', r'\1--\2', lab)
    return lab.replace('>=', '$\\geq$')


def pf(p):
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


def tab_oos(o, paper):
    sc = pd.read_csv(f'{o}/table_scores.csv', index_col=0)
    pt = pd.read_csv(f'{o}/table_pairwise.csv')
    rows = [f'BR & {m(sc.loc["BR", "per_attack"], 4, False)} & \\multicolumn{{5}}{{c}}{{reference}} \\\\']
    order = [('QR', 'BR'), ('QRu', 'BR'), ('LK', 'BR'), ('BR2', 'BR'), ('QRu2', 'BR2'),
             ('QRu', 'BR2'), ('SF', 'BR'), ('EQ', 'BR'), ('SFb', 'BR'), ('EQb', 'BR')]
    for a, b in order:
        r = pt[(pt.a == a) & (pt.b == b)].iloc[0]
        name = LAB[a] + ('' if b == 'BR' else f' vs {LAB[b]}')
        if a == 'SFb':
            rows.append('\\addlinespace\\multicolumn{7}{@{}l}{\\emph{Base-rate-weighted variants}}\\\\')
        p = r.p_attack_holm if r.family else r.p_attack
        gw = f'{m(r.t_gw, 2, False)} ({pf(r.p_gw_holm)})' if r.family else '---'
        rows.append(f'{name} & {m(sc.loc[a, "per_attack"], 4, False)} & '
                    f'{m(r.d_attack)} [{m(r.lo_attack)}, {m(r.hi_attack)}] & {pf(p)} & '
                    f'{m(r.d_cy, 3)} [{m(r.lo_cy, 3)}, {m(r.hi_cy, 3)}] & {gw} & '
                    f'{int(r.years_better)} \\\\')
    open(f'{paper}/tab_oos.tex', 'w').write('\n'.join(rows) + '\n')


ROB_COLS = [('QRu', 'BR'), ('BR2', 'BR'), ('QRu2', 'BR2'), ('SF', 'BR'), ('EQ', 'BR')]


def tab_robust(o, paper):
    s = pd.read_csv(f'{o}/table_subsets.csv')
    v = pd.read_csv(f'{o}/table_variants.csv')
    rows = ['\\multicolumn{8}{@{}l}{\\emph{Sub-samples of the main forecasts}}\\\\']
    for _, r in s.iterrows():
        lab = clean_variant_label(r.variant).replace('five largest countries', 'five largest countries$^a$')
        rows.append(f'{lab} & ' + ' & '.join(m(r[f"{a}-{b}"]) for a, b in ROB_COLS) +
                    f' & {int(r.country_years):,} & {int(r.attacks):,} \\\\')
    rows.append('\\addlinespace\\multicolumn{8}{@{}l}{\\emph{Re-estimated competitions}}\\\\')
    for _, r in v.iterrows():
        lab = clean_variant_label(r.variant)
        rows.append(f'{lab} & ' + ' & '.join(m(r[f"{a}-{b}"]) for a, b in ROB_COLS) +
                    f' & {int(r.country_years):,} & {int(r.attacks):,} \\\\')
    open(f'{paper}/tab_robust.tex', 'w').write('\n'.join(rows) + '\n')
    # EC: intervals
    rows = []
    for df in (s, v):
        for _, r in df.iterrows():
            lab = clean_variant_label(r.variant)
            cells = [f'{m(r[f"{a}-{b}"])} [{m(r[f"{a}-{b}_lo"], keep_neg_zero=True)}, {m(r[f"{a}-{b}_hi"], keep_neg_zero=True)}]'
                     for a, b in [('QRu', 'BR'), ('BR2', 'BR'), ('QRu2', 'BR2')]]
            rows.append(f'{lab} & ' + ' & '.join(cells) + ' \\\\')
    open(f'{paper}/tab_robust_ci.tex', 'w').write('\n'.join(rows) + '\n')
    # Main text compact robustness summary (Table 5)
    pt = pd.read_csv(f'{o}/table_pairwise.csv')
    s_by = {clean_variant_label(r.variant): r for _, r in s.iterrows()}
    v_by = {clean_variant_label(r.variant): r for _, r in v.iterrows()}
    base = s_by['All forecast years']
    mrows = [
        'All forecast years (baseline) & '
        + ' & '.join(m(base[f"{a}-{b}"]) for a, b in ROB_COLS)
        + f' & {int(base.country_years):,} & {int(base.attacks):,} \\\\',
        '\\addlinespace\\multicolumn{8}{@{}l}{\\emph{Sample and collection-regime checks}}\\\\',
    ]
    for key in ('Years 1998--2007', 'Years 2012--2021', 'Excluding 2012--2014',
                'Excluding five largest countries'):
        r = s_by[key]
        lab = key.replace('five largest countries', 'five largest countries$^a$')
        mrows.append(f'{lab} & ' + ' & '.join(m(r[f"{a}-{b}"]) for a, b in ROB_COLS)
                     + f' & {int(r.country_years):,} & {int(r.attacks):,} \\\\')
    mrows.append('\\addlinespace\\multicolumn{8}{@{}l}{\\emph{Specification, taxonomy, and scoring-rule checks}}\\\\')
    for key in ('All 21 source types', 'Two-step estimator', 'Rolling 15-year window'):
        r = v_by[key]
        mrows.append(f'{key} & ' + ' & '.join(m(r[f"{a}-{b}"]) for a, b in ROB_COLS)
                     + f' & {int(r.country_years):,} & {int(r.attacks):,} \\\\')
    brier_cells = []
    for a, b in ROB_COLS:
        r = pt[(pt.a == a) & (pt.b == b)].iloc[0]
        brier_cells.append(m(1000 * r.brier_d_attack, 2))
    mrows.append('Quadratic (Brier) score ($\\times 10^3$)$^b$ & ' + ' & '.join(brier_cells)
                 + f' & {int(base.country_years):,} & {int(base.attacks):,} \\\\')
    open(f'{paper}/tab_robust_main.tex', 'w').write('\n'.join(mrows) + '\n')


DISP_ROWS = [
    ('main', 'AIR/all', 'EP', 'Exposure 1970--1989', 'Aviation / all attacks'),
    ('main', 'TRN/nonAIR', 'EP', '', 'Ground transport / non-aviation'),
    ('main', 'MAR/nonAIR', 'EP', '', 'Maritime / non-aviation'),
    ('main', 'nonAIR count', 'EP', '', 'Non-aviation attacks (count)'),
    ('main', 'AIR/all', 'HP', 'Top-quartile exposure $\\times$ post', 'Aviation / all attacks'),
    ('expo1980', 'AIR/all', 'EP', 'Exposure 1980--1989', 'Aviation / all attacks'),
    ('region-year FE', 'AIR/all', 'EP', 'Region-by-year fixed effects', 'Aviation / all attacks'),
    ('short post 2002-2004', 'AIR/all', 'EP', 'Post period 2002--2004', 'Aviation / all attacks'),
    ('short post 2002-2004', 'TRN/nonAIR', 'EP', '', 'Ground transport / non-aviation'),
    ('placebo break 1996', 'AIR/all', 'EP', 'Placebo: 1990--2000, break 1996', 'Aviation / all attacks'),
    ('expo1985_2000 (original, overlapping)', 'AIR/all', 'EP', 'Exposure 1985--2000 (overlapping)', 'Aviation / all attacks'),
    ('expo1985_2000 (original, overlapping)', 'TRN/nonAIR', 'EP', '', 'Ground transport / non-aviation'),
]


def tab_disp(o, paper):
    d = pd.read_csv(f'{o}/disp_main.csv')
    rows = []
    for des, out, reg, lab, olab in DISP_ROWS:
        r = d[(d.design == des) & (d.outcome == out) & (d.regressor == reg)].iloc[0]
        if lab and rows:
            rows.append('\\addlinespace')
        rows.append(f'{lab} & {olab} & {m(r.coef, 3)} & ({r.se:.3f}) & {pf(r.p)} & '
                    f'{int(r.n_obs):,} & {int(r.n_countries)} \\\\')
    open(f'{paper}/tab_disp.tex', 'w').write('\n'.join(rows) + '\n')
    # EC: every class
    rows = []
    names = {k: CLASS_LABELS[k] for k in CLASS_LABELS}
    for k in ['PRIV', 'MIL', 'POL', 'GOV', 'BUS', 'TRN', 'MAR', 'INF', 'REL', 'ARM', 'OTH']:
        r = d[(d.design == 'main') & (d.outcome == f'{k}/nonAIR') & (d.regressor == 'EP')].iloc[0]
        rows.append(f'{names[k]} & {m(r.coef, 3)} & ({r.se:.3f}) & {pf(r.p)} & '
                    f'{int(r.n_obs):,} & {int(r.n_countries)} \\\\')
    open(f'{paper}/tab_disp_classes.tex', 'w').write('\n'.join(rows) + '\n')


MC_ORDER = ['BR-urn', 'Stationary', 'Campaign', 'QRu-hat', 'LK-hat', 'QR+0.1', 'QR+0.2',
            'QR+0.3', 'QR+0.5', 'SF-hat', 'EQ-hat']
MC_MAIN_ORDER = ['BR-urn', 'Campaign', 'QR+0.2', 'LK-hat', 'SF-hat', 'EQ-hat']
MC_LAB = {'BR-urn': 'BR-urn (adaptive base rate)', 'Stationary': 'Stationary shares',
          'Campaign': 'Campaigns, overdispersed', 'QRu-hat': 'QR$_\\pm$ at $\\hat\\varphi$',
          'LK-hat': 'LK at estimates', 'QR+0.1': 'QR, $\\varphi=0.1$', 'QR+0.2': 'QR, $\\varphi=0.2$',
          'QR+0.3': 'QR, $\\varphi=0.3$', 'QR+0.5': 'QR, $\\varphi=0.5$', 'SF-hat': 'SF at estimates',
          'EQ-hat': 'EQ at estimates'}


def _mc_rows(R, order, spaces):
    rows = []
    for d in order:
        g = R[R.dgp == d]
        if len(g) == 0:
            continue
        power = d in ('QR+0.1', 'QR+0.2', 'QR+0.3')
        win = []
        for mm in ['BR', 'QR', 'QRu', 'LK', 'SF', 'EQ']:
            if (power and mm not in ('BR', 'QR', 'QRu')) or (mm == 'LK' and d != 'LK-hat'):
                win.append('---')
            else:
                win.append(f'{100 * (g.winner == mm).mean():.0f}')
        lo, hi = np.quantile(g.phi_QRu, [0.025, 0.975])
        rows.append(f'{MC_LAB[d]} & {len(g)} & ' + ' & '.join(win) +
                    f' & {100 * g.rej_QRu.mean():.0f} [{100 * g.rej_QR.mean():.0f}] & '
                    f'{m(g.phi_QRu.median(), 3)} [{m(lo, 3)}, {m(hi, 3)}] \\\\')
        if d in spaces:
            rows.append('\\addlinespace')
    return rows


def tab_mc(o, paper):
    R = pd.read_csv(f'{o}/mc_reps.csv')
    rows = _mc_rows(R, MC_ORDER, ('Campaign', 'LK-hat', 'QR+0.5'))
    open(f'{paper}/tab_mc.tex', 'w').write('\n'.join(rows) + '\n')
    mrows = _mc_rows(R, MC_MAIN_ORDER, ('Campaign',))
    open(f'{paper}/tab_mc_main.tex', 'w').write('\n'.join(mrows) + '\n')
    # EC: Wilson intervals for the true model's share and the rejection rates; refit check
    truth = {'BR-urn': 'BR', 'Stationary': 'BR', 'Campaign': 'BR', 'QRu-hat': 'QRu', 'LK-hat': 'LK',
             'QR+0.1': 'QR', 'QR+0.2': 'QR', 'QR+0.3': 'QR', 'QR+0.5': 'QR', 'SF-hat': 'SF', 'EQ-hat': 'EQ'}
    rows = []
    for d in MC_ORDER:
        g = R[R.dgp == d]
        if len(g) == 0:
            continue
        n = len(g)
        t = truth[d]
        k = int((g.winner == t).sum())
        a, b = wilson(k, n)
        kr = int(g.rej_QRu.sum())
        ar, br_ = wilson(kr, n)
        kq = int(g.rej_QR.sum())
        aq, bq = wilson(kq, n)
        rows.append(f'{MC_LAB[d]} & {n} & {LAB[t] if t != "BR" else "BR"} & {100 * k / n:.0f} [{100 * a:.0f}, {100 * b:.0f}] & '
                    f'{100 * kr / n:.1f} [{100 * ar:.1f}, {100 * br_:.1f}] & '
                    f'{100 * kq / n:.1f} [{100 * aq:.1f}, {100 * bq:.1f}] & '
                    f'{m(g.phi_QRu_2s.median(), 3)} \\\\')
    open(f'{paper}/tab_mc_ec.tex', 'w').write('\n'.join(rows) + '\n')
    try:
        A = pd.read_csv(f'{o}/mc_refit_annual_final.csv')
        rows = []
        for d in ['BR-urn', 'QRu-hat']:
            a = A[A.dgp == d]
            f5 = R[(R.dgp == d) & (R.seed.isin(a.seed))]
            for lab, g in [('annual refits', a), ('every five years', f5)]:
                rows.append(f'{MC_LAB[d]} & {lab} & {len(g)} & '
                            f'{100 * (g.winner == truth[d]).mean():.0f} & '
                            f'{m(1000 * (g.score_QRu - g.score_BR).mean(), 3)} & '
                            f'{100 * g.rej_QRu.mean():.0f} \\\\')
        open(f'{paper}/tab_mc_refit.tex', 'w').write('\n'.join(rows) + '\n')
    except FileNotFoundError:
        pass


def tab_insample(o, paper):
    t = pd.read_csv(f'{o}/table_insample.csv', index_col=0)
    rows = []
    for mm in ['BR', 'BR2', 'QR', 'QRu', 'QRu2', 'LK', 'SF', 'SFb', 'EQ', 'EQb']:
        r = t.loc[mm]
        if mm in ('QR', 'QRu', 'QRu2'):
            est = f'$\\varphi={r.theta0:.3f}$'
        elif mm == 'LK':
            est = f'$\\varphi={r.theta0:.3f}$, $f=({r.theta1:.3f},{r.theta2:.3f},{r.theta3:.3f})$'
        elif mm in ('SF', 'SFb'):
            est = f'$\\varphi_S={r.theta0:.2f}$, $\\varepsilon={r.theta1:.3f}$'
        elif mm in ('EQ', 'EQb'):
            est = f'$\\eta={r.theta0:.4f}$, $\\varepsilon={r.theta1:.3f}$'
        else:
            est = ''
        base = (f'$\\rho={r.rho:.2f}$, $\\alpha={r.alpha:.1f}$' if mm not in ('BR2', 'QRu2') else
                f'$\\rho_1={r.rho:.2f}$, $\\rho_2={r.rho2:.2f}$, $\\omega={r.omega:.2f}$, $\\alpha={r.alpha:.1f}$')
        def fi(x):
            return f'{x:,.0f}'.replace('-', '$-$')
        rows.append(f'{LAB[mm]} & {int(r.k)} & {m(r.score_per_attack, 4, False)} & {fi(r.dAIC)} & {fi(r.dBIC)} & '
                    f'{fi(r.dQAIC)} & {base}{"; " + est if est else ""} \\\\')
    open(f'{paper}/tab_insample.tex', 'w').write('\n'.join(rows) + '\n')
    pr = pd.read_csv(f'{o}/phi_vs_rho.csv')
    rows = [f'{r.rho:.2f} & {r.alpha:.1f} & {m(r.phi, 3)} & {r.ll_QRu - r.ll_BR:,.1f} \\\\' for _, r in pr.iterrows()]
    open(f'{paper}/tab_phirho.tex', 'w').write('\n'.join(rows) + '\n')
    lk = pd.read_csv(f'{o}/lk_profile.csv')
    rows = [f'{r.f2:.1f} & {r.lr_vs_max:,.1f} & {r.phi:.3f} & {r.f0:.3f} & {r.f1:.3f} & {m(-r.effective_slope, 3)} \\\\'
            for _, r in lk.iterrows()]
    open(f'{paper}/tab_lkprofile.tex', 'w').write('\n'.join(rows) + '\n')


def tab_pairwise_ec(o, paper):
    pt = pd.read_csv(f'{o}/table_pairwise.csv')
    rows = []
    for _, r in pt.iterrows():
        name = f'{LAB[r.a]} $-$ {LAB[r.b]}'
        if r.family:
            ps = f'{pf(r.p_attack)} / {pf(r.p_attack_holm)} & {pf(r.p_cy)} / {pf(r.p_cy_holm)} & ' \
                 f'{m(r.t_annual, 2, False)} ({pf(r.p_annual)} / {pf(r.p_annual_holm)}) & {m(r.t_gw, 2, False)} ({pf(r.p_gw)} / {pf(r.p_gw_holm)})'
        else:
            ps = f'{pf(r.p_attack)} & {pf(r.p_cy)} & {m(r.t_annual, 2, False)} ({pf(r.p_annual)}) & ---'
        rows.append(f'{name} & {ps} & {m(1000 * r.brier_d_attack, 2)} [{m(1000 * r.brier_lo, 2)}, {m(1000 * r.brier_hi, 2)}] \\\\')
    open(f'{paper}/tab_pairwise_ec.tex', 'w').write('\n'.join(rows).replace(' / ', '/') + '\n')


def tab_dm_dec(o, paper):
    dm = pd.read_csv(f'{o}/table_dm.csv', index_col=0)
    rows = [f'{LAB[mm]} & {dm.loc[mm, "dm_precision"]:.1f} & {m(dm.loc[mm, "dm_per_cy_minus_BR"], 3)} \\\\'
            for mm in ['BR', 'BR2', 'QR', 'QRu', 'QRu2', 'LK', 'SF', 'SFb', 'EQ', 'EQb']]
    open(f'{paper}/tab_dm.tex', 'w').write('\n'.join(rows) + '\n')
    dec = pd.read_csv(f'{o}/table_decision.csv')
    rows = []
    for mm in ['BR', 'BR2', 'QRu', 'LK', 'SF', 'EQ']:
        cells = []
        for X in (1.0, 3.0):
            r = dec[(dec.X == X) & (dec.model == mm)].iloc[0]
            cells.append(f'{100 * r.loss_per_attack:.2f} & ' + ('---' if mm == 'BR' else
                         f'{m(-100 * r.gain_vs_BR, 2)} [{m(-100 * r.hi, 2)}, {m(-100 * r.lo, 2)}]'))
        rows.append(f'{LAB[mm]} & ' + ' & '.join(cells) + ' \\\\')
    open(f'{paper}/tab_decision.tex', 'w').write('\n'.join(rows) + '\n')


def tab_classes(panel, paper):
    tot = {k: int(panel[cols].sum().sum()) for k, cols in SCHEMES['K12'].items()}
    T = sum(tot.values())
    rows = []
    for k, cols in SCHEMES['K12'].items():
        src = '; '.join(SOURCE_TYPES[c] for c in cols).replace('&', '\\&')
        rows.append(f'{CLASS_LABELS[k]} & {src} & {tot[k]:,} & {100 * tot[k] / T:.2f} \\\\')
    open(f'{paper}/tab_classes.tex', 'w').write('\n'.join(rows) + '\n')


def main(o='output', paper='paper'):
    panel = pd.read_csv('data/panel_country_year_target.csv')
    tab_classes(panel, paper)
    tab_oos(o, paper)
    tab_robust(o, paper)
    tab_disp(o, paper)
    tab_mc(o, paper)
    tab_insample(o, paper)
    tab_pairwise_ec(o, paper)
    tab_dm_dec(o, paper)
