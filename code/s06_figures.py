"""s06_figures.py -- figures for the manuscript (plain matplotlib).

Each make_figN() returns a matplotlib Figure built from files in output/ and
data/. Saving is done by the caller at 400 dpi, 7.2 in wide (full page width).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from s00_build_panel import SCHEMES

GREY = '#6B6B6B'
COL = {'BR': '#4D4D4D', 'BR2': '#009E73', 'QR': '#56B4E9', 'QRu': '#0072B2', 'QRu2': '#004B75',
       'LK': '#CC79A7', 'SF': '#D55E00', 'SFb': '#F2A77A', 'EQ': '#E69F00', 'EQb': '#B8860B'}
LAB = {'BR': 'BR', 'BR2': 'BR2', 'QR': 'QR', 'QRu': 'QR±', 'QRu2': 'QR±2',
       'LK': 'LK', 'SF': 'SF', 'SFb': 'SFb', 'EQ': 'EQ', 'EQb': 'EQb'}
PHASES = [(1970, 1997), (1998, 2007), (2008, 2011), (2012, 2021)]


def base_style():
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                         'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'savefig.dpi': 400,
                         'savefig.bbox': 'tight', 'pdf.fonttype': 42,
                         'axes.titlelocation': 'left', 'axes.titleweight': 'normal'})


def _letter(ax, s, dx=-0.16):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=10,
            va='bottom', ha='left')


def _phase_bands(ax):
    for i, (a, b) in enumerate(PHASES):
        if i % 2 == 1:
            ax.axvspan(a - 0.5, b + 0.5, color='#EDEDED', lw=0, zorder=0)


def make_fig1(panel):
    p = panel.copy()
    for k, cols in SCHEMES['K12'].items():
        p[k] = p[cols].sum(axis=1)
    K = list(SCHEMES['K12'])
    g = p.groupby('year')[K + ['N']].sum()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.62,
                            width_ratios=[1, 1.3]))
    ax = axs[0]
    _phase_bands(ax)
    ax.plot(g.index, g.N, color='#222222', lw=1.2, marker='o', ms=1.8)
    ax.set_yscale('log')
    ax.set_yticks([300, 1000, 3000, 10000])
    ax.set_yticklabels(['300', '1k', '3k', '10k'])
    ax.set_xlabel('Year')
    ax.set_ylabel('Attacks with known target (log)')
    ax.set_title(f'Volume varies {g.N.max() / g.N.min():.0f}-fold')
    ax.set_xlim(1969, 2022)
    _letter(ax, 'a')
    ax = axs[1]
    sh = g[K].div(g.N, axis=0).rolling(3, center=True, min_periods=1).mean()
    top = ['PRIV', 'MIL', 'POL', 'GOV', 'BUS']
    cols = ['#000000', '#0072B2', '#009E73', '#CC79A7', '#E69F00']
    txt = ['#000000', '#005A8C', '#007A5A', '#A6527F', '#946300']
    names = {'PRIV': 'Private citizens', 'MIL': 'Military', 'POL': 'Police',
             'GOV': 'Government', 'BUS': 'Business'}
    ys = []
    for k, c in zip(top, cols):
        ax.plot(sh.index, 100 * sh[k], color=c, lw=1.2)
        ys.append(100 * sh[k].iloc[-1])
    rest = 100 * (1 - sh[top].sum(1))
    ax.plot(sh.index, rest, color=GREY, lw=1.0, ls='--')
    labs = [names[k] for k in top] + ['Seven other classes']
    yl = np.array(ys + [rest.iloc[-1]], float)
    order = np.argsort(yl)
    srt = yl[order].copy()
    for i in range(1, len(srt)):
        srt[i] = max(srt[i], srt[i - 1] + 2.8)
    pos = yl.copy()
    pos[order] = srt
    for lab, y, c in zip(labs, pos, txt + [GREY]):
        ax.text(sh.index[-1] + 1, y, lab, color=c, va='center', fontsize=8)
    ax.set_xlim(sh.index[0] - 1, sh.index[-1] + 0.5)
    ax.set_ylim(0, 42)
    ax.set_xlabel('Year')
    ax.set_ylabel('Share of attacks (%, 3-yr mean)')
    ax.set_title('Target shares shift over decades')
    _letter(ax, 'b')
    return fig


def make_fig2(yearly):
    """yearly: output/score_by_year.csv (index year)."""
    y = yearly
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.8))
    ax = axs[0]
    for m in ['SF', 'EQ', 'SFb', 'EQb']:
        ls = '-' if m in ('SF', 'EQ') else ':'
        ax.plot(y.index, y[m], color=COL[m], lw=1.2, ls=ls, marker='o' if ls == '-' else None, ms=2)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylabel('Log score minus BR (nats/attack)')
    ax.set_xlabel('Forecast year')
    ax.set_title('Rational models')
    last = y.index[-1]
    for m, dy in [('SF', 0), ('EQ', 0)]:
        ax.text(last + 1, y[m].iloc[-1] + dy, LAB[m], color=COL[m], va='center', fontsize=8)
    ax.text(last + 1, 0.0, 'SFb, EQb', color='#8A6A00', va='center', fontsize=7.5)
    ax.set_xlim(y.index[0] - 1, last + 9)
    ax.set_ylim(min(y['SF'].min(), y['EQ'].min()) - 0.03, 0.05)
    _letter(ax, 'a', -0.38)
    ax = axs[1]
    for m in ['QRu', 'BR2']:
        ax.plot(y.index, 1000 * y[m], color=COL[m], lw=1.2, marker='o', ms=2)
    ax.plot(y.index, 1000 * y['BR2ref_QRu2'], color=COL['QRu2'], lw=1.0, ls='--')
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylabel('Difference (millinats/attack)')
    ax.set_xlabel('Forecast year')
    ax.set_title('Refinements')
    _letter(ax, 'b', -0.38)
    ax.text(0.02, 0.97, 'QR± − BR', color=COL['QRu'], transform=ax.transAxes, va='top', fontsize=7.5)
    ax.text(0.02, 0.88, 'BR2 − BR', color='#007A5A', transform=ax.transAxes, va='top', fontsize=7.5)
    ax.text(0.02, 0.79, 'QR±2 − BR2', color=COL['QRu2'], transform=ax.transAxes, va='top', fontsize=7.5)
    ax = axs[2]
    Ny = y['attacks']
    for m, key in [('QRu', 'QRu'), ('BR2', 'BR2'), ('QRu2', 'BR2ref_QRu2')]:
        cum = (y[key] * Ny).cumsum() / Ny.cumsum()
        ax.plot(y.index, 1000 * cum, color=COL[m], lw=1.3, ls='--' if m == 'QRu2' else '-')
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylabel('Cumulative (millinats/attack)')
    ax.set_xlabel('Forecast year')
    ax.set_title('Cumulative since 1990')
    _letter(ax, 'c', -0.38)
    for a in axs:
        _phase_bands(a)
        a.set_xlim(1988.5, a.get_xlim()[1])
    return fig


def make_fig3(params, boot, phirho, lkprof):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.55))
    ax = axs[0]
    lo, hi = np.quantile(boot.phi_joint, [0.025, 0.975])
    ax.axhspan(lo, hi, color='#CFE3F2', lw=0)
    ax.plot(params.year, params['QRu_0'], color=COL['QRu'], lw=1.3, marker='o', ms=2)
    ax.plot(params.year, params['QRu2_0'], color=COL['QRu2'], lw=1.1, ls='--')
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylim(min(-0.6, lo - 0.05), 0.15)
    ax.set_xlabel('Forecast year')
    ax.set_ylabel('Elasticity $\\hat\\varphi$')
    ax.set_title('Negative in every year')
    ax.text(0.03, 0.06, 'QR±', color=COL['QRu'], transform=ax.transAxes, fontsize=8)
    ax.text(0.03, 0.82, 'QR±2 (on BR2)', color=COL['QRu2'], transform=ax.transAxes, fontsize=8)
    ax.text(0.97, 0.06, '95% bootstrap,\nfull sample', color='#4A6F8F', transform=ax.transAxes,
            fontsize=7, ha='right')
    _letter(ax, 'a', -0.3)
    ax = axs[1]
    ax.plot(phirho.rho, phirho.phi, color=COL['QRu'], lw=1.3, marker='s', ms=3)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel('Base-rate decay $\\rho$ (held fixed)')
    ax.set_ylabel('Elasticity $\\hat\\varphi$')
    ax.set_title('Sign depends on $\\rho$')
    ax.margins(0.06)
    _letter(ax, 'b', -0.3)
    ax = axs[2]
    ax.plot(lkprof.f2, lkprof.lr_vs_max, color=COL['LK'], lw=1.3, marker='D', ms=3)
    ax.axhline(3.84, color=GREY, lw=0.8, ls='--')
    ax.set_xlabel('Level-2 share $f_2$ (held fixed)')
    ax.set_ylabel('Likelihood-ratio statistic')
    ax.set_title('LK profile likelihood')
    ax.set_yscale('symlog', linthresh=10)
    ax.set_ylim(-0.4, lkprof.lr_vs_max.max() * 1.8)
    ax.set_yticks([0, 3.84, 10, 100, 1000])
    ax.set_yticklabels(['0', '3.84', '10', '100', '1k'])
    _letter(ax, 'c', -0.3)
    return fig


def make_fig4(es):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.4))
    for ax, k, title, let in [(axs[0], 'AIR', 'Aviation share of all attacks', 'a'),
                              (axs[1], 'TRN', 'Ground-transport share of non-aviation', 'b')]:
        e = es.sort_values('year')
        c, s = e[f'coef_norm_{k}'], e[f'se_norm_{k}']
        pre = e.year < 2001
        ax.axhline(0, color=GREY, lw=0.6)
        ax.axvline(2001, color=GREY, lw=0.8, ls='--')
        ax.errorbar(e.year[pre], c[pre], yerr=1.96 * s[pre], fmt='o', ms=3, color='#4D4D4D',
                    ecolor='#9A9A9A', elinewidth=0.8, capsize=0)
        ax.errorbar(e.year[~pre], c[~pre], yerr=1.96 * s[~pre], fmt='s', ms=3, color='#0072B2',
                    ecolor='#7FB2D9', elinewidth=0.8, capsize=0)
        ax.set_xlabel('Year')
        ax.set_ylabel('Coefficient per pp exposure')
        ax.set_title(title)
        ax.margins(x=0.03)
        _letter(ax, let)
    return fig


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


DGP_ORDER = ['BR-urn', 'Stationary', 'Campaign', 'QRu-hat', 'LK-hat', 'QR+0.5', 'SF-hat', 'EQ-hat']
DGP_LAB = {'BR-urn': 'BR-urn', 'Stationary': 'Stationary', 'Campaign': 'Campaign',
           'QRu-hat': 'QR± at $\\hat\\varphi$', 'LK-hat': 'LK fitted', 'QR+0.5': 'QR, $\\varphi$=0.5',
           'SF-hat': 'SF fitted', 'EQ-hat': 'EQ fitted', 'QR+0.1': 'QR, $\\varphi$=0.1',
           'QR+0.2': 'QR, $\\varphi$=0.2', 'QR+0.3': 'QR, $\\varphi$=0.3'}


def make_fig5(R, phi_hat):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.75,
                            width_ratios=[1.25, 1.1, 1.0]))
    ax = axs[0]
    models = ['BR', 'QR', 'QRu', 'LK', 'SF', 'EQ']
    dg = [d for d in DGP_ORDER if d in set(R.dgp)]
    M = np.array([[100 * (R[R.dgp == d].winner == m).mean()
                   if (m != 'LK' or d == 'LK-hat') else np.nan for m in models] for d in dg])
    im = ax.imshow(np.nan_to_num(M, nan=0.0), cmap='Greys', vmin=0, vmax=100, aspect='auto')
    for i in range(len(dg)):
        for j in range(len(models)):
            v = M[i, j]
            ax.text(j, i, '–' if np.isnan(v) else f'{v:.0f}', ha='center', va='center',
                    fontsize=6.5, color='white' if (not np.isnan(v) and v > 55) else 'black')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LAB[m] for m in models], rotation=45, ha='right')
    ax.set_yticks(range(len(dg)))
    ax.set_yticklabels([DGP_LAB[d] for d in dg])
    ax.set_title('Panels won (%)')
    ax.spines[['left', 'bottom']].set_visible(False)
    ax.tick_params(length=0)
    _letter(ax, 'a', -0.75)
    ax = axs[1]
    rng = np.random.default_rng(0)
    truth = {'QRu-hat': phi_hat, 'QR+0.5': 0.5}
    for i, d in enumerate(dg):
        v = R[R.dgp == d].phi_QRu.values
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=3, color='#9A9A9A', alpha=0.5, lw=0)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color='#000000', lw=1.5)
        if d in truth:
            ax.plot(truth[d], i, marker='^', color='#D55E00', ms=5)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_yticks(range(len(dg)))
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel('$\\hat\\varphi$ of QR±')
    ax.set_title('Estimated elasticity')
    ax.set_xlim(-1.0, 1.0)
    _letter(ax, 'b', -0.2)
    ax = axs[2]
    pw = [('BR-urn', 0.0), ('QR+0.1', 0.1), ('QR+0.2', 0.2), ('QR+0.3', 0.3), ('QR+0.5', 0.5)]
    for col, key, mk in [('#56B4E9', 'rej_QR', 'o'), ('#0072B2', 'rej_QRu', 's')]:
        xs, ys, lo, hi = [], [], [], []
        for d, phi in pw:
            r = R[R.dgp == d]
            if len(r) == 0:
                continue
            k = int(r[key].sum())
            n = len(r)
            a, b = wilson(k, n)
            xs.append(phi)
            ys.append(100 * k / n)
            lo.append(100 * a)
            hi.append(100 * b)
        xs, ys = np.array(xs), np.array(ys)
        ax.errorbar(xs + (0.008 if key == 'rej_QRu' else -0.008), ys,
                    yerr=[np.maximum(0, ys - np.array(lo)), np.maximum(0, np.array(hi) - ys)], fmt=mk + '-', ms=3.5, color=col,
                    ecolor=col, elinewidth=0.8, lw=1.0, capsize=0)
    ax.axhline(2.5, color=GREY, lw=0.8, ls='--')
    ax.set_xlabel('True displacement $\\varphi$')
    ax.set_ylabel('Beats BR significantly (%)')
    ax.set_title('Detection rate')
    ax.set_ylim(-3, 103)
    ax.text(0.33, 40, 'QR', color='#2E86C1', fontsize=8)
    ax.text(0.33, 28, 'QR±', color='#0072B2', fontsize=8)
    _letter(ax, 'c', -0.35)
    return fig


def write_figures(panel, output='output', figures='figures'):
    """Draw the five manuscript figures from the panel and saved analysis outputs."""
    output = Path(output)
    figures = Path(figures)
    figures.mkdir(parents=True, exist_ok=True)
    base_style()
    insample = pd.read_csv(output / 'table_insample.csv', index_col=0)
    jobs = (
        ('fig1_data_overview.png', make_fig1, (panel,)),
        ('fig2_oos_scores.png', make_fig2, (pd.read_csv(output / 'score_by_year.csv', index_col=0),)),
        ('fig3_elasticity.png', make_fig3, tuple(pd.read_csv(output / name) for name in
            ('params_main.csv', 'phi_boot.csv', 'phi_vs_rho.csv', 'lk_profile.csv'))),
        ('fig4_recovery.png', make_fig5, (pd.read_csv(output / 'mc_reps.csv'),
                                        float(insample.loc['QRu', 'theta0']))),
        ('fig5_displacement.png', make_fig4, (pd.read_csv(output / 'disp_event.csv'),)),
    )
    for name, draw, inputs in jobs:
        figure = draw(*inputs)
        figure.savefig(figures / name)
        plt.close(figure)


if __name__ == '__main__':
    plt.switch_backend('Agg')
    write_figures(pd.read_csv('data/panel_country_year_target.csv'))
