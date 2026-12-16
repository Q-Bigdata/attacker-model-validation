"""s02_inference.py -- scores and tests for the out-of-sample competition.

Three estimands for every comparison of model a with model b:
  per attack        sum of log scores / sum of attacks (attack-weighted)
  per country-year  mean over country-years of the per-attack log score within
                    the country-year (each country-year weighted equally)
  annual            mean over forecast years of the yearly per-attack score
                    (each year weighted equally)
Inference
  country-cluster bootstrap (B = 2000) of the per-attack and per-country-year
      differences, forecasts held fixed (estimation uncertainty is assessed in
      the Monte Carlo study, which reruns the whole protocol);
  Newey-West t-test on the 31 yearly differences (annual estimand), with
      autocovariances computed by calendar lag (1992 and 1994 are two years
      apart) and t(T-1) critical values; reported for the expanding window and
      for the rolling 15-year window, which satisfies the conditions of
      Giacomini and White (2006) for nested models;
  Holm adjustment across a pre-specified family of comparisons.
"""
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from scipy.special import gammaln
from scipy.optimize import minimize_scalar

FAMILY = [('QR', 'BR'), ('QRu', 'BR'), ('LK', 'BR'), ('BR2', 'BR'),
          ('QRu2', 'BR2'), ('QRu', 'BR2'), ('SF', 'BR'), ('EQ', 'BR')]
DIAG = [('SFb', 'BR'), ('EQb', 'BR'), ('EQ', 'EQb'), ('LK', 'QRu')]
PHASES = {'1990-1997': (1990, 1997), '1998-2007': (1998, 2007),
          '2008-2011': (2008, 2011), '2012-2021': (2012, 2021)}
SEED = 20261211


def wide(oos, col='ll'):
    return oos.pivot_table(index=['country', 'year'], columns='model', values=col).join(
        oos[oos.model == 'BR'].set_index(['country', 'year'])['N'])


def scores(W, Wb=None):
    out = {}
    N = W['N']
    yr = W.groupby(level='year')
    for m in [c for c in W.columns if c != 'N']:
        s = dict(per_attack=W[m].sum() / N.sum(), per_cy=(W[m] / N).mean(),
                 annual=(yr[m].sum() / yr['N'].sum()).mean())
        if Wb is not None:
            s['brier_per_attack'] = Wb[m].sum() / N.sum()
        out[m] = s
    return pd.DataFrame(out).T


def nw_t(x, years, L=3):
    """Newey-West t statistic for the mean of x observed at calendar years."""
    x = np.asarray(x, float)
    years = np.asarray(years)
    T = len(x)
    e = x - x.mean()
    g0 = (e * e).sum() / T
    v = g0
    for j in range(1, L + 1):
        gj = 0.0
        for a in range(T):
            for b in range(a + 1, T):
                if years[b] - years[a] == j:
                    gj += e[a] * e[b]
        v += 2 * (1 - j / (L + 1)) * gj / T
    if v <= 0 or np.allclose(x, 0, atol=1e-12):
        return 0.0, 1.0                     # identical forecasts: nothing to test
    tt = x.mean() / np.sqrt(v / T)
    return tt, 2 * tdist.sf(abs(tt), T - 1)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


class ClusterBoot:
    """Country-cluster bootstrap of ratio and mean estimands, forecasts fixed."""

    def __init__(self, W, B=2000, seed=SEED):
        self.c = W.reset_index()
        codes, self.countries = pd.factorize(self.c.country)
        self.codes = codes
        C = len(self.countries)
        rng = np.random.default_rng(seed)
        self.idx = rng.integers(0, C, size=(B, C))
        self.cnt = np.zeros((B, C))
        for b in range(B):
            np.add.at(self.cnt[b], self.idx[b], 1.0)
        self.C = C

    def csum(self, v):
        out = np.zeros(self.C)
        np.add.at(out, self.codes, v)
        return out

    def ratio(self, num, den):
        """bootstrap draws of sum(num)/sum(den)."""
        a, b = self.csum(num), self.csum(den)
        return (self.cnt @ a) / (self.cnt @ b)


def compare(W, a, b, boot, years_mask=None):
    d = (W[a] - W[b]).values
    N = W['N'].values
    one = np.ones_like(d)
    est_pa = d.sum() / N.sum()
    est_cy = (d / N).mean()            # each country-year weighted equally
    dpa = boot.ratio(d, N)
    dcy = boot.ratio(d / N, one)
    yr = (W[a] - W[b]).groupby(level='year').sum() / W['N'].groupby(level='year').sum()
    tt, pt = nw_t(yr.values, yr.index.values)

    def pboot(draws, est):
        # two-sided percentile p-value: share of draws on the far side of 0
        return min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return dict(a=a, b=b, d_attack=est_pa, lo_attack=np.quantile(dpa, .025),
                hi_attack=np.quantile(dpa, .975), p_attack=pboot(dpa, est_pa),
                se_attack=dpa.std(ddof=1),
                d_cy=est_cy, lo_cy=np.quantile(dcy, .025), hi_cy=np.quantile(dcy, .975),
                p_cy=pboot(dcy, est_cy),
                d_annual=yr.mean(), t_annual=tt, p_annual=pt,
                years_better=int((yr > 1e-7).sum()), n_years=len(yr))


def run(oos_main, oos_window, outdir='output', B=2000):
    W = wide(oos_main)
    Wb = wide(oos_main, 'brier')
    sc = scores(W, Wb)
    boot = ClusterBoot(W, B)
    rows = [compare(W, a, b, boot) for a, b in FAMILY + DIAG]
    pt = pd.DataFrame(rows)
    fam = pt.index[:len(FAMILY)]
    pt['family'] = False
    pt.loc[fam, 'family'] = True
    pt.loc[fam, 'p_attack_holm'] = holm(pt.loc[fam, 'p_attack'])
    pt.loc[fam, 'p_cy_holm'] = holm(pt.loc[fam, 'p_cy'])
    pt.loc[fam, 'p_annual_holm'] = holm(pt.loc[fam, 'p_annual'])
    # rolling 15-year window: Giacomini-White conditions hold for nested models
    Ww = wide(oos_window)
    gw = []
    for a, b in FAMILY:
        yr = (Ww[a] - Ww[b]).groupby(level='year').sum() / Ww['N'].groupby(level='year').sum()
        tt, p = nw_t(yr.values, yr.index.values)
        gw.append(dict(a=a, b=b, d_annual_window=yr.mean(),
                       d_attack_window=(Ww[a] - Ww[b]).sum() / Ww['N'].sum(),
                       t_gw=tt, p_gw=p))
    gw = pd.DataFrame(gw)
    gw['p_gw_holm'] = holm(gw.p_gw)
    pt = pt.merge(gw, on=['a', 'b'], how='left')
    # Brier differences (positive = a better), with cluster CI
    for i, r in pt.iterrows():
        d = (Wb[r.b] - Wb[r.a]).values
        dr = boot.ratio(d, W['N'].values)
        pt.loc[i, 'brier_d_attack'] = d.sum() / W['N'].sum()
        pt.loc[i, 'brier_lo'] = np.quantile(dr, .025)
        pt.loc[i, 'brier_hi'] = np.quantile(dr, .975)
    # yearly differences from BR
    yrs = {}
    for m in [c for c in W.columns if c != 'N' and c != 'BR']:
        yrs[m] = (W[m] - W['BR']).groupby(level='year').sum() / W['N'].groupby(level='year').sum()
    yrs['BR2ref_QRu2'] = (W['QRu2'] - W['BR2']).groupby(level='year').sum() / W['N'].groupby(level='year').sum()
    yrs['attacks'] = W['N'].groupby(level='year').sum()
    yearly = pd.DataFrame(yrs)
    # concentration: share of the pooled numerator by year, and leave-one-year-out
    conc = []
    for m in ['QRu', 'LK', 'QRu2', 'BR2']:
        ref = 'BR2' if m == 'QRu2' else 'BR'
        num = (W[m] - W[ref]).groupby(level='year').sum()
        Ny = W['N'].groupby(level='year').sum()
        tot = num.sum() / Ny.sum()
        for y in num.index:
            conc.append(dict(model=m, ref=ref, year=y, numerator_share=num[y] / num.sum(),
                             loyo=(num.sum() - num[y]) / (Ny.sum() - Ny[y]), full=tot))
    conc = pd.DataFrame(conc)
    sc.to_csv(f'{outdir}/table_scores.csv')
    pt.to_csv(f'{outdir}/table_pairwise.csv', index=False)
    yearly.to_csv(f'{outdir}/score_by_year.csv')
    conc.to_csv(f'{outdir}/concentration_loyo.csv', index=False)
    return sc, pt, yearly, conc, W, boot


def subsets(W, outdir='output', B=2000, top5=None):
    """Per-attack differences from BR (and BR2) in sub-samples, with cluster CIs."""
    Wr = W.reset_index()
    if top5 is None:
        top5 = Wr.groupby('country').N.sum().nlargest(5).index.tolist()
    defs = {'All forecast years': Wr.index == Wr.index}
    for lab, (lo, hi) in PHASES.items():
        defs[f'Years {lab}'] = Wr.year.between(lo, hi).values
    defs.update({
        'Excluding 2021 (partial year)': (Wr.year != 2021).values,
        'Excluding 1994 (two-year lag)': (Wr.year != 1994).values,
        'Excluding 2012-2014': ~Wr.year.between(2012, 2014).values,
        'Excluding five largest countries': ~Wr.country.isin(top5).values,
        'Country-years with >= 20 attacks': (Wr.N >= 20).values,
    })
    rows = []
    for lab, mask in defs.items():
        sub = W[mask]
        boot = ClusterBoot(sub, B)
        r = dict(variant=lab, country_years=int(mask.sum()), attacks=int(sub.N.sum()))
        for a, b in [('QRu', 'BR'), ('LK', 'BR'), ('BR2', 'BR'), ('QRu2', 'BR2'),
                     ('SF', 'BR'), ('EQ', 'BR')]:
            c = compare(sub, a, b, boot)
            r[f'{a}-{b}'] = c['d_attack']
            r[f'{a}-{b}_lo'] = c['lo_attack']
            r[f'{a}-{b}_hi'] = c['hi_attack']
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs['top5'] = top5
    out.to_csv(f'{outdir}/table_subsets.csv', index=False)
    pd.Series(top5).to_csv(f'{outdir}/top5_countries.csv', index=False)
    return out


def variants(names, outdir='output'):
    """Per-attack differences from BR in re-estimated variants."""
    rows = []
    for nm, lab in names.items():
        W = wide(pd.read_csv(f'{outdir}/oos_{nm}.csv'))
        boot = ClusterBoot(W, 1000)
        r = dict(variant=lab, country_years=len(W), attacks=int(W.N.sum()))
        for a, b in [('QR', 'BR'), ('QRu', 'BR'), ('LK', 'BR'), ('BR2', 'BR'), ('QRu2', 'BR2'),
                     ('SF', 'BR'), ('SFb', 'BR'), ('EQ', 'BR'), ('EQb', 'BR')]:
            c = compare(W, a, b, boot)
            r[f'{a}-{b}'] = c['d_attack']
            r[f'{a}-{b}_lo'] = c['lo_attack']
            r[f'{a}-{b}_hi'] = c['hi_attack']
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(f'{outdir}/table_variants.csv', index=False)
    return out


# ------------------------------------------------- overdispersion and DM ----
def dm_loglik(n, p, a):
    N = n.sum(-1)
    ap = a * np.clip(p, 1e-12, None)
    return (gammaln(a) - gammaln(N + a) + (gammaln(n + ap) - gammaln(ap)).sum(-1))


def overdispersion(npz, models, outdir='output'):
    """Pearson dispersion of the out-of-sample BR forecasts and a
    Dirichlet-multinomial comparison (one precision per model, estimated on the
    pooled out-of-sample forecasts; a sensitivity analysis)."""
    F = np.load(npz)
    n = F['n']
    ok = ~np.isnan(F['BR'][..., 0])
    nn = n[ok]
    N = nn.sum(-1)
    res = {}
    pb = F['BR'][ok]
    K = n.shape[-1]
    chi = ((nn - N[:, None] * pb) ** 2 / np.clip(N[:, None] * pb, 1e-12, None)).sum()
    res['pearson_chi2_over_df'] = chi / (len(N) * (K - 1))
    rows = []
    for m in models:
        p = F[m][ok]
        f = lambda la: -dm_loglik(nn, p, np.exp(la)).sum()
        r = minimize_scalar(f, bounds=(np.log(0.1), np.log(1e5)), method='bounded')
        ll = dm_loglik(nn, p, np.exp(r.x))
        rows.append(dict(model=m, dm_precision=float(np.exp(r.x)), dm_ll_total=ll.sum(),
                         dm_per_cy=ll.mean()))
    dm = pd.DataFrame(rows).set_index('model')
    dm['dm_per_cy_minus_BR'] = dm.dm_per_cy - dm.loc['BR', 'dm_per_cy']
    dm.to_csv(f'{outdir}/table_dm.csv')
    pd.Series(res).to_csv(f'{outdir}/overdispersion.csv')
    return dm, res


def decision(npz, models, Xs=(1.0, 3.0), outdir='output', B=2000):
    """Stylized decision loss: share of attacks that succeed when protection is
    allocated optimally against each model's forecast (Lemma 1, equal losses)."""
    import attacker_models as am
    F = np.load(npz)
    n = F['n']
    ok = ~np.isnan(F['BR'][..., 0])
    ci, ti = np.where(ok)
    years = F['years']
    rows = []
    for X in Xs:
        L = {m: am.decision_loss(n[ok], F[m][ok], X) for m in models}
        Lw = pd.DataFrame(L)
        Lw['N'] = n[ok].sum(-1)
        Lw['country'] = ci
        Lw['year'] = years[ti]
        Lw = Lw.set_index(['country', 'year'])
        boot = ClusterBoot(Lw, B)
        for m in models:
            d = (Lw['BR'] - Lw[m]).values           # positive: lower loss than BR
            dr = boot.ratio(d, Lw['N'].values)
            rows.append(dict(X=X, model=m, loss_per_attack=Lw[m].sum() / Lw.N.sum(),
                             gain_vs_BR=d.sum() / Lw.N.sum(), lo=np.quantile(dr, .025),
                             hi=np.quantile(dr, .975)))
    out = pd.DataFrame(rows)
    out.to_csv(f'{outdir}/table_decision.csv', index=False)
    return out
