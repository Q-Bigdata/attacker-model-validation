"""s04_displacement.py -- the post-2001 hardening of civil aviation.

Exposure-based difference-in-differences with Poisson pseudo-maximum likelihood
(PPML), country and year fixed effects and country-clustered standard errors.

Main design: exposure E_c = country's share of attacks on aviation in 1970-1989
(disjoint from the 1990-2011 estimation window, so that exposure is not built
from the regression's own pre-period outcomes), countries with at least 20
known-target attacks in 1970-1989; post = 2002-2011; 2001 dropped.

Separation: a country (or year) whose outcome is zero throughout the estimation
sample has an infinite fixed effect and contributes nothing to beta; such
units are dropped before estimation and the effective counts are reported.

Outputs: output/disp_main.csv (all equations and variants), disp_event.csv,
disp_benchmark.csv, disp_meta.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2

K12 = ['PRIV', 'MIL', 'POL', 'GOV', 'BUS', 'TRN', 'MAR', 'AIR', 'INF', 'REL', 'ARM', 'OTH']
NONAIR = [k for k in K12 if k != 'AIR']


def k12_frame(panel):
    from s00_build_panel import SCHEMES
    p = panel[['country', 'year', 'region']].copy()
    for k, cols in SCHEMES['K12'].items():
        p[k] = panel[cols].sum(axis=1)
    p['N'] = p[K12].sum(axis=1)
    p['nonAIR'] = p.N - p.AIR
    return p


# ------------------------------------------------------------------ PPML ----
def ppml(df, y, rhs, offset=None, fe=('country', 'year'), cluster='cluster', maxit=100):
    """Poisson PPML by IRLS with dense fixed-effect dummies; drops separated
    fixed-effect groups (all-zero outcome); cluster-robust sandwich for the
    coefficients in rhs (small-sample factor G/(G-1)).
    Returns dict(beta, V, n_obs, n_clusters, names)."""
    d = df
    if offset is not None:
        d = d[d[offset] > 0]
    yv = d[y].values.astype(float)
    keep = np.ones(len(d), bool)
    for _ in range(3):                           # iterate: dropping one FE can empty another
        for f in fe:
            g = d[f].values
            tot = pd.Series(yv * keep).groupby(g).transform('sum').values
            keep &= tot > 0
    d = d[keep]
    yv = d[y].values.astype(float)
    Xr = d[list(rhs)].values.astype(float)
    dums = []
    for j, f in enumerate(fe):
        codes, uniq = pd.factorize(d[f])
        M = np.zeros((len(d), len(uniq)))
        M[np.arange(len(d)), codes] = 1.0
        dums.append(M if j == 0 else M[:, 1:])
    X = np.hstack([Xr] + dums)
    off = np.zeros(len(d)) if offset is None else np.log(d[offset].values.astype(float))
    beta = np.zeros(X.shape[1])
    beta[Xr.shape[1]] = np.log(yv.mean() + 1e-9) - off.mean()
    eta = X @ beta + off

    def dev(e):
        m = np.exp(np.clip(e, -50, 50))
        return 2 * np.sum(np.where(yv > 0, yv * np.log(np.where(yv > 0, yv, 1) / m), 0) - (yv - m))
    D0 = dev(eta)
    for it in range(maxit):
        mu = np.exp(np.clip(eta, -50, 50))
        z = eta - off + (yv - mu) / mu
        XtW = X.T * mu
        new = np.linalg.lstsq(XtW @ X, XtW @ z, rcond=None)[0]
        step = new - beta
        for _h in range(30):                       # step-halving on the deviance
            cand = beta + step
            Dn = dev(X @ cand + off)
            if np.isfinite(Dn) and Dn <= D0 + 1e-10 * abs(D0):
                break
            step = step / 2
        beta, eta = cand, X @ cand + off
        conv = abs(D0 - Dn) < 1e-10 * (abs(Dn) + 1)
        D0 = Dn
        if conv:
            break
    mu = np.exp(eta)
    H = (X.T * mu) @ X
    Hi = np.linalg.pinv(H)
    gcodes = pd.factorize(d[cluster])[0]
    G = gcodes.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, gcodes, X * (yv - mu)[:, None])
    V = Hi @ (S.T @ S) @ Hi * G / (G - 1)
    k = Xr.shape[1]
    return dict(beta=beta[:k], V=V[:k, :k], n_obs=len(d), n_clusters=int(G),
                names=list(rhs), mu=mu, d=d)


def ppml_beta(df, y, x, offset=None, fe=('country', 'year'), tol=1e-10, maxit=5000):
    """Fast PPML slope for one regressor (used inside the bootstrap): the fixed
    effects are concentrated out by their closed-form Poisson updates, and the
    slope takes Newton steps given them. Same estimator as ppml(); no s.e."""
    d = df
    if offset is not None:
        d = d[d[offset] > 0]
    yv = d[y].values.astype(float)
    keep = np.ones(len(d), bool)
    for _ in range(3):
        for f in fe:
            tot = pd.Series(yv * keep).groupby(d[f].values).transform('sum').values
            keep &= tot > 0
    d = d[keep]
    yv = d[y].values.astype(float)
    xv = d[x].values.astype(float)
    off = np.zeros(len(d)) if offset is None else np.log(d[offset].values.astype(float))
    codes = [pd.factorize(d[f])[0] for f in fe]
    sy = [np.bincount(c, weights=yv) for c in codes]
    fev = [np.zeros(c.max() + 1) for c in codes]
    b = 0.0
    for it in range(maxit):
        for j, c in enumerate(codes):
            rest = off + b * xv + sum(fev[k][codes[k]] for k in range(len(codes)) if k != j)
            fev[j] = np.log(sy[j]) - np.log(np.bincount(c, weights=np.exp(rest)))
        eta = off + b * xv + sum(fev[k][codes[k]] for k in range(len(codes)))
        mu = np.exp(eta)
        # Newton step on the concentrated likelihood: within-group demeaned x
        xd = xv.copy()
        for c in codes[:1]:
            xd = xd - (np.bincount(c, weights=mu * xv) / np.bincount(c, weights=mu))[c]
        step = np.sum(xd * (yv - mu)) / np.sum(mu * xd * xd)
        b += step
        if abs(step) < tol:
            break
    return b


def summarize(r, name):
    b, se = r['beta'][0], np.sqrt(r['V'][0, 0])
    return dict(coef=b, se=se, p=2 * norm.sf(abs(b / se)), ci_lo=b - 1.96 * se,
                ci_hi=b + 1.96 * se, n_obs=r['n_obs'], n_countries=r['n_clusters'],
                regressor=name)


# ----------------------------------------------------------------- design ----
def build(p, expo=(1970, 1989), win=(1990, 2011), post_from=2002, post_to=None,
          min_pre=20, drop=(2001,)):
    pre = p[p.year.between(*expo)].groupby('country')[['AIR', 'N']].sum()
    keep = pre[pre.N >= min_pre]
    E = (keep.AIR / keep.N).rename('E')
    d = p[p.year.between(*win) & ~p.year.isin(drop) & p.country.isin(E.index)].copy()
    if post_to is not None:
        d = d[(d.year < post_from) | (d.year <= post_to)]
    d = d.merge(E, left_on='country', right_index=True)
    d['post'] = (d.year >= post_from).astype(float)
    d['Epp'] = 100 * d.E
    d['EP'] = d.Epp * d.post
    q75 = E[E > 0].quantile(0.75)
    d['HP'] = ((d.E > 0) & (d.E >= q75)).astype(float) * d.post
    d['cluster'] = d.country
    d['regyear'] = d.region + '_' + d.year.astype(str)
    return d, E


def full_benchmark(b_air, Ebar, s0):
    """Ground-transport coefficient if every avoided aviation attack moved to
    ground transport: aviation share a0 = Ebar/100 falls to a0*exp(b_air*Ebar);
    TRN share of non-aviation attacks moves from s0 to
    [s0(1-a0)+da]/(1-a0+da); beta_full = log(ratio)/Ebar."""
    a0 = Ebar / 100
    da = a0 * (1 - np.exp(b_air * Ebar))
    ratio = (1 + da / (s0 * (1 - a0))) / (1 + da / (1 - a0))
    return np.log(ratio) / Ebar, da


def event_study(d, y, offset, ref=2000, post_from=2002):
    yrs = sorted(d.year.unique())
    names = []
    dd = d.copy()
    for yy in yrs:
        if yy == ref:
            continue
        nm = f'E_{yy}'
        dd[nm] = dd.Epp * (dd.year == yy)
        names.append(nm)
    r = ppml(dd, y, names, offset=offset)
    b, V = r['beta'], r['V']
    pre = [i for i, nm in enumerate(names) if int(nm[2:]) < post_from]
    npre = len(pre) + 1                         # reference year has beta = 0
    # coefficients relative to the pre-period mean (reference year included)
    A = np.eye(len(names))
    for i in range(len(names)):
        A[i, pre] -= 1.0 / npre
    bn = A @ b
    Vn = A @ V @ A.T
    rows = [dict(year=int(nm[2:]), coef=b[i], se=np.sqrt(V[i, i]), coef_norm=bn[i],
                 se_norm=np.sqrt(Vn[i, i])) for i, nm in enumerate(names)]
    rows.append(dict(year=ref, coef=0.0, se=0.0, coef_norm=-(b[pre].sum()) / npre,
                     se_norm=np.sqrt(np.ones(len(pre)) @ V[np.ix_(pre, pre)] @ np.ones(len(pre))) / npre))
    # joint test that all pre-period coefficients are zero (no differential pre-trend)
    bp, Vp = b[pre], V[np.ix_(pre, pre)]
    W = float(bp @ np.linalg.solve(Vp, bp))
    post = [i for i, nm in enumerate(names) if int(nm[2:]) >= post_from]
    return pd.DataFrame(rows).sort_values('year'), dict(
        pretrend_chi2=W, pretrend_df=len(pre), pretrend_p=chi2.sf(W, len(pre)),
        post_mean_minus_pre_mean=float(np.mean(bn[post])))


def run(panel, B=999, seed=20261211, outdir='output'):
    p = k12_frame(panel)
    rows = []

    def add(label, _d, outcome, r, regressor='EP'):
        s = summarize(r, regressor)
        s.update(design=label, outcome=outcome)
        rows.append(s)
        return s

    specs = {
        'main': dict(expo=(1970, 1989)),
        'expo1980': dict(expo=(1980, 1989)),
        'expo1985_2000 (original, overlapping)': dict(expo=(1985, 2000)),
        'short post 2002-2004': dict(expo=(1970, 1989), post_to=2004),
    }
    designs = {}
    for lab, kw in specs.items():
        d, E = build(p, **kw)
        designs[lab] = (d, E)
        add(lab, d, 'AIR/all', ppml(d, 'AIR', ['EP'], offset='N'))
        add(lab, d, 'TRN/nonAIR', ppml(d, 'TRN', ['EP'], offset='nonAIR'))
    d, E = designs['main']
    # binary top-quartile exposure
    add('main', d, 'AIR/all', ppml(d, 'AIR', ['HP'], offset='N'), 'HP')
    add('main', d, 'TRN/nonAIR', ppml(d, 'TRN', ['HP'], offset='nonAIR'), 'HP')
    # region x year fixed effects
    add('region-year FE', d, 'AIR/all', ppml(d, 'AIR', ['EP'], offset='N', fe=('country', 'regyear')))
    add('region-year FE', d, 'TRN/nonAIR', ppml(d, 'TRN', ['EP'], offset='nonAIR', fe=('country', 'regyear')))
    # every non-aviation class (share of non-aviation attacks)
    for k in NONAIR:
        if k == 'TRN':
            continue
        add('main', d, f'{k}/nonAIR', ppml(d, k, ['EP'], offset='nonAIR'))
    d['TRNMAR'] = d.TRN + d.MAR
    add('main', d, 'TRN+MAR/nonAIR', ppml(d, 'TRNMAR', ['EP'], offset='nonAIR'))
    # levels: non-aviation and all attacks (no offset)
    add('main', d, 'nonAIR count', ppml(d, 'nonAIR', ['EP']))
    add('main', d, 'all attacks count', ppml(d, 'N', ['EP']))
    # placebo: fake break in 1996 within 1990-2000
    dpl, _ = build(p, expo=(1970, 1989), win=(1990, 2000), post_from=1996, drop=())
    add('placebo break 1996', dpl, 'AIR/all', ppml(dpl, 'AIR', ['EP'], offset='N'))
    add('placebo break 1996', dpl, 'TRN/nonAIR', ppml(dpl, 'TRN', ['EP'], offset='nonAIR'))
    tab = pd.DataFrame(rows)

    # event studies (main design), normalized to the pre-period mean
    es_air, t_air = event_study(d, 'AIR', 'N')
    es_trn, t_trn = event_study(d, 'TRN', 'nonAIR')
    es = es_air.merge(es_trn, on='year', suffixes=('_AIR', '_TRN'))

    # benchmark with joint country-cluster bootstrap
    exposed = d[d.E > 0].drop_duplicates('country')
    Ebar = exposed.Epp.mean()
    pre_exp = d[(d.post == 0) & (d.E > 0)]
    s0 = pre_exp.TRN.sum() / pre_exp.nonAIR.sum()
    b_air = tab.query("design=='main' & outcome=='AIR/all' & regressor=='EP'").coef.iloc[0]
    b_trn = tab.query("design=='main' & outcome=='TRN/nonAIR' & regressor=='EP'").coef.iloc[0]
    bfull, da = full_benchmark(b_air, Ebar, s0)
    rng = np.random.default_rng(seed)
    cs = d.country.unique()
    by = {c: g for c, g in d.groupby('country')}
    draws = []
    allk = [k for k in NONAIR]
    for bi in range(B):
        pick = rng.choice(cs, len(cs), replace=True)
        parts = []
        for j, c in enumerate(pick):
            g = by[c].copy()
            g['cluster'] = f'{c}#{j}'
            g['country'] = f'{c}#{j}'
            parts.append(g)
        db = pd.concat(parts, ignore_index=True)
        try:
            ra = ppml_beta(db, 'AIR', 'EP', offset='N')
            rt = ppml_beta(db, 'TRN', 'EP', offset='nonAIR')
            ex = db[db.E > 0].drop_duplicates('country')
            pe = db[(db.post == 0) & (db.E > 0)]
            bf, _ = full_benchmark(ra, ex.Epp.mean(), pe.TRN.sum() / pe.nonAIR.sum())
            ks = [ppml_beta(db, k, 'EP', offset='nonAIR') for k in allk]
        except Exception:
            continue
        draws.append([ra, rt, bf] + ks)
    Dr = np.array(draws)
    delta = Dr[:, 1] - Dr[:, 2]
    se_delta = delta.std(ddof=1)
    z = (b_trn - bfull) / se_delta
    # joint Wald test that all 11 non-aviation share coefficients are zero
    bk = np.array([tab.query("design=='main' & regressor=='EP' & outcome==@o").coef.iloc[0]
                   for o in [f'{k}/nonAIR' for k in allk]])
    Vk = np.cov(Dr[:, 3:].T)
    ev, evec = np.linalg.eigh(Vk)
    keep = ev > ev.max() * 1e-8
    Wk = float(((evec[:, keep].T @ bk) ** 2 / ev[keep]).sum())
    bench = dict(Ebar_pp=Ebar, s0_trn_share_nonair_pre_exposed=s0, b_air=b_air,
                 implied_fall_aviation_share_pp=100 * da, beta_full=bfull, b_trn=b_trn,
                 se_b_trn_boot=Dr[:, 1].std(ddof=1), se_beta_full_boot=Dr[:, 2].std(ddof=1),
                 corr_air_trn_boot=np.corrcoef(Dr[:, 0], Dr[:, 1])[0, 1],
                 delta=b_trn - bfull, se_delta_boot=se_delta, z_full=z,
                 p_full=2 * norm.sf(abs(z)),
                 delta_ci_lo=np.quantile(delta, 0.025) + 0 * b_trn,
                 delta_ci_hi=np.quantile(delta, 0.975),
                 p_full_boot_share=2 * min((delta >= 0).mean(), (delta <= 0).mean()),
                 beta_full_at_ci_upper_b_air=full_benchmark(
                     tab.query("design=='main' & outcome=='AIR/all' & regressor=='EP'").ci_hi.iloc[0],
                     Ebar, s0)[0],
                 B_ok=len(Dr), joint_nonair_wald=Wk, joint_nonair_df=int(keep.sum()),
                 joint_nonair_p=chi2.sf(Wk, int(keep.sum())))
    # what the levels design could detect: implied rise in non-aviation attacks
    # if every avoided aviation attack were reallocated
    a0 = Ebar / 100
    bench['levels_beta_if_reallocated'] = np.log(1 + bench['implied_fall_aviation_share_pp'] / 100 / (1 - a0)) / Ebar
    meta = dict(n_countries=d.country.nunique(), n_exposed=int((E > 0).sum()),
                n_attacks_window=int(d.N.sum()),
                pre_aviation_share=d[d.post == 0].AIR.sum() / d[d.post == 0].N.sum(),
                post_aviation_share=d[d.post == 1].AIR.sum() / d[d.post == 1].N.sum(),
                **{f'air_{k}': v for k, v in t_air.items()},
                **{f'trn_{k}': v for k, v in t_trn.items()})
    tab.to_csv(f'{outdir}/disp_main.csv', index=False)
    es.to_csv(f'{outdir}/disp_event.csv', index=False)
    pd.DataFrame([bench]).to_csv(f'{outdir}/disp_benchmark.csv', index=False)
    pd.DataFrame([meta]).to_csv(f'{outdir}/disp_meta.csv', index=False)
    np.save(f'{outdir}/disp_boot_draws.npy', Dr)
    return tab, es, bench, meta
