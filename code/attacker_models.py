"""
attacker_models.py -- core library for
"Do Attacker Models Forecast Attacks? Out-of-Sample Validation of
Security-Game Attacker Models on Five Decades of Terrorist Target Choice"

Implements: panel loading under a class scheme, the non-strategic base rates
(one- and two-timescale exponentially weighted, regionally shrunk target
shares), last-year threat surprises, the attacker models, maximum-likelihood
fitting (two-step and joint), rolling-origin out-of-sample scoring, scoring
rules, a stylized decision loss, and simulation from data-generating processes.

Model codes
  BR    base rate (rho, alpha)
  BR2   two-timescale base rate (rho1, rho2, alpha, omega): non-strategic
  QR    quantal response, theory-restricted displacement elasticity phi >= 0
  QRu   QR with phi unrestricted in sign (a reduced-form tilt; phi < 0 = momentum)
  QRu2  QRu built on the two-timescale base rate
  LK    level-k mixture with free shares (f0, f1, f2) and phi >= 0
  SF    rational Stackelberg follower: point mass on the best response plus a
        uniform tremble
  SFb   follower with a tremble proportional to base rates
  EQ    uniform-support equilibrium benchmark: uniform on S_t = {b >= eta} plus
        a uniform tremble off S_t (the attacker's frequencies in the zero-sum
        saddle point; Proposition 2)
  EQb   support-restricted base rate: base rates truncated to S_t plus a
        base-rate tremble (separates the support restriction from uniformity)

Data: country x year x target-type attack counts derived from the Global
Terrorism Database (START, University of Maryland) as processed and published
by Our World in Data.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from s00_build_panel import SCHEMES

MODELS_MAIN = ['BR', 'BR2', 'QR', 'QRu', 'QRu2', 'LK', 'SF', 'SFb', 'EQ', 'EQb']
JOINT = {'QR', 'QRu', 'LK', 'BR2', 'QRu2'}   # estimated jointly with the base rate


# ----------------------------------------------------------------- data ----
def load_panel(path, scheme='K12', drop_classes=()):
    p = pd.read_csv(path)
    sch = {k: v for k, v in SCHEMES[scheme].items() if k not in drop_classes}
    classes = list(sch)
    years = np.array(sorted(p.year.unique()))
    countries = sorted(p.country.unique())
    ci = {c: i for i, c in enumerate(countries)}
    yi = {y: i for i, y in enumerate(years)}
    n = np.zeros((len(countries), len(years), len(classes)))
    vals = np.stack([p[cols].sum(axis=1).values for cols in sch.values()], -1)
    n[p.country.map(ci).values, p.year.map(yi).values] = vals
    reg = p.groupby('country').region.first().reindex(countries).values
    ru, rid = np.unique(reg, return_inverse=True)
    return dict(n=n, years=years, countries=countries, rid=rid, nreg=len(ru),
                regions=list(ru), classes=classes, K=len(classes), scheme=scheme)


# ------------------------------------------------------------- baseline ----
def ew_counts(n, rho, T=None):
    """B[c,t] = sum_{s<t} rho^(t-1-s) n[c,s] (index order; the missing 1993
    makes 1992 the predecessor of 1994)."""
    C, TT, K = n.shape
    T = TT if T is None else T
    B = np.zeros((C, T, K))
    for t in range(1, T):
        B[:, t] = rho * B[:, t - 1] + n[:, t - 1]
    return B


def shrink(B, rid, nreg, alpha, w=None, kappa_g=10.0):
    """Dirichlet posterior mean of EW counts shrunk to a regional prior, which
    is itself shrunk to the global share (kappa_g pseudo-attacks), which is
    shrunk to uniform (one pseudo-attack per class). w: country multiplicities
    (cluster bootstrap); priors are rebuilt from the resampled countries."""
    C, T, K = B.shape
    Bw = B if w is None else B * w[:, None, None]
    R = np.zeros((nreg, T, K))
    np.add.at(R, rid, Bw)
    G = Bw.sum(0)
    gs = (G + 1.0) / (G.sum(-1, keepdims=True) + K)
    pis = (R + kappa_g * gs[None]) / (R.sum(-1, keepdims=True) + kappa_g)
    return (B + alpha * pis[rid]) / (B.sum(-1, keepdims=True) + alpha)


def baseline(n, rid, nreg, rho, alpha, w=None, T=None):
    return shrink(ew_counts(n, rho, T), rid, nreg, alpha, w)


def baseline2(n, rid, nreg, rho1, rho2, alpha, omega, w=None, T=None):
    """Two-timescale non-strategic base rate: a mixture of a slow (rho1) and a
    fast (rho2 <= rho1) exponentially weighted, shrunk share."""
    return ((1 - omega) * baseline(n, rid, nreg, rho1, alpha, w, T)
            + omega * baseline(n, rid, nreg, rho2, alpha, w, T))


def surprise(n, b, alpha):
    """d[c,t,:] = log(smoothed realised share in t / expected share b[c,t]);
    zero when no attack occurred in (c,t)."""
    T = b.shape[1]
    nn = n[:, :T]
    N = nn.sum(-1, keepdims=True)
    s = (nn + alpha * b) / (N + alpha)
    return np.log(s) - np.log(b)


def lagged(d, lag=1):
    out = np.zeros_like(d)
    out[:, lag:] = d[:, :-lag]
    return out


# --------------------------------------------------------------- models ----
def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def _support(b, eta):
    """Attack set S = {k: b_k >= eta}. Conventions: if no class passes, S is
    the modal class (ties: all modal classes); if every class passes, S is the
    full set and the tremble has nowhere to go."""
    A = b >= eta
    none = ~A.any(-1, keepdims=True)
    return A | (none & (b == b.max(-1, keepdims=True)))


def _argmax_onehot(u):
    one = (u == u.max(-1, keepdims=True)).astype(float)   # ties split equally
    return one / one.sum(-1, keepdims=True)


def predict(model, theta, b, dl):
    """Forecast distribution over target classes.
    b : (...,K) base rate for the forecast year (BR2's for BR2 and QRu2)
    dl: (...,K) last year's threat surprise"""
    K = b.shape[-1]
    lb = np.log(b)
    if model in ('BR', 'BR2'):
        return b
    if model in ('QR', 'QRu', 'QRu2'):
        (phi,) = theta
        return _softmax(lb - phi * dl)
    if model == 'LK':
        phi, f0, f1, f2 = theta
        return (f0 * b + f1 * _softmax(lb - phi * dl) + f2 * _softmax(lb + phi ** 2 * dl))
    if model in ('SF', 'SFb'):
        phi, eps = theta
        one = _argmax_onehot(lb - phi * dl)
        trem = 1.0 / K if model == 'SF' else b
        return (1 - eps) * one + eps * trem
    if model == 'EQ':
        eta, eps = theta
        A = _support(b, eta)
        m = A.sum(-1, keepdims=True)
        full = m == K
        pin = np.where(full, 1.0 / K, (1 - eps) / m)
        pout = np.where(full, 0.0, eps / np.maximum(K - m, 1))
        return np.where(A, pin, pout)
    if model == 'EQb':
        eta, eps = theta
        A = _support(b, eta)
        bin_ = np.where(A, b, 0.0)
        bout = np.where(A, 0.0, b)
        sin_ = bin_.sum(-1, keepdims=True)
        sout = bout.sum(-1, keepdims=True)
        full = sout <= 0
        return np.where(full, b, (1 - eps) * bin_ / sin_ + eps * bout / np.where(full, 1, sout))
    raise ValueError(model)


def loglik(n, p):
    return (n * np.log(np.clip(p, 1e-300, None))).sum(-1)


def brier(n, p):
    """Quadratic (Brier) score summed over the attacks of a cell (lower is
    better): sum_k n_k [1 - 2 p_k + sum_j p_j^2]."""
    N = n.sum(-1)
    return N * (1 + (p ** 2).sum(-1)) - 2 * (n * p).sum(-1)


# --------------------------------------------------- decision loss (stylized) ----
def defend(theta, X):
    """Lemma 1 with w_k = 1: x_k = (log theta_k - log mu)_+, sum_k x_k = X."""
    lt = np.log(np.clip(theta, 1e-300, None))
    s = -np.sort(-lt, axis=-1)
    K = lt.shape[-1]
    cs = np.cumsum(s, -1)
    m = np.arange(1, K + 1)
    lmu = (cs - X) / m
    nxt = np.concatenate([s[..., 1:], np.full(s.shape[:-1] + (1,), -np.inf)], -1)
    ok = (s > lmu) & (lmu >= nxt)
    j = ok.argmax(-1)
    lmu_star = np.take_along_axis(lmu, j[..., None], -1)
    return np.maximum(lt - lmu_star, 0.0)


def decision_loss(n, p, X):
    """Realised expected loss of the allocation that is optimal against the
    forecast p: sum_k n_k exp(-x_k(p)) (losses w_k = 1)."""
    return (n * np.exp(-defend(p, X))).sum(-1)


# ---------------------------------------------------------------- fitting ----
def _sig(x):
    return 1 / (1 + np.exp(-x))


def _logit(p):
    return np.log(p / (1 - p))


class Fitter:
    """Likelihood machinery on a training mask, with optional country weights."""

    def __init__(self, D, tmask, w=None, dlag=1):
        self.D, self.tmask, self.dlag = D, tmask, dlag
        self.w = w
        self.T = int(np.where(tmask.any(0))[0].max()) + 1   # last training index + 1
        self.n = D['n'][:, :self.T]
        tm = tmask[:, :self.T]
        self.cells = np.where(tm)
        wc = np.ones(D['n'].shape[0]) if w is None else w
        self.wcell = wc[self.cells[0]]
        self.nn = self.n[self.cells]

    def base(self, rho, alpha):
        D = self.D
        return baseline(D['n'], D['rid'], D['nreg'], rho, alpha, self.w, self.T)

    def base2(self, rho1, rho2, alpha, omega):
        D = self.D
        return baseline2(D['n'], D['rid'], D['nreg'], rho1, rho2, alpha, omega, self.w, self.T)

    def dl(self, b, alpha):
        return lagged(surprise(self.D['n'], b, alpha), self.dlag)

    def ll(self, model, theta, b, dl):
        bb = b[self.cells]
        p = predict(model, theta, bb, None if dl is None else dl[self.cells])
        return (self.wcell * loglik(self.nn, p)).sum()

    # ---- base-rate hyper-parameters under BR
    def fit_br(self, x0=(0.0, np.log(20.0))):
        f = lambda x: -self.ll('BR', (), self.base(_sig(x[0]), np.exp(x[1])), None)
        r = minimize(f, np.array(x0), method='Nelder-Mead',
                     options=dict(xatol=1e-4, fatol=1e-3, maxiter=600))
        return dict(rho=float(_sig(r.x[0])), alpha=float(np.exp(r.x[1])), ll=-r.fun)

    # ---- strategic parameters given a base rate (two-step)
    def fit_given(self, model, b, dl, start=None):
        nn, wc = self.nn, self.wcell
        bb, dd = b[self.cells], dl[self.cells]
        K = bb.shape[-1]
        L = lambda m, th: (wc * loglik(nn, predict(m, th, bb, dd))).sum()
        if model in ('BR', 'BR2'):
            return (), L('BR', ())
        if model in ('QR', 'QRu', 'QRu2'):
            lo = 0.0 if model == 'QR' else -3.0
            r = minimize_scalar(lambda ph: -L('QRu', (ph,)), bounds=(lo, 6.0),
                                method='bounded', options=dict(xatol=1e-5))
            return (float(r.x),), -r.fun
        if model == 'LK':
            def th(x):
                e = np.exp(np.array([0.0, x[1], x[2]]))
                e = e / e.sum()
                return (x[0], e[0], e[1], e[2])
            f = lambda x: -L('LK', th(x))
            best = None
            starts = [(0.3, 0.0, 0.0), (1.0, 1.0, -1.0), (0.3, -1.0, 2.0), (0.1, 2.0, -2.0)]
            if start is not None:
                starts = [start] + starts[:1]
            for x0 in starts:
                r = minimize(f, np.array(x0), method='L-BFGS-B',
                             bounds=[(0.0, 6.0), (-12.0, 12.0), (-12.0, 12.0)])
                if best is None or r.fun < best.fun:
                    best = r
            return tuple(float(v) for v in th(best.x)), -best.fun
        if model in ('SF', 'SFb'):
            lb = np.log(bb)
            Nw = (wc * nn.sum(-1)).sum()
            best = None
            step = 0.05 if model == 'SF' else 0.1
            for phi in np.round(np.arange(0.0, 6.0 + 1e-9, step), 4):
                one = _argmax_onehot(lb - phi * dd)
                if model == 'SF':
                    # closed form: share of attacks on the predicted class a = h/N,
                    # (1-eps) + eps/K = a; a below 1/K would need eps > 1, so clamp
                    h = (wc * (nn * one).sum(-1)).sum()
                    a = min(max(h / Nw, 1.0 / K + 1e-9), 1 - 1e-9)
                    eps = (1 - a) / (1 - 1.0 / K)
                else:
                    r = minimize_scalar(lambda e: -L('SFb', (phi, e)),
                                        bounds=(1e-6, 1 - 1e-6), method='bounded')
                    eps = float(r.x)
                ll = L(model, (phi, eps))
                if best is None or ll > best[0]:
                    best = (ll, float(phi), float(eps))
            return (best[1], best[2]), best[0]
        if model in ('EQ', 'EQb'):
            best = None
            for eta in np.unique(np.round(np.quantile(bb, np.linspace(0.02, 0.98, 49)), 4)):
                A = _support(bb, eta)
                if model == 'EQ':
                    # closed form for the tremble: share of attacks off S among
                    # rows whose S is not the full set
                    rows = A.sum(-1) < K
                    Nr = (wc[rows] * nn[rows].sum(-1)).sum()
                    miss = (wc[rows] * (nn[rows] * ~A[rows]).sum(-1)).sum()
                    eps = min(max(miss / max(Nr, 1e-9), 1e-6), 1 - 1e-6)
                else:
                    r = minimize_scalar(lambda e: -L('EQb', (eta, e)),
                                        bounds=(1e-6, 1 - 1e-6), method='bounded')
                    eps = float(r.x)
                ll = L(model, (float(eta), eps))
                if best is None or ll > best[0]:
                    best = (ll, float(eta), float(eps))
            return (best[1], best[2]), best[0]
        raise ValueError(model)

    # ---- joint estimation of base rate and strategic parameters
    def fit_joint(self, model, start):
        """start: dict with rho, alpha (and model-specific values)."""
        if model in ('QR', 'QRu'):
            lo = 0.0 if model == 'QR' else -3.0

            def f(x):
                rho, alpha, phi = _sig(x[0]), np.exp(x[1]), x[2]
                b = self.base(rho, alpha)
                return -self.ll('QRu', (phi,), b, self.dl(b, alpha))
            x0 = np.array([_logit(start['rho']), np.log(start['alpha']),
                           min(max(start['phi'], lo), 6.0)])
            r = minimize(f, x0, method='L-BFGS-B',
                         bounds=[(-6, 6), (np.log(0.05), np.log(2000)), (lo, 6.0)])
            return dict(rho=float(_sig(r.x[0])), alpha=float(np.exp(r.x[1])),
                        theta=(float(r.x[2]),), ll=-r.fun)
        if model == 'LK':
            def th(x):
                e = np.exp(np.array([0.0, x[3], x[4]]))
                e = e / e.sum()
                return (x[2], e[0], e[1], e[2])

            def f(x):
                rho, alpha = _sig(x[0]), np.exp(x[1])
                b = self.base(rho, alpha)
                return -self.ll('LK', th(x), b, self.dl(b, alpha))
            phi, f0, f1, f2 = start['theta']
            f0, f1, f2 = [max(v, 1e-6) for v in (f0, f1, f2)]
            x0 = np.array([_logit(start['rho']), np.log(start['alpha']), phi,
                           np.log(f1 / f0), np.log(f2 / f0)])
            r = minimize(f, x0, method='L-BFGS-B',
                         bounds=[(-6, 6), (np.log(0.05), np.log(2000)), (0.0, 6.0),
                                 (-12, 12), (-12, 12)])
            return dict(rho=float(_sig(r.x[0])), alpha=float(np.exp(r.x[1])),
                        theta=tuple(float(v) for v in th(r.x)), ll=-r.fun)
        if model == 'BR2':
            def unpack(x):
                rho1 = _sig(x[0])
                return rho1, rho1 * _sig(x[1]), np.exp(x[2]), _sig(x[3])

            def f(x):
                return -self.ll('BR', (), self.base2(*unpack(x)), None)
            x0 = np.array([_logit(min(max(start['rho'] + 0.3, 0.05), 0.97)), 0.0,
                           np.log(start['alpha']), -1.0])
            r = minimize(f, x0, method='Nelder-Mead',
                         options=dict(xatol=1e-4, fatol=1e-3, maxiter=1500))
            rho1, rho2, alpha, omega = unpack(r.x)
            return dict(rho=float(rho1), rho2=float(rho2), alpha=float(alpha),
                        omega=float(omega), theta=(), ll=-r.fun, x=r.x)
        if model == 'QRu2':
            def unpack(x):
                rho1 = _sig(x[0])
                return rho1, rho1 * _sig(x[1]), np.exp(x[2]), _sig(x[3])

            def f(x):
                rho1, rho2, alpha, omega = unpack(x)
                b = self.base2(rho1, rho2, alpha, omega)
                return -self.ll('QRu', (x[4],), b, self.dl(b, alpha))
            x0 = np.append(start['x'], 0.0)
            r = minimize(f, x0, method='Nelder-Mead',
                         options=dict(xatol=1e-4, fatol=1e-3, maxiter=2000))
            rho1, rho2, alpha, omega = unpack(r.x)
            return dict(rho=float(rho1), rho2=float(rho2), alpha=float(alpha),
                        omega=float(omega), theta=(float(r.x[4]),), ll=-r.fun)
        raise ValueError(model)


def _forecast_inputs(D, fit, model, T=None, dlag=1):
    """Base rate and lagged surprise arrays (whole panel) for a fitted model."""
    n, rid, nreg = D['n'], D['rid'], D['nreg']
    if model in ('BR2', 'QRu2'):
        b = baseline2(n, rid, nreg, fit['rho'], fit['rho2'], fit['alpha'], fit['omega'], T=T)
    else:
        b = baseline(n, rid, nreg, fit['rho'], fit['alpha'], T=T)
    return b, lagged(surprise(n, b, fit['alpha']), dlag)


def fit_all(D, train_years, models=MODELS_MAIN, joint=True, dlag=1, w=None):
    """Fit every model on country-years with attacks whose year is in train_years.
    joint=False gives the two-step common-core estimator for every model."""
    years = D['years']
    N = D['n'].sum(-1)
    tmask = np.isin(years, train_years)[None, :] & (N > 0)
    F = Fitter(D, tmask, w=w, dlag=dlag)
    core = F.fit_br()
    b = F.base(core['rho'], core['alpha'])
    dl = F.dl(b, core['alpha'])
    fits = {}
    for m in models:
        if m in ('BR2', 'QRu2'):
            continue
        th, ll = F.fit_given(m, b, dl)
        fits[m] = dict(rho=core['rho'], alpha=core['alpha'], theta=th, ll=ll)
    if joint:
        for m in ('QR', 'QRu'):
            if m in models:
                st = dict(rho=core['rho'], alpha=core['alpha'], phi=fits[m]['theta'][0])
                fits[m] = F.fit_joint(m, st)
        if 'QR' in models and (fits['QR']['theta'][0] < 1e-3 or fits['QR']['ll'] <= core['ll']):
            # at the boundary phi = 0 QR is BR, whose (rho, alpha) maximize the same
            # likelihood; use them so that the two forecasts coincide exactly
            fits['QR'] = dict(rho=core['rho'], alpha=core['alpha'], theta=(0.0,), ll=core['ll'])
        if 'LK' in models:
            fits['LK'] = F.fit_joint('LK', dict(rho=core['rho'], alpha=core['alpha'],
                                                theta=fits['LK']['theta']))
    if 'BR2' in models or 'QRu2' in models:
        f2 = F.fit_joint('BR2', core)
        if 'BR2' in models:
            fits['BR2'] = f2
        if 'QRu2' in models:
            fits['QRu2'] = F.fit_joint('QRu2', f2)
    fits['_core'] = core
    return fits


def rolling_oos(D, first=1990, train_start=1975, refit_every=1, models=MODELS_MAIN,
                joint=True, dlag=1, window=None, keep_p=False, verbose=False):
    """Rolling-origin out-of-sample evaluation (expanding window unless window is
    given). Returns a long table of per-country-year log scores and Brier scores,
    the parameter path, and (optionally) the forecasts."""
    n, years = D['n'], D['years']
    N = n.sum(-1)
    fyears = [y for y in years if y >= first]
    rows, ppath = [], []
    P = {m: np.full(n.shape, np.nan) for m in models} if keep_p else None
    fits = None
    for j, T in enumerate(fyears):
        t = int(np.where(years == T)[0][0])
        if fits is None or j % refit_every == 0:
            lo = train_start if window is None else max(train_start, T - window)
            tr = [y for y in years if lo <= y < T]
            fits = fit_all(D, tr, models=models, joint=joint, dlag=dlag)
            rec = dict(year=T, rho=fits['_core']['rho'], alpha=fits['_core']['alpha'])
            for m in models:
                f = fits[m]
                rec[f'{m}_rho'] = f['rho']
                rec[f'{m}_alpha'] = f['alpha']
                for i, v in enumerate(f['theta']):
                    rec[f'{m}_{i}'] = v
                if m in ('BR2', 'QRu2'):
                    rec[f'{m}_rho2'] = f['rho2']
                    rec[f'{m}_omega'] = f['omega']
            ppath.append(rec)
            if verbose:
                print(T, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float)})
        cells = np.where(N[:, t] > 0)[0]
        for m in models:
            b, dl = _forecast_inputs(D, fits[m], m, T=t + 1, dlag=dlag)
            p = predict(m, fits[m]['theta'], b[cells, t], dl[cells, t])
            ll = loglik(n[cells, t], p)
            br = brier(n[cells, t], p)
            if keep_p:
                P[m][cells, t] = p
            for c, l, q in zip(cells, ll, br):
                rows.append((m, T, D['countries'][c], N[c, t], l, q))
    out = pd.DataFrame(rows, columns=['model', 'year', 'country', 'N', 'll', 'brier'])
    return out, pd.DataFrame(ppath), P


# ------------------------------------------------------------ simulation ----
def simulate(D, dgp, rng, rho, alpha, theta=(), model=None, stat_share=None,
             psi=0.0, sigma=0.0, conc=None, kappa_g=10.0):
    """Simulate a panel keeping each country-year's real attack total N[c,t].

    dgp = 'model'    : draw from predict(model, theta, b, d) with b and d rebuilt
                       from the simulated history (an adaptive-base-rate urn when
                       model = 'BR');
    dgp = 'stationary': draw from a fixed country share stat_share[c];
    dgp = 'campaign' : non-strategic persistent campaigns: log p = log stat_share
                       + u, u_t = psi u_{t-1} + sigma e_t (country-class AR(1));
    conc (any dgp)   : if given, overdispersion via p_ct ~ Dirichlet(conc * p) before
                       the multinomial draw (a Dirichlet-multinomial).
    """
    n_real = D['n']
    rid, nreg = D['rid'], D['nreg']
    C, T, K = n_real.shape
    N = n_real.sum(-1).astype(int)
    sim = np.zeros_like(n_real)
    B = np.zeros((C, K))
    d_prev = np.zeros((C, K))
    u = np.zeros((C, K))
    for t in range(T):
        if dgp == 'model':
            R = np.zeros((nreg, K))
            np.add.at(R, rid, B)
            G = B.sum(0)
            gs = (G + 1.0) / (G.sum() + K)
            pis = (R + kappa_g * gs[None]) / (R.sum(-1, keepdims=True) + kappa_g)
            b = (B + alpha * pis[rid]) / (B.sum(-1, keepdims=True) + alpha)
            p = predict(model, theta, b, d_prev)
        elif dgp == 'stationary':
            p = stat_share
        elif dgp == 'campaign':
            u = psi * u + sigma * rng.standard_normal((C, K))
            p = _softmax(np.log(stat_share) + u)
        else:
            raise ValueError(dgp)
        p = np.clip(p, 1e-12, None)
        p = p / p.sum(-1, keepdims=True)
        for c in np.where(N[:, t] > 0)[0]:
            pc = p[c] if conc is None else rng.dirichlet(conc * p[c] + 1e-9)
            sim[c, t] = rng.multinomial(N[c, t], pc / pc.sum())
        if dgp == 'model':
            s = (sim[:, t] + alpha * b) / (N[:, t][:, None] + alpha)
            d_prev = np.log(s) - np.log(b)
            B = rho * B + sim[:, t]
    return sim
