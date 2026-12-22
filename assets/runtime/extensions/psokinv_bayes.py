#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
psokinv_bayes.py
================
Bayesian nonlinear parameter inversion on top of psokinv.py.

Reuses ``psokinv.Inversion`` as an *untouched* black-box forward engine
(Okada Green's functions + bounded least-squares slip marginalization),
adds a Gaussian likelihood and a uniform box prior, and samples the
posterior with a dependency-free affine-invariant ensemble sampler
(Goodman & Weare 2010 "stretch move" -- the algorithm behind emcee).

Why this is a light change
--------------------------
``Inversion.obj_batch(X)`` already evaluates the weighted L2 data misfit
for a whole swarm of candidate geometry vectors in one GPU/CPU batch
(see psokinv.py). An ensemble MCMC sampler's walkers are exactly such a
swarm, so the batched forward engine is reused verbatim; only the
optimizer (PSO + simplex) is swapped for a sampler.

Model
-----
    p(theta | d)  propto  p(d | theta) p(theta)

    p(d | theta) = N(d | G(theta) s(theta), sigma^2 W^-1)
                   (slip s marginalized analytically by the BVLS solve
                    inside obj_batch -> "profile" likelihood)

    p(theta)     = Uniform(lb, ub)   (the cfg scamin/scamax bounds)

``sigma`` is the absolute data noise (m). The moment-magnitude constraint
(_mwflag in obj_batch) is folded into the likelihood as a soft prior,
exactly as the deterministic chain does; keep MagnCons inactive for a
pure likelihood.

Usage
-----
    python psokinv_bayes.py <cfg> [--sigma M] [--nwalkers N] [--nsteps N]
            [--burnin N] [--thin N] [--seed N] [--batch N] [--outdir DIR]
            [--map-inp FILE] [--resume] [--force] [--no-plot] [--quiet]
            [--report-every N]

Outputs (in <outdir> or <cfgdir>/result):
    <outbase>_posterior.npz        chain / lnprob / flat samples / sigma
    <outbase>_posterior_summary.txt  MAP + percentiles + diagnostics
    <outbase>_corner.png|.svg       parameter-space corner plot
    <outbase>_mcmc_ckpt.npz         checkpoint (resume with --resume)
"""
import os
import sys
import time
import argparse

import numpy as np

import psokinv
import psmest as P
from psokinv import Inversion


# ----------------------------------------------------------------------
# parameter naming
# ----------------------------------------------------------------------
PARAM_NAMES = ['x(km)', 'y(km)', 'strike(deg)', 'dip(deg)', 'depth(km)',
               'width(km)', 'length(km)', 'ss(m)', 'ds(m)', 'ts(m)']


def param_labels(inv):
    """Human-readable label for each inverted parameter (in index order)."""
    nf = inv.fpara0.shape[0]
    labels = []
    for k in inv.index:
        r = int(k) % nf          # fault row
        c = int(k) // nf         # fpara column
        base = PARAM_NAMES[c]
        labels.append(base if nf == 1 else 'F%d.%s' % (r + 1, base))
    return labels


# ----------------------------------------------------------------------
# likelihood / prior on top of Inversion
# ----------------------------------------------------------------------
class BayesInversion(Inversion):
    """Inversion + batched log-likelihood/prior/posterior."""

    def __init__(self, info, cfgdir, batch=64, sigma=None):
        super().__init__(info, cfgdir, batch=batch)
        self.ndim = len(self.index)
        self.sigma = sigma
        self.W = None            # VCM whitening operator (W^T W = C^-1)

    # ---- VCM ---------------------------------------------------------
    def set_vcm(self, W):
        """Attach a whitening operator W (N x N) with W^T W = C^-1.

        Once set, the likelihood uses the generalized misfit
        chi2 = r^T C^-1 r = ||W r||^2 (no extra sigma; C carries the
        absolute noise scale). W replaces the per-dataset diagonal weights.
        """
        W = np.asarray(W, float)
        if W.shape[0] != self.D.size:
            raise ValueError('whitening matrix %s does not match %d data '
                             'points' % (W.shape, self.D.size))
        self.W = W

    # ---- prior -------------------------------------------------------
    def log_prior(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        lo, hi = self.scale[:, 0][None, :], self.scale[:, 1][None, :]
        inside = np.all((X >= lo) & (X <= hi), axis=1)
        return np.where(inside, 0.0, -np.inf)

    # ---- likelihood --------------------------------------------------
    def log_like(self, X, sigma):
        """Gaussian log-likelihood from the batched misfit (slip marginalized).

        Without VCM: chi2 = ||W_diag (d - G s)||^2 / sigma^2 (psokinv
        objective + a scalar noise). With VCM: chi2 = r^T C^-1 r, already
        absolute, so sigma is ignored (reported up to a constant).
        """
        X = np.atleast_2d(np.asarray(X, float))
        vobj = self.obj_batch(X)
        chi2 = np.minimum(vobj ** 2, 1e100)          # guard the 1e200 sentinel
        n = self.D.size
        if self.W is not None:
            return -0.5 * chi2
        return -0.5 * chi2 / sigma ** 2 - 0.5 * n * np.log(2.0 * np.pi * sigma ** 2)

    # ---- posterior ---------------------------------------------------
    def log_prob(self, X, sigma):
        X = np.atleast_2d(np.asarray(X, float))
        lp = self.log_prior(X)
        ok = np.isfinite(lp)
        out = np.full(X.shape[0], -1e30, dtype=float)   # finite "reject" value
        if ok.any():
            ll = self.log_like(X[ok], sigma)
            ll = np.where(np.isfinite(ll), ll, -1e30)
            out[ok] = lp[ok] + ll
        return out

    def estimate_sigma(self, xmap):
        """Plug-in noise scale: reduced chi2 == 1 at a reference model."""
        vobj = float(self.obj_batch(np.atleast_2d(xmap))[0])
        n = max(self.D.size, 1)
        return float(np.sqrt(vobj ** 2 / n))

    # ---- VCM-weighted generalized least squares (overrides Inversion) --
    def _lsq_vobj(self, A3, tf):
        """Whiten A and d by W, then solve the BVLS slip problem and return
        the generalized misfit. Without a VCM, defer to the parent."""
        if self.W is None:
            return super()._lsq_vobj(A3, tf)
        n, md, S = A3.shape
        m = self.m
        A3w = np.einsum('pn,nms->pms', self.W, A3)     # W A  (N, md, S)
        Dw = self.W @ self.D                           # W d  (N,)
        AA = np.einsum('nks,nls->kls', A3w, A3w)       # A^T C^-1 A
        DD = np.einsum('nms,n->ms', A3w, Dw)           # A^T C^-1 d
        vobj = np.zeros(S)
        xs = np.zeros((S, md))
        ok = np.zeros(S, bool)
        for s in range(S):
            if np.linalg.matrix_rank(AA[:, :, s]) >= m:
                xs[s, :], _, _ = P.cgls_bvls(AA[:, :, s], DD[:, s],
                                             self.lb, self.ub)
                ok[s] = True
        bad = ~ok
        if bad.any():
            vobj[bad] = 1e200
        if ok.any():
            res = Dw[:, None] - np.einsum('nms,sm->ns', A3w, xs[ok])
            vobj[ok] = np.sqrt((res ** 2).sum(axis=0))
            vobj[ok] *= self._mwflag(tf[ok])
        vobj[np.isinf(vobj)] = 1e200
        return vobj


# ----------------------------------------------------------------------
# affine-invariant ensemble sampler (Goodman & Weare 2010 stretch move)
# ----------------------------------------------------------------------
class EnsembleSampler:
    """Dependency-free affine-invariant ensemble sampler.

    log_prob_fn(X (n, d)) -> (n,) vector of log posterior values.
    """

    def __init__(self, log_prob_fn, ndim, nwalkers, rng=None, a=2.0):
        self.log_prob_fn = log_prob_fn
        self.ndim = int(ndim)
        self.nwalkers = int(nwalkers)
        self.rng = rng if rng is not None else np.random.RandomState()
        self.a = float(a)

    def _stretch_step(self, X, logp):
        n, d = X.shape
        # partner: uniform over the n-1 other walkers (never itself)
        j = (np.arange(n) + self.rng.randint(1, n, size=n)) % n
        # z ~ g(z) propto z^-1/2 on [1/a, a]
        z = ((self.a - 1.0) * self.rng.rand(n) + 1.0) ** 2 / self.a
        Y = X[j] + z[:, None] * (X - X[j])
        logpY = self.log_prob_fn(Y)
        log_acc = (d - 1.0) * np.log(z) + logpY - logp
        acc = np.log(self.rng.rand(n)) < log_acc
        X = X.copy()
        X[acc] = Y[acc]
        logp = logp.copy()
        logp[acc] = logpY[acc]
        return X, logp, float(acc.mean())

    def sample(self, p0, nsteps, report_every=1, quiet=False, callback=None):
        X = np.asarray(p0, float).copy()
        assert X.shape[0] == self.nwalkers and X.shape[1] == self.ndim
        logp = self.log_prob_fn(X)
        chain = np.zeros((nsteps, self.nwalkers, self.ndim))
        lnprob = np.zeros((nsteps, self.nwalkers))
        accept = np.zeros(nsteps)
        t0 = time.time()
        for step in range(nsteps):
            X, logp, acc = self._stretch_step(X, logp)
            chain[step] = X
            lnprob[step] = logp
            accept[step] = acc
            if (not quiet) and ((step + 1) % report_every == 0 or step == 0):
                el = time.time() - t0
                rate = (step + 1) / el if el > 0 else 0.0
                print('  step %5d/%d  MAP lnP=%9.2f  median lnP=%9.2f  '
                      'accept=%5.1f%%  %5.1f step/s'
                      % (step + 1, nsteps, logp.max(), np.median(logp),
                         100.0 * acc, rate))
            if callback is not None:
                callback(step, X, logp, acc)
        return chain, lnprob, accept


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def init_walkers(rng, nwalkers, x0, lb, ub, frac_prior=0.4):
    """Seed walkers: a fraction uniform over the prior, the rest in a small
    Gaussian ball around x0 (clipped to bounds)."""
    ndim = lb.size
    p0 = np.empty((nwalkers, ndim))
    nprior = int(round(nwalkers * frac_prior))
    if nprior > 0:
        p0[:nprior] = rng.rand(nprior, ndim) * (ub - lb) + lb
    ball = 0.02 * (ub - lb)
    for k in range(nprior, nwalkers):
        p = np.asarray(x0, float) + rng.randn(ndim) * ball
        p0[k] = np.clip(p, lb, ub)
    return p0


def autocorr1(x):
    """Lag-1 autocorrelation of a centered 1-d chain."""
    x = np.asarray(x, float)
    if x.size < 3:
        return 0.0
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom == 0:
        return 0.0
    return float(np.dot(x[:-1], x[1:]) / denom)


# ----------------------------------------------------------------------
# posterior summary + plotting
# ----------------------------------------------------------------------
def summarize(flat, flat_lnp, labels, accept, outfile, sigma):
    ndim = flat.shape[1]
    pct = np.percentile(flat, [2.5, 16.0, 50.0, 84.0, 97.5], axis=0)
    imap = int(np.argmax(flat_lnp))
    xmap = flat[imap]
    ac1 = np.array([autocorr1(flat[:, k]) for k in range(ndim)])
    lines = []
    lines.append('PSOKINV Bayesian posterior summary')
    lines.append('=' * 72)
    lines.append('sigma (data noise, m)      : %g' % sigma)
    lines.append('samples (after burnin/thin): %d' % flat.shape[0])
    lines.append('acceptance (mean)          : %.1f %%'
                 % (100.0 * float(accept.mean())))
    lines.append('MAP log-posterior          : %.3f' % flat_lnp[imap])
    lines.append('')
    lines.append('%-14s %10s %10s %10s %10s %10s %10s %10s'
                 % ('parameter', 'MAP', 'median', 'p2.5', 'p16', 'p84',
                    'p97.5', 'std'))
    lines.append('-' * 72)
    for k in range(ndim):
        lines.append('%-14s %10.4g %10.4g %10.4g %10.4g %10.4g %10.4g %10.4g'
                     % (labels[k], xmap[k], pct[2, k], pct[0, k], pct[1, k],
                        pct[3, k], pct[4, k], flat[:, k].std()))
    lines.append('-' * 72)
    lines.append('lag-1 autocorrelation (rough mixing diagnostic):')
    for k in range(ndim):
        lines.append('  %-14s %8.3f' % (labels[k], ac1[k]))
    lines.append('  %-14s %8.3f' % ('mean', ac1.mean()))
    text = '\n'.join(lines) + '\n'
    with open(outfile, 'w') as fid:
        fid.write(text)
    print('\n' + text)
    return dict(map=xmap, pct=pct)


def plot_corner(labels, flat, outfile):
    """Parameter-space corner plot. matplotlib PNG if available, else a
    dependency-free SVG (always works)."""
    base = os.path.splitext(outfile)[0]
    try:
        _plot_mpl(labels, flat, base + '.png')
        print('corner plot (matplotlib): %s.png' % base)
        return base + '.png'
    except Exception as e:
        print('matplotlib unavailable (%s); writing SVG fallback.' % e)
        svg = _svg_corner(labels, flat)
        with open(base + '.svg', 'w') as fid:
            fid.write(svg)
        print('corner plot (SVG): %s.svg' % base)
        return base + '.svg'


def _plot_mpl(labels, flat, outfile):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ndim = flat.shape[1]
    fig, axes = plt.subplots(ndim, ndim, figsize=(2.4 * ndim, 2.4 * ndim))
    for i in range(ndim):
        for j in range(ndim):
            ax = axes[i][j] if ndim > 1 else axes
            if j > i:
                ax.axis('off')
                continue
            if i == j:
                ax.hist(flat[:, i], bins=30, color='#3a6ea5')
                ax.axvline(np.median(flat[:, i]), color='k', lw=0.8)
            else:
                ax.hist2d(flat[:, j], flat[:, i], bins=30, cmap='Blues')
            if j == 0 or i == j:
                ax.set_ylabel(labels[i], fontsize=8)
            else:
                ax.set_yticks([])
            if i == ndim - 1:
                ax.set_xlabel(labels[j], fontsize=8)
            else:
                ax.set_xticks([])
            ax.tick_params(labelsize=6)
    plt.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _svg_corner(labels, flat, nbins=20, cell=150, margin=70):
    """Dependency-free SVG corner plot (diagonal histograms, 2-d density)."""
    ndim = flat.shape[1]
    W = margin + ndim * cell + margin
    H = margin + ndim * cell + margin
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
             'font-family="sans-serif">' % (W, H)]
    parts.append('<rect width="%d" height="%d" fill="white"/>' % (W, H))

    # 2-d density colormap (white -> steel blue)
    def col(v):
        r = int(255 * (1.0 - 0.85 * v))
        g = int(255 * (1.0 - 0.40 * v))
        return 'rgb(%d,%d,255)' % (r, g)

    for i in range(ndim):
        lo_i, hi_i = flat[:, i].min(), flat[:, i].max()
        if hi_i == lo_i:
            hi_i = lo_i + 1.0
        # diagonal: 1-d histogram
        cnt, edges = np.histogram(flat[:, i], bins=nbins,
                                  range=(lo_i, hi_i))
        cmax = cnt.max() if cnt.max() > 0 else 1
        x0 = margin + i * cell
        y0 = margin + i * cell
        bw = cell / nbins
        for b in range(nbins):
            h = (cnt[b] / cmax) * cell
            if h > 0:
                parts.append('<rect x="%.2f" y="%.2f" width="%.2f" '
                             'height="%.2f" fill="#3a6ea5"/>'
                             % (x0 + b * bw, y0 + cell - h, bw - 0.5, h))
        parts.append('<rect x="%d" y="%d" width="%d" height="%d" '
                     'fill="none" stroke="#888"/>' % (x0, y0, cell, cell))
        # label + range
        parts.append('<text x="%.2f" y="%.2f" font-size="13">%s</text>'
                     % (x0 + 4, y0 - 8, labels[i]))
        parts.append('<text x="%.2f" y="%.2f" font-size="10" fill="#555">'
                     '[%.3g, %.3g]</text>'
                     % (x0 + 4, y0 + cell + 16, lo_i, hi_i))

        # lower triangle: 2-d density
        for j in range(i):
            lo_j, hi_j = flat[:, j].min(), flat[:, j].max()
            if hi_j == lo_j:
                hi_j = lo_j + 1.0
            H2, xe, ye = np.histogram2d(flat[:, j], flat[:, i], bins=16,
                                        range=[[lo_j, hi_j], [lo_i, hi_i]])
            hmax = H2.max() if H2.max() > 0 else 1
            x0j = margin + j * cell
            y0i = margin + i * cell
            bwj = cell / 16
            bhi = cell / 16
            for bj in range(16):
                for bi in range(16):
                    if H2[bj, bi] <= 0:
                        continue
                    v = float(np.log1p(H2[bj, bi]) / np.log1p(hmax))
                    parts.append('<rect x="%.2f" y="%.2f" width="%.2f" '
                                 'height="%.2f" fill="%s"/>'
                                 % (x0j + bj * bwj, y0i + (15 - bi) * bhi,
                                    bwj - 0.4, bhi - 0.4, col(v)))
            parts.append('<rect x="%d" y="%d" width="%d" height="%d" '
                         'fill="none" stroke="#888"/>'
                         % (x0j, y0i, cell, cell))

    parts.append('</svg>')
    return '\n'.join(parts)


# ----------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------
def run_bayes(cfgfile, sigma=None, nwalkers=None, nsteps=2000, burnin=None,
              thin=1, seed=20261107, batch=64, outdir=None, map_inp=None,
              resume=False, force=False, plot=True, quiet=False,
              report_every=1, tag='', vcm=None):
    cfgdir = os.path.dirname(os.path.abspath(cfgfile))
    info = psokinv.read_config(cfgfile)
    if info is None:
        return 1
    inv = BayesInversion(info, cfgdir, batch=batch)
    ndim = inv.ndim
    nwalkers = nwalkers or max(16, 4 * ndim)
    burnin = nsteps // 2 if burnin is None else burnin
    savedir = outdir if outdir else os.path.join(cfgdir, info['mcsave'])
    if not os.path.isdir(savedir):
        os.makedirs(savedir)

    # ---- VCM (spatially correlated InSAR noise) ----
    vcm_sigma = None
    if vcm:
        z = np.load(vcm)
        if 'W' in z:
            W = z['W']
        elif 'C' in z:
            import insar_vcm
            W, _ = insar_vcm.whitening(z['C'])
        else:
            sys.exit('vcm file has neither W nor C: %s' % vcm)
        inv.set_vcm(W)
        if 'sill' in z:
            vcm_sigma = float(np.sqrt(z['sill']))
        print('VCM loaded from %s (whitening W=%s)' % (vcm, W.shape))
        tag = tag + '_vcm'

    outbase = os.path.splitext(os.path.basename(cfgfile))[0] + tag
    labels = param_labels(inv)
    rng = np.random.RandomState(seed)

    final_npz = os.path.join(savedir, '%s_posterior.npz' % outbase)
    ckpt_npz = os.path.join(savedir, '%s_mcmc_ckpt.npz' % outbase)

    if os.path.exists(final_npz) and not force and not resume:
        print('posterior already exists: %s (--force to redo)' % final_npz)
        z = np.load(final_npz)
        flat, flat_lnp = z['flat'], z['flat_lnp']
        accept = z['accept']
        sigma_used = float(z['sigma'])
    else:
        # ---- warm start / sigma ----
        lb, ub = inv.scale[:, 0], inv.scale[:, 1]
        if map_inp is not None and os.path.exists(map_inp):
            x0 = np.loadtxt(map_inp).ravel()
            x0 = np.clip(x0, lb, ub)
            print('warm start from %s' % map_inp)
        else:
            x0 = 0.5 * (lb + ub)
            print('warm start: prior centre (no MAP given)')
        if vcm:
            # VCM carries the absolute noise scale; sigma is irrelevant
            sigma_eff = 1.0
            sigma_used = vcm_sigma if vcm_sigma is not None else 1.0
        else:
            if sigma is None:
                vobj0 = inv.obj_batch(np.atleast_2d(x0))
                sigma = float(np.sqrt((float(vobj0.min()) ** 2)
                                      / max(inv.D.size, 1)))
                print('sigma: plug-in estimate = %.4g m (use --sigma to fix)'
                      % sigma)
            sigma_eff = sigma
            sigma_used = sigma

        if vcm:
            print('Bayesian inversion: %d params, %d walkers, %d steps, '
                  'burnin=%d, thin=%d, VCM weighting (eff sigma=%.4g m)'
                  % (ndim, nwalkers, nsteps, burnin, thin, sigma_used))
        else:
            print('Bayesian inversion: %d params, %d walkers, %d steps, '
                  'burnin=%d, thin=%d, sigma=%.4g m'
                  % (ndim, nwalkers, nsteps, burnin, thin, sigma_used))
        print('parameters:', ', '.join(labels))
        print('bounds:')
        for k in range(ndim):
            print('  %-14s [%.4g, %.4g]' % (labels[k], lb[k], ub[k]))

        sampler = EnsembleSampler(lambda X: inv.log_prob(X, sigma_eff),
                                  ndim, nwalkers, rng)

        if resume and os.path.exists(ckpt_npz):
            c = np.load(ckpt_npz)
            X = c['X']
            logp = c['logp']
            done = int(c['done'])
            chain = c['chain']
            lnprob = c['lnprob']
            accept_hist = list(c['accept'][:done])
            print('resumed from step %d / %d' % (done, nsteps))
        else:
            X = init_walkers(rng, nwalkers, x0, lb, ub)
            logp = inv.log_prob(X, sigma_eff)
            done = 0
            chain = np.zeros((nsteps, nwalkers, ndim))
            lnprob = np.zeros((nsteps, nwalkers))
            accept_hist = []

        ckpt_every = max(1, min(200, nsteps // 10))
        t0 = time.time()
        for step in range(done, nsteps):
            X, logp, acc = sampler._stretch_step(X, logp)
            chain[step] = X
            lnprob[step] = logp
            accept_hist.append(acc)
            if (not quiet) and ((step + 1) % report_every == 0 or step == 0):
                el = time.time() - t0
                rate = (step + 1 - done) / el if el > 0 else 0.0
                print('  step %5d/%d  MAP lnP=%9.2f  accept=%5.1f%%  '
                      '%5.1f step/s'
                      % (step + 1, nsteps, logp.max(), 100.0 * acc, rate))
            if (step + 1) % ckpt_every == 0 or step + 1 == nsteps:
                np.savez(ckpt_npz, X=X, logp=logp, chain=chain,
                         lnprob=lnprob, done=step + 1,
                         accept=np.array(accept_hist))
        accept = np.array(accept_hist)

        flat = chain[burnin::thin].reshape(-1, ndim)
        flat_lnp = lnprob[burnin::thin].reshape(-1)
        np.savez(final_npz, chain=chain, lnprob=lnprob, flat=flat,
                 flat_lnp=flat_lnp, accept=accept,
                 sigma=sigma_used, labels=np.array(labels),
                 index=np.array(inv.index))
        if os.path.exists(ckpt_npz):
            os.remove(ckpt_npz)

    summary_path = os.path.join(savedir, '%s_posterior_summary.txt' % outbase)
    res = summarize(flat, flat_lnp, labels, accept, summary_path, sigma_used)
    if plot:
        plot_corner(labels, flat, os.path.join(savedir,
                                               '%s_corner.png' % outbase))
    print('posterior samples: %s' % final_npz)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='psokinv_bayes.py',
        description='Bayesian nonlinear fault-geometry inversion '
                    '(MCMC on top of psokinv.Inversion).')
    ap.add_argument('cfg', help='PSOKINV config file')
    ap.add_argument('--sigma', type=float, default=None,
                    help='data noise std (m); default: plug-in estimate '
                         '(ignored with --vcm)')
    ap.add_argument('--vcm', default=None,
                    help='VCM/whitening file from insar_vcm.py (W or C); '
                         'uses chi2 = r^T C^-1 r for correlated noise')
    ap.add_argument('--nwalkers', type=int, default=None)
    ap.add_argument('--nsteps', type=int, default=2000)
    ap.add_argument('--burnin', type=int, default=None)
    ap.add_argument('--thin', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261107)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--map-inp', default=None,
                    help='warm-start MAP file (initialONE.inp / PSO result)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--report-every', type=int, default=1)
    ap.add_argument('--tag', default='')
    args = ap.parse_args(argv)
    return run_bayes(args.cfg, sigma=args.sigma, nwalkers=args.nwalkers,
                     nsteps=args.nsteps, burnin=args.burnin, thin=args.thin,
                     seed=args.seed, batch=args.batch, outdir=args.outdir,
                     map_inp=args.map_inp, resume=args.resume,
                     force=args.force, plot=not args.no_plot,
                     quiet=args.quiet, report_every=args.report_every,
                     tag=args.tag, vcm=args.vcm)


if __name__ == '__main__':
    sys.exit(main())
