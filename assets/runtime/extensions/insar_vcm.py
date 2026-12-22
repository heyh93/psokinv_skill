#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
insar_vcm.py — estimate an InSAR noise variance-covariance matrix (VCM)
=======================================================================
InSAR noise is spatially correlated (atmospheric turbulence, orbital
errors, unmodeled phase). A diagonal (per-point) weight therefore
misstates the information content of the data. This module estimates the
noise covariance from a set of *residuals* (far-field pixels, or
observation - preliminary model) by fitting an exponential covariance
model to the empirical semivariogram, builds the dense VCM ``C`` for the
given points, and factorizes it into a whitening operator ``W`` with

    W^T W = C^-1      (C = L L^T,  W = L^-1)

so that the generalized misfit becomes

    chi2 = r^T C^-1 r = ||W r||^2,     r = d - G m.

Model
-----
    C_ij = sigma_s^2 * exp(-r_ij / a) + sigma_n^2 * delta_ij

    gamma(h) = sigma_n^2 + sigma_s^2 * (1 - exp(-h / a))     (semivariogram)

    sigma_s^2 : correlated (smooth) noise variance [m^2]
    sigma_n^2 : white (phase) noise variance          [m^2]
    a         : correlation length                   [km]

The VCM is dense; this is appropriate for the downsampled point sets used
by PSOKINV (N up to a few thousand). For very large N, replace the dense
C by a sparse-precision operator (see Notes).

Usage
-----
    python insar_vcm.py residuals.txt --out vcm.npz --nbins 30 --plot
    # residuals.txt : whitespace columns  x(km) y(km) res(m)

    python psokinv_bayes.py synth.cfg --vcm vcm.npz

Outputs (vcm.npz): C (N,N), W (N,N), x, y, sigma_s2, sigma_n2, a, sill,
and the semivariogram (h_bin, g_emp, g_fit).

Notes
-----
- Residuals should be *noise*, i.e. deformation-free: use far-field
  pixels or obs - (preliminary model). Do not include the coseismic signal.
- ``x``, ``y`` are in km (PSOKINV convention); ``res`` in m; ``C`` in m^2.
- The white-noise component (nugget) keeps C well-conditioned; a tiny
  fitted nugget is augmented with a jitter before factorization (reported).
"""
import os
import sys
import argparse

import numpy as np


# ----------------------------------------------------------------------
# empirical semivariogram
# ----------------------------------------------------------------------
def empirical_semivariogram(x, y, res, nbins=30, max_dist=None,
                            max_pairs=200000, seed=0):
    """Bin-averaged semivariogram gamma(h) = 0.5 * mean[(r_i - r_j)^2]."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    res = np.asarray(res, float).ravel()
    N = x.size
    if max_dist is None:
        max_dist = 0.5 * np.hypot(x.max() - x.min(), y.max() - y.min())
    rng = np.random.RandomState(seed)
    if N * (N - 1) // 2 > max_pairs:
        i = rng.randint(0, N, max_pairs)
        j = rng.randint(0, N, max_pairs)
        ok = i != j
        i, j = i[ok], j[ok]
    else:
        i, j = np.triu_indices(N, 1)
    h = np.hypot(x[i] - x[j], y[i] - y[j])
    v = 0.5 * (res[i] - res[j]) ** 2
    keep = h <= max_dist
    h, v = h[keep], v[keep]
    edges = np.linspace(0.0, max_dist, nbins + 1)
    idx = np.clip(np.digitize(h, edges) - 1, 0, nbins - 1)
    h_bin = np.array([h[idx == b].mean() if (idx == b).any() else
                      0.5 * (edges[b] + edges[b + 1]) for b in range(nbins)])
    g_bin = np.array([v[idx == b].mean() if (idx == b).any() else np.nan
                      for b in range(nbins)])
    return h_bin, g_bin


# ----------------------------------------------------------------------
# exponential covariance fit
# ----------------------------------------------------------------------
def fit_exponential_variogram(h, g, sill, ngrid=80):
    """Fit gamma(h) = nugget + (sill-nugget)*(1-exp(-h/a)).

    Returns (sigma_s2, a, sigma_n2).
    """
    h = np.asarray(h, float)
    g = np.asarray(g, float)
    ok = np.isfinite(g) & (h > 0)
    h, g = h[ok], g[ok]
    if h.size == 0 or sill <= 0:
        return float(sill), 1.0, 0.0
    nug_grid = np.linspace(0.0, 0.9 * sill, ngrid)
    a_lo = max(h.min() * 0.5, 1e-3)
    a_hi = max(h.max() * 2.0, a_lo * 10.0)
    a_grid = np.logspace(np.log10(a_lo), np.log10(a_hi), ngrid)
    best = (np.inf, (0.0, 1.0))
    for nug in nug_grid:
        s2 = sill - nug
        for a in a_grid:
            model = nug + s2 * (1.0 - np.exp(-h / a))
            err = float(np.sum((model - g) ** 2))
            if err < best[0]:
                best = (err, (nug, a))
    nug, a = best[1]
    return float(max(sill - nug, 0.0)), float(a), float(nug)


# ----------------------------------------------------------------------
# VCM build + whitening
# ----------------------------------------------------------------------
def build_vcm(x, y, sigma_s2, a, sigma_n2):
    """Dense covariance C_ij = sigma_s2 exp(-r_ij/a) + sigma_n2 delta_ij."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    N = x.size
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    return sigma_s2 * np.exp(-d / a) + sigma_n2 * np.eye(N)


def whitening(C, jitter=None):
    """W = L^-1 (L from Cholesky of C) so that W^T W = C^-1.

    A tiny jitter keeps a smooth (near-singular) covariance invertible.
    """
    C = np.asarray(C, float)
    n = C.shape[0]
    if jitter is None:
        jitter = 1e-6 * np.trace(C) / max(n, 1)
    j = float(jitter)
    for _ in range(12):
        try:
            L = np.linalg.cholesky(C + j * np.eye(n))
            W = np.linalg.solve(L, np.eye(n))
            return W, j
        except np.linalg.LinAlgError:
            j *= 10.0
    raise RuntimeError('VCM not positive definite even with jitter')


def estimate_vcm(x, y, res, nbins=30, max_pairs=200000, seed=0):
    """One-call VCM estimation. Returns a dict with C, W, params, variogram."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    res = np.asarray(res, float).ravel()
    sill = float(np.var(res, ddof=1)) if res.size > 1 else 0.0
    h_bin, g_bin = empirical_semivariogram(x, y, res, nbins,
                                           max_pairs=max_pairs, seed=seed)
    sigma_s2, a, sigma_n2 = fit_exponential_variogram(h_bin, g_bin, sill)
    C = build_vcm(x, y, sigma_s2, a, sigma_n2)
    W, jitter = whitening(C)
    g_fit = sigma_n2 + sigma_s2 * (1.0 - np.exp(-h_bin / a))
    return dict(C=C, W=W, x=x, y=y, res=res,
                sigma_s2=sigma_s2, sigma_n2=sigma_n2, a=a, sill=sill,
                jitter=jitter, h_bin=h_bin, g_emp=g_bin, g_fit=g_fit)


# ----------------------------------------------------------------------
# variogram plot (matplotlib PNG or dependency-free SVG)
# ----------------------------------------------------------------------
def plot_variogram(r, outbase):
    try:
        _plot_variogram_mpl(r, outbase + '.png')
        return outbase + '.png'
    except Exception as e:
        print('matplotlib unavailable (%s); writing SVG fallback.' % e)
        svg = _svg_variogram(r)
        with open(outbase + '.svg', 'w') as fid:
            fid.write(svg)
        return outbase + '.svg'


def _plot_variogram_mpl(r, outfile):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h, g, gf = r['h_bin'], r['g_emp'], r['g_fit']
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(h, g, 'o', ms=5, color='#3a6ea5', label='empirical')
    ax.plot(h, gf, '-', color='#c0392b', lw=2, label='exponential fit')
    ax.set_xlabel('distance h (km)')
    ax.set_ylabel('semivariogram gamma(h) (m^2)')
    ax.set_title(r'InSAR noise semivariogram' + '\n'
                 r'$\sigma_s^2$=%.3g m^2  $\sigma_n^2$=%.3g m^2  a=%.3g km'
                 % (r['sigma_s2'], r['sigma_n2'], r['a']))
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def _svg_variogram(r, W=700, H=480, margin=60):
    h, g, gf = r['h_bin'], r['g_emp'], r['g_fit']
    ok = np.isfinite(g)
    h, g = h[ok], g[ok]
    hmax = max(h.max(), 1e-9)
    gmax = max(np.nanmax(g), np.nanmax(gf), 1e-12)
    def px(hh):
        return margin + hh / hmax * (W - 2 * margin)
    def py(gg):
        return H - margin - gg / gmax * (H - 2 * margin)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
             'font-family="sans-serif">' % (W, H)]
    parts.append('<rect width="%d" height="%d" fill="white"/>' % (W, H))
    # axes
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#000"/>'
                 % (margin, H - margin, W - margin, H - margin))
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#000"/>'
                 % (margin, H - margin, margin, margin))
    # fitted curve
    pts = ' '.join('%.1f,%.1f' % (px(hh), py(gg)) for hh, gg in zip(h, gf))
    parts.append('<polyline points="%s" fill="none" stroke="#c0392b" '
                 'stroke-width="2"/>' % pts)
    # empirical points
    for hh, gg in zip(h, g):
        parts.append('<circle cx="%.1f" cy="%.1f" r="3" fill="#3a6ea5"/>'
                     % (px(hh), py(gg)))
    parts.append('<text x="%d" y="%d" font-size="13">distance h (km)</text>'
                 % (W // 2 - 50, H - 12))
    parts.append('<text x="14" y="%d" font-size="13" '
                 'transform="rotate(-90 14 %d)">gamma(h) (m^2)</text>'
                 % (H // 2, H // 2))
    parts.append('<text x="%d" y="30" font-size="13">InSAR noise semivariogram'
                 ' (a=%.3g km, s_s=%.3g m, s_n=%.3g m)</text>'
                 % (margin, r['a'], np.sqrt(r['sigma_s2']),
                    np.sqrt(r['sigma_n2'])))
    parts.append('</svg>')
    return '\n'.join(parts)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Estimate an InSAR noise VCM from residuals and '
                    'produce a whitening operator (W^T W = C^-1).')
    ap.add_argument('residuals', help='residual file: x(km) y(km) res(m)')
    ap.add_argument('--out', default='vcm.npz')
    ap.add_argument('--nbins', type=int, default=30)
    ap.add_argument('--max-pairs', type=int, default=200000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--plot', action='store_true')
    args = ap.parse_args(argv)

    data = np.loadtxt(args.residuals, ndmin=2)
    if data.shape[1] < 3:
        sys.exit('residual file needs >= 3 columns (x y res)')
    x, y, res = data[:, 0], data[:, 1], data[:, 2]
    r = estimate_vcm(x, y, res, nbins=args.nbins,
                     max_pairs=args.max_pairs, seed=args.seed)

    np.savez(args.out, C=r['C'], W=r['W'], x=r['x'], y=r['y'],
             sigma_s2=r['sigma_s2'], sigma_n2=r['sigma_n2'], a=r['a'],
             sill=r['sill'], jitter=r['jitter'],
             h_bin=r['h_bin'], g_emp=r['g_emp'], g_fit=r['g_fit'])
    print('VCM estimation (%d points):' % x.size)
    print('  total variance (sill)     : %.4g m^2 (std %.4g m)'
          % (r['sill'], np.sqrt(r['sill'])))
    print('  correlated variance       : %.4g m^2 (std %.4g m)'
          % (r['sigma_s2'], np.sqrt(r['sigma_s2'])))
    print('  white-noise variance      : %.4g m^2 (std %.4g m)'
          % (r['sigma_n2'], np.sqrt(r['sigma_n2'])))
    print('  correlation length a      : %.4g km' % r['a'])
    print('  jitter added              : %.4g' % r['jitter'])
    print('  written                   : %s' % args.out)
    if args.plot:
        p = plot_variogram(r, os.path.splitext(args.out)[0] + '_variogram')
        print('  variogram plot            : %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
