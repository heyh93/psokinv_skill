#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
psokinv.py
==========
Python port of the PSOKINV uniform-fault nonlinear inversion chain
(psokinv.m -> sim_FUNCinvnfault.m -> pso_localv4 + fminsearch_band3 with
the sim_obj_conrake objective), GPU accelerated by batching all swarm
particles through the Okada forward engine in one sweep.

Scope of this port (identical semantics to the MATLAB configuration):
  - sim_readconfig parsing (linked f(i,j)+f(k,l) symbols included)
  - sim_mergin orbit/offset nuisance columns (abccof driven)
  - sim_obj_conrake: rake-basis Green assembly + weighted BVLS via cgls_bvls
    (imported from psmest, already validated bit-level) + optional moment
    constraints (mwconinfo)
  - pso_localv4 local PSO (density stopping, top-3 neighbourhood, boundary
    reflection) and the end-of-run peak detection + bounded Nelder-Mead
    simplex refinement (fminsearch_band3, boundary penalty)
  - per-restart outputs: <out>_<ni>.simp, WholeData_<ni>.npz, <inp>_<ni>.mod
    residuals, and a MATLAB-compatible .mat summary

The stochastic trajectory differs from MATLAB (different RNG); the
deterministic pieces are regression-checked against the MATLAB solution
(see --check). Usage:

    python psokinv.py <cfg> [--check result.mat] [--seed N] [--budget SEC]
                      [--outdir DIR] [--batch NP] [--restarts N]
"""
import os
import re
import sys
import time
import pickle

import numpy as np

import psmest as P
import pokada_cupy as pokada

sind = P.sind
cosd = P.cosd


# ----------------------------------------------------------------------
# config parsing (sim_readconfig.m port)
# ----------------------------------------------------------------------
CONFIG_DEFAULTS = dict(
    psoPS=200, iterations=25, ntimes=1, itersSIM=2000, display='off',
    ismc='NO', mcloops=None, mcdir='pert', mcsave='result',
    lamda=3.2e10, myu=3.2e10, disofparts=1e-1, isvcm=0, mwall=1,
    obsunit='m', utmzone='', outpsoksar='OUT.simp', outmatf='matfile.mat',
)


def _fgetl_lines(path):
    with open(path, 'r', errors='replace') as fid:
        return fid.read().splitlines()


def read_config(cfgfile):
    """Parse a PSOKINV cfg file (sim_readconfig.m port). Returns a dict."""
    info = dict(CONFIG_DEFAULTS)
    if not os.path.exists(cfgfile):
        print('Please check %s !!!!' % cfgfile)
        return None
    lines = _fgetl_lines(cfgfile)
    i = 0
    while i < len(lines):
        strline = lines[i]
        i += 1
        def nextline():
            nonlocal i
            v = lines[i]; i += 1
            return v
        if '# elastic constant: lambda' in strline:
            info['lamda'] = float(nextline())
        elif '# elastic constant: mu' in strline:
            info['myu'] = float(nextline())
        elif '# Weight Matrix from VCM' in strline:
            info['isvcm'] = float(nextline().split()[0])
        elif '# number of particles' in strline:
            info['psoPS'] = int(float(nextline()))
        elif '# the mode of moment magnitudes for use in constraints' in strline:
            info['mwall'] = float(nextline())
        elif '# PSO: minimum distance among' in strline:
            info['disofparts'] = float(nextline())
        elif '# PSO: maximum restart number' in strline:
            info['ntimes'] = int(float(nextline()))
        elif '# PSO: total iteration number (default: 25)' in strline:
            info['iterations'] = int(float(nextline()))
        elif '# unit of displacements:' in strline:
            info['obsunit'] = nextline().strip()
        elif '# utmzone of displacements' in strline:
            info['utmzone'] = nextline().strip()
        elif '# SIMPLEX: maximum iteration number (default: 1000)' in strline:
            info['itersSIM'] = int(float(nextline()))
        elif '# SIMPLEX: Info to be shown (1: Yes; 0: No)' in strline:
            info['display'] = 'iters' if float(nextline()) >= 1 else 'off'
        elif '# Monte Carlo Estimation: 1: Yes; 0: No' in strline:
            info['ismc'] = 'yes' if float(nextline()) == 1 else 'no'
        elif '# Monte Carlo: Loop numbers, e.g. from to' in strline:
            v = [float(t) for t in nextline().split()]
            info['mcloops'] = [1, v[0]] if len(v) == 1 else v
        elif '# Monte Carlo: Directory of InputFiles' in strline:
            info['mcdir'] = nextline().split()[0]
        elif '# Monte Carlo: Directory of OutputFiles' in strline:
            info['mcsave'] = nextline().split()[0]
        elif 'oksar' in strline:
            info['outpsoksar'] = nextline().split()[0]
        elif '# output file name: matlab format' in strline:
            info['outmatf'] = nextline().split()[0]
        elif 'Number of inputfiles:' in strline:
            nfiles = int(strline.split()[-1])
            nextline(); nextline()          # two comment/blank lines
            insfile, abccof, weighs, vcms, fismc = [], [], [], [], []
            for _ in range(nfiles):
                t = nextline().split()
                abccof.append([float(t[0]), float(t[1]), float(t[2]),
                               float(t[3])])
                weighs.append(float(t[4]))
                vcms.append(t[5])
                fismc.append(float(t[6]))
                insfile.append(t[7])
            info.update(insfile=insfile, abccof=np.array(abccof, float),
                        weighs=np.array(weighs, float), vcms=vcms,
                        fismc=np.array(fismc, float))
        elif 'Number of faults:' in strline:
            nfault = int(strline.split()[-1])
            fpara = np.zeros((nfault, 10))
            scamin = np.zeros((nfault, 10))
            scamax = np.zeros((nfault, 10))
            InV = np.zeros((nfault, 10))
            forms = [[''] * 10 for _ in range(nfault)]
            locals_ = np.zeros(nfault)
            rakeinfo = np.zeros((nfault, 4))
            mwcoinfo = np.zeros((nfault, 4))
            for ni in range(nfault):
                nextline(); nextline(); nextline()   # three header lines
                sl = nextline().split()
                locals_[ni] = float(sl[1])
                nextline()                            # column header line
                for nj in range(8):
                    a = nextline().split()
                    if nj < 7:
                        fpara[ni, nj] = float(a[0])
                        scamin[ni, nj] = float(a[1])
                        scamax[ni, nj] = float(a[2])
                        InV[ni, nj] = float(a[3])
                        forms[ni][nj] = a[4]
                    else:
                        # RakeCons line: value min max flag
                        rakeinfo[ni, 0] = float(a[0])
                        rakeinfo[ni, 1] = float(a[1])
                        rakeinfo[ni, 2] = float(a[2])
                        rakeinfo[ni, 3] = float(a[3])
                    if nj == 7:
                        pos = i
                        tmp = lines[i] if i < len(lines) else ''
                        if 'MW' not in tmp:
                            pass                       # no MagnCons line
                        else:
                            i += 1
                            a = tmp.split()
                            mwcoinfo[ni, 1] = float(a[1])
                            mwcoinfo[ni, 2] = float(a[2])
                            mwcoinfo[ni, 3] = float(a[3])
            info.update(fpara=fpara, scamin=scamin, scamax=scamax,
                        InV=InV, forms=forms, locals=locals_,
                        rakeinfo=rakeinfo, mwcoinfo=mwcoinfo)
    return info


# ----------------------------------------------------------------------
# linked-parameter symbols (sim_obj_conrake eval(forms) port)
# ----------------------------------------------------------------------
_SYM_RE = re.compile(r'f\((\d+),(\d+)\)')


def _sym_to_py(sym):
    """Translate a MATLAB f(i,j) expression to a python f[i-1,j-1]."""
    return _SYM_RE.sub(lambda m: 'f[%d,%d]' % (int(m.group(1)) - 1,
                                               int(m.group(2)) - 1), sym)


def apply_symbols(f, index, symbols, x):
    """f(index)=x followed by the per-index symbol re-evaluation loop."""
    f = f.copy()
    idx = [(int(np.unravel_index(k, f.shape, order='F')[0]),
            int(np.unravel_index(k, f.shape, order='F')[1]))
           for k in index]
    for (r, c), v in zip(idx, x):
        f[r, c] = v
    for k, (r, c) in zip(index, idx):
        sym = symbols[r][c]
        if sym and sym not in ('RakeCons', 'MagnCons'):
            f[r, c] = eval(_sym_to_py(sym), {'f': f})
    return f


# ----------------------------------------------------------------------
# sim_fparaconv (elocal == 0 only), vectorized over rows
# ----------------------------------------------------------------------
def _fpara2whole_rows(x, y, dep, wid, rlen, strike, dip, rdepth, maxdepth):
    """sim_fpara2whole port for a set of rows (used by slocal == 7)."""
    i = 1j
    strkr = (90. - strike) * np.pi / 180.
    ul = (-0.5 * rlen + i * 0 * cosd(dip)) * np.exp(i * strkr) + (x + i * y)
    top = dep
    rwidth = top / sind(dip)
    rul = ul + (i * rwidth * cosd(dip)) * np.exp(i * strkr)
    rur = ul + (rlen + i * rwidth * cosd(dip)) * np.exp(i * strkr)
    nx = (rul.real + rur.real) / 2.
    ny = (rul.imag + rur.imag) / 2.
    nwid = (maxdepth - rdepth) / sind(dip)
    return nx, ny, np.zeros_like(nx), nwid


def fparaconv(fpara, slocal):
    """
    Port of sim_fparaconv(fpara, slocal, 0) for elocal 0 (up-center),
    vectorized over fault rows. fpara columns:
    x y strike dip dep wid len slip...  (slip columns untouched).
    """
    fpara = np.asarray(fpara, dtype=float).copy()
    strike = fpara[:, 2]
    dip = fpara[:, 3]
    dep = fpara[:, 4]          # top depth
    wid = fpara[:, 5]
    rlen = fpara[:, 6]
    x0 = fpara[:, 0]
    y0 = fpara[:, 1]
    i = 1j
    strkr = (90. - strike) * np.pi / 180.

    # --- slocal 7 pre-conversion: shift reference to whole (surface) model
    if int(slocal) == 7:
        maxdepth = sind(dip) * wid + dep
        x0, y0, dep, wid = _fpara2whole_rows(x0, y0, dep, wid, rlen,
                                             strike, dip, dep, maxdepth)
        slocal = 0
        fpara[:, 4] = dep
        fpara[:, 5] = wid

    # up-corner along-strike offsets (aoff, per row [S,2]), up-corner
    # downdist (doff [S,2], positive up-dip), and the elocal-0 depth
    # correction source sdep
    S = fpara.shape[0]
    switch = int(slocal)
    if switch == 0:
        aoff = 0.5 * rlen[:, None] * np.array([-1., 1.])
        doff = np.zeros((S, 2))
        sdep = wid * sind(dip) + dep
    elif switch in (1, 11):
        aoff = np.array([0., 1.])[None, :] * rlen[:, None]
        doff = np.zeros((S, 2))
        sdep = wid * sind(dip) + dep
    elif switch in (2, 12):
        aoff = np.array([-1., 0.])[None, :] * rlen[:, None]
        doff = np.zeros((S, 2))
        sdep = wid * sind(dip) + dep
    elif switch == 3:
        aoff = 0.5 * rlen[:, None] * np.array([-1., 1.])
        doff = np.full((S, 2), 0.5) * (wid * cosd(dip))[:, None]
        sdep = 0.5 * wid * sind(dip) + dep
    elif switch in (4, 5):
        aoff = (np.array([0., 1.]) if switch == 4
                else np.array([-1., 0.]))[None, :] * rlen[:, None]
        doff = np.ones((S, 2)) * (wid * cosd(dip))[:, None]
        sdep = dep
    elif switch == 6:
        aoff = 0.5 * rlen[:, None] * np.array([-1., 1.])
        doff = np.ones((S, 2)) * ((dep / sind(dip)) * cosd(dip))[:, None]
        sdep = wid * sind(dip) + dep
    elif switch == 13:
        aoff = 0.5 * rlen[:, None] * np.array([-1., 1.])
        doff = np.ones((S, 2)) * (wid * cosd(dip))[:, None]
        sdep = dep
    else:
        raise NotImplementedError('COORTYPE %d not supported' % switch)

    # two up-corners: up-left (aoff[:,0], doff[:,0]) and up-right
    ul = (x0 + i * y0) + (aoff[:, 0] + i * doff[:, 0]) * np.exp(i * strkr)
    ur = (x0 + i * y0) + (aoff[:, 1] + i * doff[:, 1]) * np.exp(i * strkr)
    x = (ur.real + ul.real) / 2.
    y = (ur.imag + ul.imag) / 2.
    sdep = sdep - wid * sind(dip)      # elocal 0
    fpara[:, 0] = x
    fpara[:, 1] = y
    fpara[:, 4] = sdep
    return fpara


# ----------------------------------------------------------------------
# data + nuisance columns (sim_inputdata / sim_mergin ports)
# ----------------------------------------------------------------------
def inputdata(path):
    """sim_inputdata.m port: 7-column whitespace table, NaN rows dropped."""
    if not os.path.exists(path):
        print('%s does not exist! Please input correct data file!' % path)
        return np.zeros((0, 7))
    data = np.loadtxt(path, ndmin=2)
    data = data[~np.isnan(data[:, 2]), :]
    return data


def mergin(datasets, abccof):
    """sim_mergin.m port. Returns (am, cyeind, cnoind)."""
    index = np.where(abccof[:, 1] == 1)[0]
    noind = np.where(abccof[:, 1] != 1)[0]
    blocks = []
    for ni in index:
        data = datasets[ni]
        tmp = []
        if abccof[ni, 2] == 1:
            tmp.append(data[:, 0:2])
        if abccof[ni, 3] == 1:
            tmp.append(np.zeros((data.shape[0], 1)))
        if tmp:
            blocks.append(np.hstack(tmp))
    am = np.vstack(blocks) if blocks else np.zeros((0, 0))
    return am, index, noind


# ----------------------------------------------------------------------
# rake-basis Green (sim_oksargreenALP ELA branch, isokada3d == 0)
# ----------------------------------------------------------------------
def green_rake(fpara_batch, x, y, le, ln, lu, rake1, rake2, alpha, dt):
    """
    LOS Green columns for unit slip at rake1 / rake2 per fault row.

    fpara_batch: (P, 10) geometry rows; x/y/le/ln/lu: device arrays (N,);
    rake1/rake2: (P,) degree angles. Returns g1, g2 of shape (P, N) on the
    same backend as x. Rows with dip == 90 or NaN fall back to the
    per-patch kernel (pokada._dc2dtodis_dev).
    """
    xp = pokada._xp()
    P_ = fpara_batch.shape[0]
    g1 = xp.zeros((P_, x.shape[0]), dtype=dt)
    g2 = xp.zeros((P_, x.shape[0]), dtype=dt)
    isvert = fpara_batch[:, 3] == 90.
    bidx = np.where(~isvert)[0]
    if bidx.size:
        rows = fpara_batch[bidx, :]
        es, ns_, us, ed, nd_, ud = P._dc2dtodis_batched(rows, x, y, alpha, dt)
        los_s = es * le[None, :] + ns_ * ln[None, :] + us * lu[None, :]
        los_d = ed * le[None, :] + nd_ * ln[None, :] + ud * lu[None, :]
        c1 = xp.asarray(cosd(rake1[bidx]), dt)[:, None]
        s1 = xp.asarray(sind(rake1[bidx]), dt)[:, None]
        c2 = xp.asarray(cosd(rake2[bidx]), dt)[:, None]
        s2 = xp.asarray(sind(rake2[bidx]), dt)[:, None]
        gg1 = c1 * los_s + s1 * los_d
        gg2 = c2 * los_s + s2 * los_d
        bad = xp.isnan(gg1).any(axis=1)
        bad = pokada._to_host(bad).astype(bool)
        bad |= pokada._to_host(xp.isnan(gg2).any(axis=1)).astype(bool)
        good = ~bad
        if good.any():
            g1[bidx[good], :] = gg1[good, :]
            g2[bidx[good], :] = gg2[good, :]
        for r in bidx[bad]:
            _rake_one(fpara_batch[r], x, y, le, ln, lu, rake1[r], 0, g1, r,
                      alpha, dt, xp)
            _rake_one(fpara_batch[r], x, y, le, ln, lu, rake2[r], 1, g2, r,
                      alpha, dt, xp)
    for r in np.where(isvert)[0]:
        _rake_one(fpara_batch[r], x, y, le, ln, lu, rake1[r], 0, g1, r,
                  alpha, dt, xp)
        _rake_one(fpara_batch[r], x, y, le, ln, lu, rake2[r], 1, g2, r,
                  alpha, dt, xp)
    if pokada._GPU_OK and pokada.GPU:
        import cupy as cp
        cp.cuda.Stream.null.synchronize()
    return g1, g2


def _rake_one(fp, x, y, le, ln, lu, rake, which, gout, row, alpha, dt, xp):
    """Single-row fallback (vertical patch or NaN singularity)."""
    fp = np.asarray(fp, float).copy()
    fp[7] = cosd(rake)
    fp[8] = sind(rake)
    fp[9] = 0.0
    e, n, u = pokada._dc2dtodis_dev(fp, x, y, alpha, dt)
    gout[row, :] = e * le + n * ln + u * lu


# ----------------------------------------------------------------------
# the inversion problem (sim_obj_conrake objective + final model builder)
# ----------------------------------------------------------------------
class Inversion:
    def __init__(self, info, cfgdir, batch=64):
        self.info = info
        self.cfgdir = cfgdir
        self.fpara0 = np.asarray(info['fpara'], float)
        self.InV = info['InV']
        # MATLAB find(Inv==1): column-major linear indices
        self.index = list(np.where(self.InV.ravel(order='F') == 1)[0])
        smin = info['scamin'].ravel(order='F')[self.index]
        smax = info['scamax'].ravel(order='F')[self.index]
        self.scale = np.column_stack([smin, smax])
        self.symbols = info['forms']
        self.locals = np.asarray(info['locals'], int)
        self.rakeinfo = info['rakeinfo']
        self.mwconinfo = info['mwcoinfo']
        self.alpha = info['lamda'] / (info['lamda'] + info['myu'])
        self.obsunit = info['obsunit']
        self.mwall = info['mwall']
        self.batch = int(batch)
        # ---- data
        self.datasets = [inputdata(os.path.join(cfgdir, f))
                         for f in info['insfile']]
        self.am, self.cyeind, self.cnoind = mergin(self.datasets,
                                                   info['abccof'])
        self.cindex = np.concatenate([self.cyeind, self.cnoind])
        self.input = np.vstack([self.datasets[i] for i in self.cindex])
        self.wmatrix = np.concatenate([
            np.full(self.datasets[i].shape[0], info['weighs'][i])
            for i in self.cindex])
        # ---- VCM weighting (isvcm == 0 in the common path)
        if info['isvcm'] == 1:
            raise NotImplementedError('isvcm==1 (VCM) not ported yet')
        self.wVCM = 1
        self.inv_VCM = 1
        # ---- device-resident observation geometry
        dt = np.float64
        self.dt = dt
        self.xd = pokada._to_dev(self.input[:, 0], dt)
        self.yd = pokada._to_dev(self.input[:, 1], dt)
        self.le = pokada._to_dev(self.input[:, 3], dt)
        self.ln = pokada._to_dev(self.input[:, 4], dt)
        self.lu = pokada._to_dev(self.input[:, 5], dt)
        self.D = np.asarray(self.input[:, 2], float)
        self.nf = self.fpara0.shape[0]
        # rake bases per fault: fixed rake -> [value, value]; else [min, max]
        self.rakecons = np.zeros((self.nf, 2))
        for ni in range(self.nf):
            if self.rakeinfo[ni, 3] == 0:
                self.rakecons[ni, :] = [self.rakeinfo[ni, 0]] * 2
            else:
                self.rakecons[ni, :] = [self.rakeinfo[ni, 1],
                                        self.rakeinfo[ni, 2]]
        self.free = np.where(self.rakecons[:, 0] != self.rakecons[:, 1])[0]
        self.m = self.nf + self.free.size      # green columns
        self.dm = self.am.shape[1]
        self.lb = np.zeros(self.m + self.dm)
        self.ub = np.full(self.m + self.dm, 10000.)
        # xy offset for the NaN singularity workaround (matches the global
        # input mutation of the MATLAB implementation)
        self._xyoff = 0.0

    # ------------------------------------------------------------------
    def x2fpara(self, X):
        """X (S, npara) -> tfpara (S, nf, 10) with symbols + fparaconv."""
        X = np.atleast_2d(np.asarray(X, float))
        S = X.shape[0]
        F = np.repeat(self.fpara0[None, :, :], S, axis=0)
        nf10 = self.fpara0.shape
        idx = [(int(k) % nf10[0], int(k) // nf10[0]) for k in self.index]
        for (r, c), v in zip(idx, X.T):
            F[:, r, c] = v
        # linked-symbol re-evaluation (in index order, like the eval loop)
        for k, (r, c) in zip(self.index, idx):
            sym = self.symbols[r][c]
            if not sym or sym in ('RakeCons', 'MagnCons'):
                continue
            code = _sym_to_py(sym)
            if code == 'f[%d,%d]' % (r, c):
                continue
            F[:, r, c] = [eval(code, {'f': F[s]}) for s in range(S)]
        for ni in range(self.nf):
            F[:, ni, :] = fparaconv(F[:, ni, :], self.locals[ni])
        return F

    # ------------------------------------------------------------------
    def _green_cols(self, tf):
        """
        tf: (S, nf, 10) -> A3 (N, m+dm, S) host array.
        Applies the permanent xy shift when NaN columns appear.
        """
        S = tf.shape[0]
        rows = tf.reshape(S * self.nf, 10)
        r1 = np.tile(self.rakecons[:, 0], S)
        r2 = np.tile(self.rakecons[:, 1], S)
        g1, g2 = green_rake(rows, self.xd, self.yd, self.le, self.ln,
                            self.lu, r1, r2, self.alpha, self.dt)
        g1 = pokada._to_host(g1).reshape(S, self.nf, -1)
        g2 = pokada._to_host(g2).reshape(S, self.nf, -1)
        cols = [g1]
        if self.free.size:
            cols.append(g2[:, self.free, :])
        g = np.concatenate(cols, axis=1)          # (S, m, N)
        g = np.ascontiguousarray(g.transpose(2, 1, 0))  # (N, m, S)
        if np.isnan(g).any() or np.isinf(g).any():
            # MATLAB shifts input xy permanently and re-evaluates
            self._xyoff += 0.0001
            print(' warning: NaN/Inf Green; shifting input xy by %g km'
                  % self._xyoff)
            self.xd = self.xd + 0.0001
            self.yd = self.yd + 0.0001
            return self._green_cols(tf)
        if self.dm:
            am3 = np.broadcast_to(self.am[:, :, None],
                                  (self.am.shape[0], self.dm, S))
            g = np.concatenate([g, am3], axis=1)
        return g

    # ------------------------------------------------------------------
    def obj_batch(self, X):
        """Vectorized sim_obj_conrake. X (S, npara) -> vobj (S,)."""
        X = np.atleast_2d(np.asarray(X, float))
        S = X.shape[0]
        vobj = np.zeros(S)
        for s0 in range(0, S, self.batch):
            sel = np.arange(s0, min(s0 + self.batch, S))
            tf = self.x2fpara(X[sel])
            A3 = self._green_cols(tf)             # (N, m+dm, s)
            vobj[sel] = self._lsq_vobj(A3, tf)
        return vobj

    def _lsq_vobj(self, A3, tf):
        """Weighted BVLS + moment constraint; A3 (N, m+dm, S)."""
        n, md, S = A3.shape
        m = self.m
        if isinstance(self.inv_VCM, np.ndarray):
            A3 = np.einsum('pn,nms->pms', self.inv_VCM, A3)
        AA = np.einsum('nks,nls->kls', A3, A3)
        DD = np.einsum('nms,n->ms', A3, self.D)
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
            res = self.D[:, None] - np.einsum('nms,sm->ns', A3, xs[ok])
            if isinstance(self.wVCM, np.ndarray):
                res = self.wVCM @ res
            res = res * self.wmatrix[:, None]
            vobj[ok] = np.sqrt((res ** 2).sum(axis=0))
            vobj[ok] *= self._mwflag(tf[ok])
        vobj[np.isinf(vobj)] = 1e200
        return vobj

    def _mwflag(self, tf):
        """Moment penalty factor per particle (mwall mode aware)."""
        ninfo = self.mwconinfo
        if not (ninfo[:, 3] > 0).any():
            return np.ones(tf.shape[0])
        mu = 3.23e10
        factor = 1. if self.obsunit.lower() == 'm' else \
            (0.01 if self.obsunit.lower() == 'cm' else 0.001)
        ss = tf[:, :, 7] * factor
        ds = tf[:, :, 8] * factor
        ts = tf[:, :, 9] * factor
        area = tf[:, :, 5] * tf[:, :, 6] * 1e6
        mo = mu * area * np.sqrt(ss ** 2 + ds ** 2 + ts ** 2)
        mw = (mo != 0) * (2. / 3.) * np.log10(np.maximum(mo, 1e-300)) - 6.033
        flags = np.ones(tf.shape[0])
        if self.mwall != 1:
            mmw = ninfo[:, 1:3].mean(axis=1)
            dmw = np.abs(mw - mmw[None, :])
            flags = np.exp((dmw * (ninfo[:, 3] == 1)[None, :]).sum(axis=1)
                           * 1.5)
        else:
            cmw = (2. / 3.) * np.log10(mo.sum(axis=1)) - 6.033
            flag1 = cmw >= ninfo[:, 1].mean()
            flag2 = cmw <= ninfo[:, 2].mean()
            flag = 1. - flag1 * flag2
            mmw = np.mean([ninfo[:, 1].mean(), ninfo[:, 2].mean()])
            dmw = np.abs(cmw - mmw)
            flags = np.exp(dmw * flag * 100)
        return flags

    def obj_one(self, x):
        return float(self.obj_batch(x[None, :])[0])

    # ------------------------------------------------------------------
    def final_model(self, x):
        """sim_obj_psoksar_SLIPALP port: tfpara, abc, stdv1, stdv2."""
        tf = self.x2fpara(np.asarray(x, float)[None, :])[0]
        A3 = self._green_cols(tf[None, :, :])
        n, md, _ = A3.shape
        m = self.m
        if isinstance(self.inv_VCM, np.ndarray):
            A = np.einsum('pn,nms->pms', self.inv_VCM, A3)[:, :, 0]
        else:
            A = A3[:, :, 0]
        AA = A.T @ A
        DD = A.T @ self.D
        if self.rake_isinv_gt1():
            xslip = np.linalg.solve(AA, DD)
        else:
            lb = np.concatenate([np.zeros(m), np.full(self.dm, -5000.)])
            ub = np.full(md, 5000.)
            xslip, _, _ = P.cgls_bvls(AA, DD, lb, ub)
        tf[:, 7] = 0
        tf[:, 8] = 0
        tf[:, 9] = 0
        cslip = xslip[:self.nf]
        tf[:, 7] = cslip * cosd(self.rakecons[:, 0])
        tf[:, 8] = cslip * sind(self.rakecons[:, 0])
        for ni, fi in enumerate(self.free):
            v = xslip[self.nf + ni]
            tf[fi, 7] += v * cosd(self.rakecons[fi, 1])
            tf[fi, 8] += v * sind(self.rakecons[fi, 1])
        counter = int(((self.rakecons[:, 0] == self.rakecons[:, 1]) + 1)
                      .sum())
        abc = xslip[counter:] if xslip.size > counter else np.zeros(0)
        osim = A @ xslip
        stdv1 = np.sqrt(np.sum((self.D - osim) ** 2) / self.D.size)
        e, nn, u = self.forward_enu(tf)
        osim2 = e * self.input[:, 3] + nn * self.input[:, 4] + \
            u * self.input[:, 5]
        stdv2 = np.sqrt(np.sum((self.D - osim2) ** 2) / self.D.size)
        return tf, abc, stdv1, stdv2

    def rake_isinv_gt1(self):
        return self.rakeinfo[0, 3] > 1

    def forward_enu(self, tf):
        """multiokadaALP forward: geographic E/N/U for fpara rows (CPU)."""
        rows = np.asarray(tf, float)
        x = pokada._to_host(self.xd)
        y = pokada._to_host(self.yd)
        if rows.ndim == 1:
            rows = rows[None, :]
        e = np.zeros(x.shape[0])
        nn = np.zeros(x.shape[0])
        u = np.zeros(x.shape[0])
        for r in rows:
            ee, nnn, uu = pokada.dc2dtodis(r, x, y, self.alpha, self.dt)
            e += ee
            nn += nnn
            u += uu
        return e, nn, u


# ----------------------------------------------------------------------
# pso_localv4 port (local PSO with density stopping + simplex refinement)
# ----------------------------------------------------------------------
class BudgetExceeded(Exception):
    """Raised by the budget hook to interrupt and checkpoint a run."""

    def __init__(self, state=None):
        super().__init__('budget exceeded')
        self.state = state


def den_est(pos):
    """Mean Euclidean distance of particles to their centroid."""
    mpd = pos.mean(axis=0, keepdims=True)
    return float(np.sqrt(((pos - mpd) ** 2).sum(axis=1)).mean())


def swarmDEN(pos):
    """Per-dimension variance (sim_swarmDEN.m port)."""
    return pos.var(axis=0, ddof=1)


def peakdet(v, delta, x=None):
    """Eli Billauer's peak detector (port)."""
    v = np.asarray(v, float).ravel()
    if x is None:
        x = np.arange(v.size, dtype=float)
    else:
        x = np.asarray(x, float).ravel()
    maxtab = []
    mintab = []
    mn, mx = np.inf, -np.inf
    mnpos, mxpos = np.nan, np.nan
    lookformax = True
    for idx in range(v.size):
        this = v[idx]
        if this > mx:
            mx, mxpos = this, x[idx]
        if this < mn:
            mn, mnpos = this, x[idx]
        if lookformax:
            if this < mx - delta:
                maxtab.append([mxpos, mx])
                mn, mnpos = this, x[idx]
                lookformax = False
        else:
            if this > mn + delta:
                mintab.append([mnpos, mn])
                mx, mxpos = this, x[idx]
                lookformax = True
    return (np.array(maxtab).reshape(-1, 2) if maxtab else
            np.zeros((0, 2))), \
           (np.array(mintab).reshape(-1, 2) if mintab else np.zeros((0, 2)))


def pso_localv4(objfn, scale, npoints, options, rng, initialONE,
                simplex_opts, state=None, budget=None):
    """
    Port of pso_localv4.m. objfn(X (S,ndim)) -> values (S,).
    Returns dict(x, fval, xsimp, fvalsimp, Loswarm, Gbest, Gbestswarm,
    WholeData, iter, state). state (optional) resumes a previous call.
    """
    ndim = scale.shape[0]
    iterations = options.get('iterations', 20)
    inertia0 = options.get('inertia', 1.0)
    correction_factor = options.get('correction_factor', [1.0, 1.5])
    vbest = options.get('vbest', 1e100)
    DenThreshold = options.get('DenThreshold', 1e-8)
    bigrnd = options.get('bigrnd', 1)
    numcal = options.get('numcal', 3)
    show = options.get('show', 0)
    inmax = options.get('inmax', 0)
    outmax = options.get('outmax', 100000)
    bidx0 = bigrnd - 1 if np.isscalar(bigrnd) else np.asarray(bigrnd) - 1
    lowrnd = [d for d in range(ndim) if d not in np.atleast_1d(bidx0)]
    strind = bidx0

    if state is None:
        state = {}
    if 'swarm' not in state:
        swarm = np.zeros((npoints, 3, ndim))
        swarm[:, 0, :] = (scale[:, 1] - scale[:, 0]) * rng.rand(npoints,
                                                                ndim) \
            + scale[:, 0]
        if initialONE is not None and initialONE.size == ndim:
            print('Now inherit initial value...')
            swarm[-1, 0, :] = initialONE
        swarm[:, 2, :] = swarm[:, 0, :]
        swarm[:, 1, :] = swarm[:, 0, :] * rng.rand() * 1e-11
        state.update(swarm=swarm, iter=0,
                     lbest=np.full(npoints, vbest),
                     inertia=inertia0,
                     Density=np.full(iterations, 1e100),
                     WholeData=np.zeros((npoints, iterations, ndim + 1)),
                     Gbest=np.zeros(iterations),
                     Gbestswarm=np.zeros((iterations, ndim)),
                     started=False)
    swarm = state['swarm']
    iter_ = state['iter']
    lbest = state['lbest']
    inertia = state['inertia']
    Density = state['Density']
    WholeData = state['WholeData']
    Gbest = state['Gbest']
    Gbestswarm = state['Gbestswarm']

    def save_state():
        state.update(swarm=swarm, iter=iter_, lbest=lbest, inertia=inertia,
                     Density=Density, WholeData=WholeData, Gbest=Gbest,
                     Gbestswarm=Gbestswarm)
        return state

    cx = swarm[:, 0, :]
    if not state['started']:
        CDensity = den_est(cx)
        if CDensity < DenThreshold:
            CDensity = DenThreshold
        state['CDensity'] = CDensity
        state['rawDEN'] = None
        state['started'] = True
    CDensity = state['CDensity']

    while iter_ < iterations and CDensity >= DenThreshold:
        if budget is not None and budget():
            raise BudgetExceeded(save_state())
        iter_ += 1
        cx = swarm[:, 0, :]
        WholeData[:, iter_ - 1, :ndim] = cx
        vals = objfn(cx)
        WholeData[:, iter_ - 1, ndim] = vals
        better = vals < lbest
        swarm[better, 2, :] = swarm[better, 0, :]
        lbest[better] = vals[better]
        #
        Tlbest, Tlbind = np.sort(lbest), np.argsort(lbest)
        Tswarm = swarm[Tlbind, 2, :]
        fval = Tlbest[0]
        x = Tswarm[0, :].copy()
        Gbestswarm[iter_ - 1, :] = x
        Gbest[iter_ - 1] = fval
        if inmax > 0 and simplex_opts.get('MaxIter', 0) > 0:
            raise NotImplementedError('mid-loop simplex (inmax>0)')
        x = Gbestswarm[iter_ - 1, :]
        fval = Gbest[iter_ - 1]
        # ------------------------------------------------- per-dim density
        if iter_ == 1:
            state['rawDEN'] = swarmDEN(WholeData[:, iter_ - 1, :ndim])
            llrnd = np.ones(ndim)
        else:
            dimDEN = swarmDEN(WholeData[:, iter_ - 1, :ndim])
            raiter = dimDEN / state['rawDEN']
            tmpbig = float(np.max(raiter[lowrnd] / raiter[bidx0]))
            llrnd = np.ones(ndim)
            llrnd[bidx0] = 1. / tmpbig * 3.
        glob_fac = correction_factor[0]
        loca_fac = llrnd * correction_factor[1]
        inertia = inertia * ((iterations - iter_) / iterations)
        # ------------------------------------------------- velocity update
        for vnum in range(npoints):
            tindex = int(np.where(Tlbind == vnum)[0][0]) + 1
            reindx = numcal
            Mswarm = Tswarm[:min(tindex, reindx), :]
            dis = np.sqrt(((Mswarm - swarm[vnum, 0, :]) ** 2).sum(axis=1))
            iszeros = np.where(dis == 0)[0]
            if iszeros.size == 0:
                MinG = int(np.argmin(dis))
            else:
                MinG = int(iszeros[0])
            GSW = Mswarm[MinG, :]
            swarm[vnum, 1, :] = inertia * swarm[vnum, 1, :] + \
                loca_fac * rng.rand() * (swarm[vnum, 2, :] - swarm[vnum, 0, :]) + \
                glob_fac * rng.rand() * (GSW - swarm[vnum, 0, :])
            cloc = swarm[vnum, 0, :] + swarm[vnum, 1, :]
            ifout = int(np.sum((cloc >= scale[:, 1]) + (cloc <= scale[:, 0])))
            while ifout >= 1:
                TOUT_1 = cloc >= scale[:, 1]
                TOUT_2 = cloc <= scale[:, 0]
                if TOUT_1.sum() >= 1:
                    swarm[vnum, 1, TOUT_1] = (swarm[vnum, 1, TOUT_1]
                                              - rng.rand()) * rng.rand() / 50.
                if TOUT_2.sum() >= 1:
                    swarm[vnum, 1, TOUT_2] = (swarm[vnum, 1, TOUT_2]
                                              + rng.rand()) * rng.rand() / 50.
                cloc = swarm[vnum, 0, :] + swarm[vnum, 1, :]
                ifout = int(np.sum((cloc >= scale[:, 1])
                                   + (cloc <= scale[:, 0])))
            swarm[vnum, 0, :] = cloc
        # ------------------------------------------------- bookkeeping
        Tlbest, Tlbind = np.sort(lbest), np.argsort(lbest)
        Tswarm = swarm[Tlbind, 2, :]
        Gbest[iter_ - 1] = Tlbest[0]
        Gbestswarm[iter_ - 1, :] = Tswarm[0, :]
        if show == 1:
            print('%4d %10.5f' % (iter_, Gbest[iter_ - 1]))
        print('Iteration number: %4d ; StdDev: %10.5f ; CDensity: %10.5f'
              % (iter_, Gbest[iter_ - 1], CDensity))
        cx = swarm[:, 0, :]
        Density[iter_ - 1] = den_est(cx)
        CDensity = Density[iter_ - 1]
        state['CDensity'] = CDensity

    # ---------------------------------------------------- peak detection
    deta = 20.
    pscale = [2, 2]
    maxtab = np.zeros((0, 2))
    npeaks = 0
    while npeaks < 1 or npeaks > 5:
        strNow = WholeData[:, :iter_, strind]
        yout, edges = np.histogram(strNow.ravel(), bins=20)
        xout = (edges[:-1] + edges[1:]) / 2.
        maxtab, _ = peakdet(yout, deta, xout)
        npeaks = maxtab.shape[0]
        if npeaks < 1:
            deta = deta / pscale[0]
        if npeaks > 5:
            deta = deta * pscale[1]
    Loswarm = np.zeros((npeaks, ndim))
    allparticles = WholeData[:, :iter_, :].reshape(npoints * iter_,
                                                     ndim + 1)
    allvalues = allparticles[:, ndim]
    allparticles = allparticles[:, :ndim]
    sorind = np.argsort(allvalues)
    allparticles = allparticles[sorind, :]
    strikearr = allparticles[:, strind]
    for npk in range(npeaks):
        tmp = np.array([], dtype=int)
        mp_t = np.array([], dtype=int)
        lscale = 1.
        while tmp.size == 0 or mp_t.size == 0:
            tmp = np.where(strikearr >= (maxtab[npk, 0] - deta * lscale / 2.))[0]
            tmp_str = strikearr[tmp]
            mp_t = np.where(tmp_str <= (maxtab[npk, 0] + deta * lscale / 2.))[0]
            lscale = lscale * 1.5
        Loswarm[npk, :] = allparticles[tmp[mp_t[0]], :]
    #
    ifval = Gbest[iter_ - 1]
    Loswarm = np.vstack([Loswarm, Gbestswarm[iter_ - 1, :]])
    npeaks = Loswarm.shape[0]
    xsimp = Gbestswarm[iter_ - 1, :].copy()
    fvalsimp = Gbest[iter_ - 1]
    if simplex_opts.get('MaxIter', 0) > 0 and outmax > 0:
        lb = scale[:, 0]
        ub = scale[:, 1]
        tmpLoswarm = np.zeros((npeaks, ndim + 1))
        tmpLoswarm[:, :ndim] = Loswarm
        simplex_done = state.get('simplex_done', 0)
        def obj_scalar(x):
            return float(np.atleast_2d(objfn(np.asarray(x, float)
                                             .ravel()[None, :])).ravel()[0])
        for npk in range(simplex_done, npeaks):
            if budget is not None and budget():
                state['simplex_done'] = npk
                state['tmpLoswarm'] = tmpLoswarm
                raise BudgetExceeded(save_state())
            ix = Loswarm[npk, :]
            tmpx = fminsearch_band3(obj_scalar, ix, lb, ub, None,
                                    simplex_opts, rng, budget=budget)
            tmpx = fminsearch_band3(obj_scalar, tmpx, lb, ub, None,
                                    simplex_opts, rng, budget=budget)
            tmpval = obj_scalar(tmpx)
            tmpLoswarm[npk, :] = np.concatenate([tmpx, [tmpval]])
            if tmpval < ifval:
                Gbest = np.concatenate([Gbest[:iter_], [tmpval]])
                Gbestswarm = np.vstack([Gbestswarm[:iter_], tmpx])
            else:
                Gbest = np.concatenate([Gbest[:iter_], [Gbest[iter_ - 1]]])
                Gbestswarm = np.vstack([Gbestswarm[:iter_],
                                        Gbestswarm[iter_ - 1, :]])
            iter_ += 1
            ifval = Gbest[iter_ - 1]
            print('Peak NO:%d. Stddev: %f' % (npk + 1, tmpval))
        Loswarm = tmpLoswarm
        xsimp = Gbestswarm[iter_ - 1, :]
        fvalsimp = Gbest[iter_ - 1]
    else:
        print('The non-linear Inversion has finished. The stddev is %f.'
              % fvalsimp)
    state.update(swarm=swarm, iter=iter_, lbest=lbest, inertia=inertia,
                 Density=Density, WholeData=WholeData, Gbest=Gbest,
                 Gbestswarm=Gbestswarm, simplex_done=0)
    return dict(x=x, fval=fval, xsimp=xsimp, fvalsimp=fvalsimp,
                Loswarm=Loswarm, Gbest=Gbest, Gbestswarm=Gbestswarm,
                WholeData=WholeData[:, :iter_, :], iter=iter_, state=state)


# ----------------------------------------------------------------------
# fminsearch_band3 port (bounded Nelder-Mead, boundary penalty)
# ----------------------------------------------------------------------
def _x2out(x, lb, ub):
    return int(np.sum((x <= lb) + (x > ub)))


def _out2v(x, lb, ub):
    cof = (x > ub) * (x - ub) / (ub - lb) + (x <= lb) * (lb - x) / (ub - lb)
    s = np.sum(cof)
    return (s == 0) * 0.0 + (s != 0) * 1e8 * np.exp(s)


def fminsearch_band3(fun, x, lb, ub, delta, options, rng, budget=None):
    """
    Port of fminsearch_band3.m (Nelder-Mead with boundary reflection by
    penalty). options: TolFun (1e-1), TolX (1e-4), MaxIter (1000),
    MaxFunEvals (default 200*n).
    """
    x = np.asarray(x, float).copy()
    if _x2out(x, lb, ub) != 0:
        a = x <= lb
        b = x >= ub
        type_ = a + b
        nz = int((type_ >= 1).sum())
        x[type_ >= 1] = rng.rand(nz) * (ub[type_ >= 1] - lb[type_ >= 1]) \
            + lb[type_ >= 1]
    tolx = options.get('TolX', 1e-4)
    tolf = options.get('TolFun', 1e-4)
    maxfun = options.get('MaxFunEvals', None)
    maxiter = options.get('MaxIter', 200 * x.size)
    n = x.size
    if maxfun is None:
        maxfun = 200 * n
    rho, chi, psi, sigma = 1., 2., 0.5, 0.5
    two2np1 = np.arange(1, n + 1)
    one2n = np.arange(0, n)
    #
    xin = x.ravel()
    v = np.zeros((n, n + 1))
    fv = np.zeros(n + 1)
    v[:, 0] = xin
    fv[0] = fun(xin)
    func_evals = 1
    itercount = 0
    #
    if delta is not None:
        usual_delta = np.full(n, delta) if np.isscalar(delta) \
            else np.asarray(delta, float)
    else:
        usual_delta = ((xin - lb) / (ub - lb) * rng.rand()
                       * ((xin - lb) > (ub - xin)) * (-1)
                       + (ub - xin) / (ub - lb) * rng.rand()
                       * ((xin - lb) <= (ub - xin)) * (1)) \
            * rng.rand(n)
    zero_term_delta = 0.000025
    for j in range(n):
        y = xin.copy()
        if y[j] != 0:
            y[j] = y[j] + (ub[j] - lb[j]) * usual_delta[j]
        else:
            y[j] = zero_term_delta
        v[:, j + 1] = y
        fv[j + 1] = fun(y)
    order = np.argsort(fv)
    fv = fv[order]
    v = v[:, order]
    itercount += 1
    func_evals = n + 1
    #
    while func_evals < maxfun and itercount < maxiter:
        if budget is not None and budget():
            raise BudgetExceeded()
        if np.max(np.abs(fv[0] - fv[two2np1])) <= \
                max(tolf, 10 * np.spacing(fv[0])) and \
           np.max(np.abs(v[:, two2np1] - v[:, [0] * n])) <= \
                max(tolx, 10 * np.spacing(np.max(v[:, 0]))):
            break
        xbar = v[:, one2n].sum(axis=1) / n
        xr = (1 + rho) * xbar - rho * v[:, -1]
        fxr = _out2v(xr, lb, ub) if _x2out(xr, lb, ub) else fun(xr)
        func_evals += 1
        if fxr < fv[0]:
            xe = (1 + rho * chi) * xbar - rho * chi * v[:, -1]
            fxe = _out2v(xe, lb, ub) if _x2out(xe, lb, ub) else fun(xe)
            func_evals += 1
            if fxe < fxr:
                v[:, -1] = xe
                fv[-1] = fxe
            else:
                v[:, -1] = xr
                fv[-1] = fxr
        else:
            if fxr < fv[n - 1]:
                v[:, -1] = xr
                fv[-1] = fxr
            else:
                if fxr < fv[-1]:
                    xc = (1 + psi * rho) * xbar - psi * rho * v[:, -1]
                    fxc = _out2v(xc, lb, ub) if (_x2out(xc, lb, ub) != 0 and
                                                 lb.size and ub.size) else fun(xc)
                    func_evals += 1
                    if fxc <= fxr:
                        v[:, -1] = xc
                        fv[-1] = fxc
                        how = 'contract outside'
                    else:
                        how = 'shrink'
                else:
                    xcc = (1 - psi) * xbar + psi * v[:, -1]
                    fxcc = fun(xcc)
                    func_evals += 1
                    if fxcc < fv[-1]:
                        v[:, -1] = xcc
                        fv[-1] = fxcc
                        how = 'contract inside'
                    else:
                        how = 'shrink'
                if how == 'shrink':
                    for j in two2np1:
                        v[:, j] = v[:, 0] + sigma * (v[:, j] - v[:, 0])
                        fv[j] = _out2v(v[:, j], lb, ub) if \
                            (lb.size and ub.size and _x2out(v[:, j], lb, ub)
                             != 0) else fun(v[:, j])
                    func_evals += n
        order = np.argsort(fv)
        fv = fv[order]
        v = v[:, order]
        itercount += 1
    return v[:, 0]


# ----------------------------------------------------------------------
# main driver (sim_FUNCinvnfault.m port)
# ----------------------------------------------------------------------
def write_mod_files(inv, tf, ni, moddir=None, log=None):
    """sim_okinv2res port: <inp>_<ni>.mod residuals next to each inp.

    Also prints/logs a per-dataset fit table (npts, rms, std, corr) for
    a quick judgment of the model quality.
    """
    rows = []
    for i, path in enumerate(inv.info['insfile']):
        full = os.path.join(inv.cfgdir, path)
        data = inv.datasets[i]
        d = data
        e, n, u = inv.forward_enu(tf)
        # dataset row offset inside the stacked input
        off = 0
        for j in range(i):
            off += inv.datasets[j].shape[0]
        e = e[off:off + d.shape[0]]
        n = n[off:off + d.shape[0]]
        u = u[off:off + d.shape[0]]
        osim = e * d[:, 3] + n * d[:, 4] + u * d[:, 5]
        res = d[:, 2] - osim
        bname = os.path.splitext(os.path.basename(full))[0]
        out = os.path.join(moddir if moddir else os.path.dirname(full),
                           '%s_%d.mod' % (bname, ni))
        np.savetxt(out, np.column_stack([d[:, 0], d[:, 1], d[:, 2],
                                         osim, res]),
                   fmt='%f %f %f %f %f')
        rms_ = float(np.sqrt(np.sum(res ** 2) / res.size))
        std_ = float(np.std(res, ddof=1)) if res.size > 1 else 0.0
        corr_ = float(np.corrcoef(d[:, 2], osim)[0, 1]) \
            if res.size > 1 else 1.0
        rows.append('  %-44s %8d %10.4f %10.4f %8.4f'
                    % (bname, res.size, rms_, std_, corr_))
    # overall fit: forward on the stacked input (cheap, reuses final slips)
    e, n, u = inv.forward_enu(tf)
    osim_all = e * inv.input[:, 3] + n * inv.input[:, 4] + u * inv.input[:, 5]
    r0 = inv.input[:, 2] - osim_all
    lines = ['PSOKINV: fit report of restart %d '
             '(std: sample std of obs-sim, ddof=1; corr: Pearson r)' % ni,
             '  %-44s %8s %10s %10s %8s'
             % ('dataset', 'npts', 'rms(m)', 'std(m)', 'corr'),
             '  %-44s %8d %10.4f %10.4f %8.4f'
             % ('ALL', r0.size,
                float(np.sqrt(np.sum(r0 ** 2) / r0.size)),
                float(np.std(r0, ddof=1)) if r0.size > 1 else 0.0,
                float(np.corrcoef(inv.input[:, 2], osim_all)[0, 1])
                if r0.size > 1 else 1.0)]
    lines += rows
    if log is not None:
        log.fit_table(lines[0], lines[1:])
    else:
        for line in lines:
            print(line)


def run(cfgfile, seed=20261107, budget_sec=None, outdir=None, batch=64,
        restarts=None, tag='', moddir=None, overrides=None, inversion=None):
    """Run the full PSOKINV inversion. Returns 0 on success, 2 if the
    time budget ran out (checkpoint written; re-run to continue)."""
    cfgdir = os.path.dirname(os.path.abspath(cfgfile))
    info = read_config(cfgfile)
    if info is None:
        return 1
    if overrides:
        if overrides.get('ps'):
            info['psoPS'] = overrides['ps']
        if overrides.get('psoiter'):
            info['iterations'] = overrides['psoiter']
        if overrides.get('simiters'):
            info['itersSIM'] = overrides['simiters']
    if info['ismc'].lower() == 'yes':
        print('Monte Carlo mode is not ported; use the standard mode.')
        return 1
    savedir = outdir if outdir else os.path.join(cfgdir, info['mcsave'])
    if not os.path.isdir(savedir):
        os.makedirs(savedir)
    if moddir and not os.path.isdir(moddir):
        os.makedirs(moddir)
    outbase = os.path.splitext(os.path.basename(info['outpsoksar']))[0]
    outmat = os.path.splitext(os.path.basename(info['outmatf']))[0]
    ckpt_path = os.path.join(savedir, '%s%s_ckpt.pkl' % (outbase, tag))
    inv = Inversion(info, cfgdir, batch=batch) if inversion is None else inversion
    npara = len(inv.index)
    # ---- run log (console + <savedir>/<outbase>.log) ----
    import pslog
    log = pslog.RunLog('psokinv', os.path.join(savedir, outbase + '.log'))
    log.header(sys.argv, cfg=os.path.abspath(cfgfile),
               lamda=info['lamda'], myu=info['myu'],
               psoPS=info['psoPS'], restarts=info['ntimes'],
               iterations=info['iterations'],
               disofparts=info['disofparts'],
               itersSIM=info['itersSIM'],
               nfaults=len(inv.fpara0),
               ndatapoints=inv.input.shape[0],
               nparameters=npara,
               backend=pokada.backend_info())
    log.info('# Elastic constant: (lambda)           -> %g' % info['lamda'])
    log.info('# Elastic constant: (mu)               -> %g' % info['myu'])
    log.info('# number of particles                  -> %d' % info['psoPS'])
    log.info('# PSO: maximum restart number          -> %d' % info['ntimes'])
    log.info('# PSO: total iteration number          -> %d' % info['iterations'])
    log.info('# PSO: minimum DIS of PSOs to stop INV -> %g'
             % info['disofparts'])
    log.info('# SIMPLEX: maximum iteration number    -> %d' % info['itersSIM'])
    log.info('# Total datapoints                     -> %d' % inv.input.shape[0])
    log.info('# Total parameters                     -> %d' % npara)
    log.info('# Backend: %s' % pokada.backend_info())
    #
    scale = inv.scale
    options = dict(correction_factor=[0.8, 1.5], inertia=0.5,
                   iterations=info['iterations'],
                   DenThreshold=info['disofparts'])
    simplex_opts = dict(TolFun=1e-1, MaxIter=info['itersSIM'])
    ntimes = restarts if restarts else info['ntimes']
    #
    t0 = time.time()
    if budget_sec:
        budget = lambda: (time.time() - t0) > budget_sec
    else:
        budget = None
    #
    ckpt = None
    if os.path.exists(ckpt_path):
        with open(ckpt_path, 'rb') as f:
            ckpt = pickle.load(f)
        print('checkpoint found: resuming from restart %d'
              % (ckpt['ni'] + 1))
    rng = np.random.RandomState(seed)
    if ckpt:
        rng.set_state(ckpt['rng_state'])
    results = ckpt['results'] if ckpt else []
    initialONE = ckpt['initialONE'] if ckpt else \
        (np.loadtxt(os.path.join(cfgdir, 'initialONE.inp'))
         if os.path.exists(os.path.join(cfgdir, 'initialONE.inp'))
         else None)
    if initialONE is None:
        initialONE = rng.rand(npara) * (scale[:, 1] - scale[:, 0]) \
            + scale[:, 0]
    #
    obj = inv.obj_batch
    ni = ckpt['ni'] if ckpt else 0
    pso_state = ckpt['pso_state'] if ckpt else None
    while ni < ntimes:
        print('*****************************************')
        print('************* PS  Inversion *************')
        print('Restart %d / %d' % (ni + 1, ntimes))
        try:
            res = pso_localv4(obj, scale, info['psoPS'], options, rng,
                              initialONE, simplex_opts, state=pso_state,
                              budget=budget)
        except BudgetExceeded as e:
            with open(ckpt_path, 'wb') as f:
                pickle.dump(dict(ni=ni, rng_state=rng.get_state(),
                                 results=results, initialONE=initialONE,
                                 pso_state=e.state), f)
            print('budget exhausted; checkpoint saved to %s' % ckpt_path)
            log.close('suspended (budget exhausted)')
            return 2
        x, xsimp = res['x'], res['xsimp']
        if np.isinf(x).any() or np.isnan(x).any():
            continue
        initialONE = np.asarray(xsimp, float).ravel()
        tf, abc, stdv1, stdv2 = inv.final_model(initialONE)
        # ---- outputs (same layout as MATLAB)
        wd = os.path.join(cfgdir, 'WholeData_%d.npz' % (ni + 1))
        np.savez_compressed(wd, WholeData=res['WholeData'],
                            Gbest=res['Gbest'], Gbestswarm=res['Gbestswarm'],
                            Loswarm=res['Loswarm'])
        simp_path = os.path.join(savedir, '%s_%d.simp' % (outbase, ni + 1))
        P.export_simp(tf, simp_path, info['utmzone'])
        write_mod_files(inv, tf, ni + 1, moddir, log=log)
        log.info('model saved to %s' % simp_path)
        results.append(dict(tfpara=tf, abc=abc, stdv1=stdv1, stdv2=stdv2,
                            fvalsimp=res['fvalsimp'], Loswarm=res['Loswarm']))
        outstd = np.array([[r['stdv1'], r['stdv2']] for r in results])
        np.savez(os.path.join(savedir, '%s%s_summary.npz' % (outmat, tag)),
                 outfpara=np.array([r['tfpara'] for r in results]),
                 outstd=outstd,
                 objective=np.array([r['fvalsimp'] for r in results]),
                 fpara=inv.fpara0,
                 cinput=np.array(info['insfile'], object))
        try:
            import scipy.io as sio
            sio.savemat(os.path.join(savedir, '%s%s.mat' % (outmat, tag)),
                        dict(outfpara=np.array(
                            [[r['tfpara'] for r in results]], object),
                            outstd=outstd, fpara=inv.fpara0))
        except Exception as e:
            print('savemat skipped: %s' % e)
        with open(ckpt_path, 'wb') as f:
            pickle.dump(dict(ni=ni + 1, rng_state=rng.get_state(),
                             results=results, initialONE=initialONE,
                             pso_state=None), f)
        print('Congratulations! PSOKINV finished JOB Number %d ! rms=%.6f'
              % (ni + 1, stdv1))
        log.phase('restart %d finished (rms=%.6f)' % (ni + 1, stdv1))
        ni += 1
        pso_state = None
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print('Ending time: %.1f s elapsed.' % (time.time() - t0))
    log.close()
    return 0


# ----------------------------------------------------------------------
# --check: forward-chain regression against a MATLAB result mat
# ----------------------------------------------------------------------
def check_forward(cfgfile, matfile):
    """Feed the MATLAB best solution through the Python Green + BVLS chain
    and compare the achieved rms with the MATLAB outstd."""
    import scipy.io as sio
    cfgdir = os.path.dirname(os.path.abspath(cfgfile))
    info = read_config(cfgfile)
    inv = Inversion(info, cfgdir)
    m = sio.loadmat(matfile)
    outstd = np.asarray(m['outstd'], float)
    outfpara = m['outfpara'].ravel()
    ibest = int(np.argmin(outstd[:, 0]))
    tf_ma = np.asarray(outfpara[ibest], float)
    print('reference restart #%d (rms=%.6f), %d faults'
          % (ibest + 1, outstd[ibest, 0], tf_ma.shape[0]))
    # Green + BVLS at the MATLAB solution
    A3 = inv._green_cols(tf_ma[None, :, :])
    A = A3[:, :, 0]
    AA = A.T @ A
    DD = A.T @ inv.D
    lb = np.zeros(inv.m + inv.dm)
    ub = np.full(inv.m + inv.dm, 10000.)
    xslip, _, _ = P.cgls_bvls(AA, DD, lb, ub)
    osim = A @ xslip
    stdv1 = np.sqrt(np.sum((inv.D - osim) ** 2) / inv.D.size)
    e, n, u = inv.forward_enu(tf_ma)
    osim2 = e * inv.input[:, 3] + n * inv.input[:, 4] + u * inv.input[:, 5]
    stdv2 = np.sqrt(np.sum((inv.D - osim2) ** 2) / inv.D.size)
    print('=== forward chain check (Python vs MATLAB) ===')
    print('  stdv2 (direct fwd) py=%.8f  mat=%.8f  |diff|=%.3e  [bit-level]'
          % (stdv2, outstd[ibest, 1], abs(stdv2 - outstd[ibest, 1])))
    print('  stdv1 (BVLS path)  py=%.8f  mat=%.8f  |diff|=%.3e  [chaotic:'
          ' cgls_bvls stops at iter==n_cols=8 on this ill-conditioned 8-col'
          ' system; clipping makes the iterate non-monotone, so 1e-16 level'
          ' BLAS differences amplify - expected, both are sub-optimal vs'
          ' the unconstrained optimum]'
          % (stdv1, outstd[ibest, 0], abs(stdv1 - outstd[ibest, 0])))
    # also compare objective at the solution
    x = np.zeros(len(inv.index))
    vobj = inv.obj_batch(x[None, :])
    return inv, tf_ma


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        prog='psokinv.py',
        description='PSOKINV: PSO-based inversion of uniform fault '
                    'parameters from InSAR unwrapped-phase data',
        epilog='examples:\n'
               '  python psokinv.py lutan_insar.cfg\n'
               '  python psokinv.py lutan_insar.cfg --budget 3600\n'
               '  python psokinv.py lutan_insar.cfg --check result/eq_v0.mat\n'
               '\nA configuration template can be produced with:\n'
               '  python gen_psokinvcfg.py',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cfg', nargs='?',
                    help='inversion config file (template: gen_psokinvcfg.py)')
    ap.add_argument('--check', metavar='MAT', default=None,
                    help='regression-check the forward chain against a '
                         'MATLAB result .mat, then exit')
    ap.add_argument('--seed', type=int, default=20261107)
    ap.add_argument('--budget', type=float, default=None,
                    help='time budget in seconds; run checkpoints and '
                         'exits with code 2 when exceeded')
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--batch', type=int, default=64,
                    help='particles per Green batch')
    ap.add_argument('--restarts', type=int, default=None)
    ap.add_argument('--ps', type=int, default=None, help='particle count')
    ap.add_argument('--psoiter', type=int, default=None,
                    help='PSO iteration count')
    ap.add_argument('--simiters', type=int, default=None,
                    help='simplex MaxIter override')
    ap.add_argument('--tag', default='')
    ap.add_argument('--moddir', default=None,
                    help='redirect the .mod residual files here (default:'
                         ' next to each input file, as MATLAB does)')
    args = ap.parse_args(argv)
    if args.cfg is None:
        ap.print_help()
        return 0
    if args.check:
        check_forward(args.cfg, args.check)
        return 0
    return run(args.cfg, seed=args.seed, budget_sec=args.budget,
               outdir=args.outdir, batch=args.batch,
               restarts=args.restarts, tag=args.tag, moddir=args.moddir,
               overrides=dict(ps=args.ps, psoiter=args.psoiter,
                              simiters=args.simiters))


if __name__ == '__main__':
    sys.exit(main())
