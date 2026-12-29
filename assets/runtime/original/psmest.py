#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
psmest.py
=========
Python port of the PSOKINV distributed slip inversion chain (ps_smest.m /
sim_smest.m), GPU accelerated via pokada_cupy.

Scope of this port (identical to the MATLAB configuration it replaces):
  - rectangular faults, elastic half-space (ELA), isopening == 0
  - extendingtype 'w' or 'foc'
  - dampingfactor >= 1 (regular or depth-growing patch size)
  - rake-constrained two-basis assembly, Laplacian smoothing, CGLS-BVLS
    solver with the same stopping criteria as cgls_bvls.m
  - optional per-dataset planar (a,b,c) nuisance terms (sim_mergin)
  - given discretized subfaults (Specify the discretized subfaults /
    sim_dist4inv): the subfault simp is used as is, with the smoothing
    matrix taken from <indist>.lap.mat when present, else built by
    distance (sim_fpara2lap_bydist)
  - per-patch slip bounds from a simp file (Slip Inversion bound
    Constraints / sim_infpara + tub): injected before the maxvalue
    fold, so a zero bound forbids slip and positive bounds are folded
    to maxvalue, as in sim_smest.m

The module is validated bit-level against the MATLAB reference run stored in
<cfgname>/<cfgname>_No<F>Fault_Dip<dip>.mat (disf/G/lap/lb/ub) and SMEST.mat
(dismodel/osim/std).

Caching:
    Each mdip iteration caches disf/G/lap/lb/ub/mrakecons to
    <cfgdir>/<cfgname>/<cfgname>_No<F>Fault_Dip<dip>.npz. Reruns load the
    cache and skip fault discretization and Green's function computation.
    Data weights are re-read every run (weight.info / cfg Weight), so
    tuning weights needs no cache purge; changing patch sizes, plane
    size, topdepth, elastic property, indist/refoksar or the data
    coordinates makes the cache invalidate itself automatically.

Usage:
    python psmest.py psokinvSM_XXX.cfg [--check]
"""

import os
import sys
import cmath
import numpy as np

# reuse the GPU/CPU Okada forward engine (interface compatible with
# multiokadaALP for a single rectangular patch)
import pokada_cupy as pokada


# ----------------------------------------------------------------------
# small helpers (degree trig, matching MATLAB sind/cosd)
# ----------------------------------------------------------------------
def sind(d):
    return np.sin(np.radians(d))


def cosd(d):
    return np.cos(np.radians(d))


def rms(d1):
    """sim_rms.m port: sqrt(sum(d.^2)/numel(d))"""
    return np.sqrt(np.sum(d1 ** 2) / d1.size)


# ----------------------------------------------------------------------
# SM cfg parsing (sim_getsmcfg.m port, comment-marker driven)
# ----------------------------------------------------------------------
SMCFG_DEFAULTS = dict(
    smoothingmodel='XYZ', unit='m', isokada3d=0, isopening=0, bname=[],
    abicang=0, istri=0, rakecons=np.zeros((1, 3)), listmodel=[0, 0, 0, 0],
    smoothing=0, xyzindex=[[0, 1]], extendingtype='w', maxvalue=10000,
    mcdir='NULL', dampingfactor=1, isfix=0, fixindex=[1, 2],
    unifmat='psoksar.mat', unifinp='PSOKINV.cfg', unifwid='20',
    uniflen='20', unifwsize='1', uniflsize='1', unifsmps='0.025 0.025 0.025',
    bdconts='0  0  0  0', earthmodel='ELA', minscale='0', unifouts='SMEST.mat',
    layeredfold='N/A', refinesize=0, refoksar='NULL', indist='NULL',
    topdepth=[], isuncertainty=0, elasticALP=0.5,
)


def get_smcfg(inpfile):
    """Parse an SM cfg file (sim_getsmcfg.m port). Returns a dict."""
    info = dict(SMCFG_DEFAULTS)
    info['rakecons'] = np.zeros((1, 3))
    info['xyzindex'] = [[0, 1]]
    info['listmodel'] = [0, 0, 0, 0]
    if not inpfile or not os.path.exists(inpfile):
        print('The SM config file is not found. Please check it...')
        return None
    info['bname'] = os.path.splitext(os.path.basename(inpfile))[0]

    def floats(line):
        return [float(v) for v in line.replace(',', ' ').split()]

    with open(inpfile, 'r') as fid:
        lines = fid.readlines()
    i = 0
    while i < len(lines):
        str_ = lines[i].rstrip('\n')
        i += 1
        try:
            if '# Fixed model type' in str_:
                tmp = lines[i].strip(); i += 1
                flag, rest = tmp.split(';', 1)
                info['isfix'] = int(flag.strip())
                groups = [g for g in rest.split(',') if g.strip()]
                info['fixindex'] = [[float(v) for v in g.split()] for g in groups]
            elif '# Uniform Model MAT' in str_:
                info['unifmat'] = lines[i].strip(); i += 1
            elif '# Uniform Inversion CFG' in str_:
                info['unifinp'] = lines[i].strip(); i += 1
            elif '# Distributed Model WIDTH(km)' in str_:
                info['unifwid'] = lines[i].strip(); i += 1
            elif '# Specify the discretized subfaults' in str_:
                info['indist'] = lines[i].strip(); i += 1
            elif '# Eastic Property' in str_:
                info['elasticALP'] = float(lines[i].strip()); i += 1
            elif '# Slip uncertainty estimated by the Monte-Carlo Method' in str_:
                info['isuncertainty'] = int(float(lines[i].strip())); i += 1
            elif '# Distributed Model Topdepth(km)' in str_:
                info['topdepth'] = floats(lines[i]); i += 1
            elif '# Flag of opening movements' in str_:
                info['isopening'] = int(float(lines[i].strip())); i += 1
            elif '# Flag of Okada3D' in str_:
                info['isokada3d'] = int(float(lines[i].strip())); i += 1
            elif '# a listric fault modeling' in str_:
                info['listmodel'] = floats(lines[i]); i += 1
            elif '# Distributed Model LENGTH(km)' in str_:
                info['uniflen'] = lines[i].strip(); i += 1
            elif '# Slip Inversion bound Constraints' in str_:
                info['refoksar'] = lines[i].strip(); i += 1
            elif '# Refine the Patch Size' in str_:
                info['refinesize'] = float(lines[i].strip()); i += 1
            elif '# the boundary for maxima slip' in str_:
                info['maxvalue'] = float(lines[i].strip()); i += 1
            elif '# Distributed Model PatchSize(W)' in str_:
                info['unifwsize'] = lines[i].strip(); i += 1
            elif '# Reference columns for smoothing' in str_:
                # may span nfault lines; the current configuration uses 0
                # (no reference columns), keep the marker consume simple
                pass
            elif '# Distributed Model PatchSize(L)' in str_:
                info['uniflsize'] = lines[i].strip(); i += 1
            elif '# Earth model:' in str_:
                tmp = lines[i].split(); i += 1
                info['earthmodel'] = tmp[0]
                if info['earthmodel'].upper() == 'LAY' and len(tmp) > 1:
                    info['layeredfold'] = tmp[1]
            elif '# the model resolution determination' in str_:
                info['mcdir'] = lines[i].strip(); i += 1
            elif '# Smoothing model' in str_:
                info['smoothingmodel'] = lines[i].strip(); i += 1
            elif '# Smoothing Wight Parameter' in str_ or '# Smoothing Parameter' in str_:
                info['unifsmps'] = lines[i].strip(); i += 1
            elif '# Depth-dependent patchsize' in str_:
                info['dampingfactor'] = float(lines[i].strip()); i += 1
            elif '# Output Result' in str_:
                info['unifouts'] = lines[i].strip(); i += 1
            elif '# If we constrain the rake angle in DSM inversion' in str_:
                # one or more "flag lo hi" lines not starting with '#'
                out = []
                while i < len(lines) and '#' not in lines[i]:
                    out.append(floats(lines[i])); i += 1
                info['rakecons'] = np.array(out)
            elif '# Minumn Moment Scale Wight Parameter' in str_:
                info['minscale'] = lines[i].strip(); i += 1
            elif '# the extending type' in str_:
                info['extendingtype'] = lines[i].strip(); i += 1
            elif '# Boundary zero constraints: default' in str_:
                info['bdconts'] = lines[i].strip(); i += 1
            elif '# ABIC to estimation of DIP angles:' in str_:
                info['abicang'] = floats(lines[i]); i += 1
            elif 'If we adopt triangular dislocation model' in str_:
                info['istri'] = float(lines[i].strip()); i += 1
            elif 'Sensitivity analysis for smoothing' in str_:
                info['smoothing'] = float(lines[i].strip()); i += 1
        except (IndexError, ValueError):
            # a marker line whose value line is malformed/absent
            pass
    return info


# ----------------------------------------------------------------------
# uniform inversion cfg parsing (subset of sim_readconfig.m)
# ----------------------------------------------------------------------
def read_uniform_cfg(path):
    """
    Parse the uniform (psokinv) cfg. Returns dict with
    lamda, myu, unit, utmzone, isvcm, cinput (ordered file list),
    abccof (n x >=4), weighs, vcms.
    """
    with open(path, 'r') as fid:
        lines = [l.rstrip('\n') for l in fid.readlines()]
    out = dict(lamda=None, myu=None, unit='m', utmzone='',
               isvcm=0, cinput=[], abccof=[], weighs=[], vcms=[])
    i = 0
    while i < len(lines):
        str_ = lines[i]
        i += 1
        if '# elastic constant: lambda' in str_:
            out['lamda'] = float(lines[i].split()[0]); i += 1
        elif '# elastic constant: mu' in str_:
            out['myu'] = float(lines[i].split()[0]); i += 1
        elif '# unit of displacements' in str_:
            out['unit'] = lines[i].strip(); i += 1
        elif '# utmzone of displacements' in str_:
            out['utmzone'] = lines[i].strip(); i += 1
        elif '# Weight Matrix from VCM' in str_:
            out['isvcm'] = int(float(lines[i].split()[0])); i += 1
        elif str_.strip().startswith('Number of inputfiles:'):
            n = int(str_.split(':')[1])
            got = 0
            while got < n and i < len(lines):
                t = lines[i].strip(); i += 1
                if not t or t.startswith('#') or t.startswith('-'):
                    continue
                tok = t.split()
                # No Inv A&B C Weight VCM MC Path
                out['abccof'].append([float(tok[0]), float(tok[1]),
                                      float(tok[2]), float(tok[3])])
                out['weighs'].append(float(tok[4]))
                out['vcms'].append(tok[5])
                out['cinput'].append(tok[7])
                got += 1
    out['abccof'] = np.array(out['abccof'])
    out['weighs'] = np.array(out['weighs'])
    return out


# ----------------------------------------------------------------------
# simp I/O (sim_simp2fpara.m port)
# ----------------------------------------------------------------------
def simp2fpara(simp):
    """Read a simp file -> (fpara[n,10], zone str)."""
    with open(simp, 'r') as fid:
        fid.readline()
        tmp = fid.readline()
        zone = tmp.split(':', 1)[1].strip().replace(' ', '')
        fid.readline()  # number of faults line
        fid.readline()  # column header line
        data = np.loadtxt(fid)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data[:, :10], zone


def export_simp(fpara, outsimp, zone='46N'):
    """Write a simp file (10 columns, slip in meter)."""
    n = fpara.shape[0]
    with open(outsimp, 'w') as fid:
        fid.write('# Updated on %s\n' % __import__('datetime').date.today())
        fid.write('# UTM ZONE: %s\n' % zone)
        fid.write('# Number of faults: %d  ModelType: Rectangle\n' % n)
        fid.write('# x(km) y(km) str(deg) dip(deg) dep(km) wid(km) '
                  'leng(km) s_slip(m) d_slip(m) o_slip(m)\n')
        for row in fpara:
            fid.write(' '.join('%f' % v for v in row) + '\n')


# ----------------------------------------------------------------------
# fault geometry ports
# ----------------------------------------------------------------------
def rotaxs(x0, y0, strike, dip, cx0=0.0, cy0=0.0):
    """sim_rotaxs.m port"""
    strkr = np.radians(90 - strike)
    out = (np.asarray(x0, dtype=float) + 1j * np.asarray(y0, dtype=float)
           - (cx0 + 1j * cy0)) * cmath.exp(-1j * strkr)
    return np.real(out), np.imag(out) * cosd(dip)


def fparaconv(fpara, slocal, elocal):
    """sim_fparaconv.m port (cases needed by the smest chain: 0..5, 3, 7)."""
    fpara = np.array(fpara, dtype=float, copy=True)
    for nk in range(fpara.shape[0]):
        strike = fpara[nk, 2]
        dip = fpara[nk, 3]
        dep = fpara[nk, 4]
        wid = fpara[nk, 5]
        rlen = fpara[nk, 6]
        x0 = fpara[nk, 0]
        y0 = fpara[nk, 1]
        if slocal == 7:
            tfpara = fpara[nk, :].copy()
            tfpara[4] = 0
            fpara[nk, :] = fpara2whole(tfpara.reshape(1, -1), fpara[nk, 4])
            slocal = 0
        strkr = np.radians(90 - strike)
        cd = cosd(dip)
        if slocal == 0:
            ll = -0.5 * rlen - 1j * wid * cd
            lr = 0.5 * rlen - 1j * wid * cd
            ul = -0.5 * rlen + 0j
            ur = 0.5 * rlen + 0j
            sdep = wid * sind(dip) + dep
        elif slocal == 1:
            ll = 0 - 1j * wid * cd
            lr = rlen - 1j * wid * cd
            ul = 0 + 0j
            ur = rlen + 0j
            sdep = wid * sind(dip) + dep
        elif slocal == 2:
            ll = -rlen - 1j * wid * cd
            lr = 0 - 1j * wid * cd
            ul = -rlen + 0j
            ur = 0 + 0j
            sdep = wid * sind(dip) + dep
        elif slocal == 3:
            ll = -0.5 * rlen - 1j * (wid / 2) * cd
            lr = 0.5 * rlen - 1j * (wid / 2) * cd
            ul = -0.5 * rlen + 1j * (wid / 2) * cd
            ur = 0.5 * rlen + 1j * (wid / 2) * cd
            sdep = wid / 2 * sind(dip) + dep
        elif slocal == 4:
            ll = 0 - 0j
            lr = rlen - 0j
            ul = 0 + 1j * wid * cd
            ur = rlen + 1j * wid * cd
            sdep = dep
        elif slocal == 5:
            ll = -rlen - 0j
            lr = 0 - 0j
            ul = -rlen + 1j * wid * cd
            ur = 0 + 1j * wid * cd
            sdep = dep
        else:
            raise NotImplementedError('fparaconv slocal=%s not ported' % slocal)
        c0 = x0 + 1j * y0
        ul = c0 + ul * cmath.exp(1j * strkr)
        ur = c0 + ur * cmath.exp(1j * strkr)
        ll = c0 + ll * cmath.exp(1j * strkr)
        lr = c0 + lr * cmath.exp(1j * strkr)
        sd = sind(dip)
        if elocal == 0:
            x = (np.real(ur) + np.real(ul)) / 2
            y = (np.imag(ur) + np.imag(ul)) / 2
            sdep = sdep - wid * sd
        elif elocal == 1:
            x = np.real(ul); y = np.imag(ul)
            sdep = sdep - wid * sd
        elif elocal == 2:
            x = np.real(ur); y = np.imag(ur)
            sdep = sdep - wid * sd
        elif elocal == 3:
            x = (np.real(ur) + np.real(ul) + np.real(lr) + np.real(ll)) / 4
            y = (np.imag(ll) + np.imag(lr) + np.imag(ur) + np.imag(ul)) / 4
            sdep = sdep - wid / 2 * sd
        elif elocal == 4:
            x = np.real(ll); y = np.imag(ll)
            sdep = sdep - wid * sd
        elif elocal == 5:
            x = np.real(lr); y = np.imag(lr)
            sdep = sdep - wid * sd
        else:
            raise NotImplementedError('fparaconv elocal=%s not ported' % elocal)
        fpara[nk, 0] = x
        fpara[nk, 1] = y
        fpara[nk, 4] = sdep
    return fpara


def fpara2whole(fpara, rdepth, maxdepth=None):
    """sim_fpara2whole.m port"""
    fpara = np.array(fpara, dtype=float, copy=True)
    if maxdepth is None:
        maxdepth = sind(fpara[:, 3]) * fpara[:, 5] + rdepth
    maxdepth = np.asarray(maxdepth, dtype=float)
    if maxdepth.size < fpara.shape[0]:
        maxdepth = np.zeros(fpara.shape[0]) + maxdepth.ravel()[0]
    for p in range(fpara.shape[0]):
        xcent, ycent = fpara[p, 0], fpara[p, 1]
        rlen = fpara[p, 6]
        depth = fpara[p, 4]
        strike = fpara[p, 2]
        dip = fpara[p, 3]
        strkr = np.radians(90 - strike)
        ul = -0.5 * rlen + 0j
        ul = (xcent + 1j * ycent) + ul * cmath.exp(1j * strkr)
        rwidth = depth / sind(dip)
        rul = 0 * rlen + 1j * rwidth * cosd(dip)
        rur = 1 * rlen + 1j * rwidth * cosd(dip)
        rul = ul + rul * cmath.exp(1j * strkr)
        rur = ul + rur * cmath.exp(1j * strkr)
        fpara[p, 4] = 0
        fpara[p, 0] = (np.real(rul) + np.real(rur)) / 2
        fpara[p, 1] = (np.imag(rul) + np.imag(rur)) / 2
        fpara[p, 6 - 1] = (maxdepth[p] - rdepth) / sind(fpara[p, 3])
        top = rdepth
        topc = 0 * rlen - 1j * top / sind(dip) * cosd(dip)
        topc = (fpara[p, 0] + 1j * fpara[p, 1]) + topc * cmath.exp(1j * strkr)
        fpara[p, 0] = np.real(topc)
        fpara[p, 1] = np.imag(topc)
        fpara[p, 4] = rdepth
    return fpara


def fpara2dist(fpara, al, aw, dl, dw, dtype='w', rdepth=0, dampingfactor=1):
    """sim_fpara2dist.m port (single fault, types 'w'/'foc', any dampingfactor)

    dampingfactor == 1 mirrors sim_fpara2dist.m exactly. dampingfactor > 1
    follows the sim_fpara4G.m depth-growing loop used by the ps_smest
    chain (see the comment at that branch): refdepth is W*sind(dip) for
    'w' or plain W otherwise, each band is a dampingfactor==1 call (so
    'foc' re-anchors to the focal depth band by band), the along-strike
    budget is refreshed to the summed band length, and xsize/ysize grow
    by dampingfactor per band. The band bottom depth is the 'dc' corner
    of the first patch: z = dep + wid*sind(dip).
    """
    fpara = np.asarray(fpara, dtype=float).reshape(1, -1)
    if np.isnan(rdepth):
        rdepth = fpara[0, 4]
    if dampingfactor != 1:
        # Depth-growing patches. This MUST replicate sim_fpara4G.m lines
        # 133-170 (the loop ps_smest actually executes), NOT the similar
        # but different else branch inside sim_fpara2dist.m:
        #   - refdepth is W*sind(dip) for 'w', plain W otherwise (so 'foc'
        #     samples down to W km, unlike sim_fpara2dist's W*sind(dip));
        #   - every band call uses the ORIGINAL dtype and fault: each band
        #     is a dampingfactor==1 call, so the 'foc' focal-depth override
        #     applies band by band (this is why the loop must run BEFORE
        #     the foc conversion below);
        #   - the along-strike budget subflength is refreshed to the summed
        #     patch length of the band each iteration.
        if dtype.lower() == 'w':
            refdepth = (aw if aw else fpara[0, 5]) * sind(fpara[0, 3])
        else:
            refdepth = aw if aw else fpara[0, 5]
        subflength = al if al else fpara[0, 6]
        xsize = dl
        ysize = dw
        bands = []
        while rdepth < refdepth:
            npatch = int(np.fix(subflength / xsize))
            if npatch == 0:
                npatch = 1
            xsize = subflength / npatch
            tempfpara = fpara2dist(fpara, subflength, ysize, xsize, ysize,
                                   dtype, rdepth, 1)
            if tempfpara.shape[0] > 0:
                bands.append(tempfpara)
                # bottom depth of the band: 'dc' corner of the first patch,
                # z = dep + wid*sind(dip)
                iz = tempfpara[0, 4] + tempfpara[0, 5] * \
                    sind(tempfpara[0, 3])
            else:
                iz = refdepth + 1
            rdepth = iz
            subflength = float(np.sum(tempfpara[:, 6]))
            xsize = xsize * dampingfactor
            ysize = ysize * dampingfactor
        if not bands:
            return np.zeros((0, 10))
        return np.vstack(bands)
    if dtype.lower() == 'foc':
        print(' sim_fpara2dist -> foc is being used for fault sampling!')
        focfpara = fparaconv(fpara, 0, 3)
        focfpara[:, 5] = aw
        focfpara = fparaconv(focfpara, 3, 0)
        if focfpara[0, 4] > rdepth:
            rdepth = focfpara[0, 4]
        else:
            focfpara = fpara2whole(focfpara, rdepth)
        fpara = focfpara
        dtype = 'w'
    else:
        fpara = fpara2whole(fpara, rdepth)
    #
    pi = np.pi
    xcent, ycent = fpara[0, 0], fpara[0, 1]
    rlen = fpara[0, 6]
    width = fpara[0, 5]
    depth = fpara[0, 4]
    strike = fpara[0, 2]
    dip = fpara[0, 3]
    sslip = fpara[0, 7]
    dslip = fpara[0, 8]
    strkr = np.radians(90 - strike)
    uc = complex(xcent, ycent)
    if not al:
        al = rlen
    if not aw:
        aw = width
    raw = int(round(al / dl))
    dl = al / raw
    col = int(round(aw / dw))
    dfpara = np.zeros((raw * col, 10))
    if dtype.lower() == 'w':
        ll = -raw / 2 * dl - 1j * col * dw * cosd(dip)
    else:
        ll = -raw / 2 * dl - 1j * col * dw / sind(dip) * cosd(dip)
    ll = uc + ll * cmath.exp(1j * strkr)
    nop = 0
    for nr in range(1, raw + 1):
        for nc in range(1, col + 1):
            if dtype.lower() == 'w':
                dfpara[nop, 5] = dw
            else:
                dfpara[nop, 5] = dw / sind(dip)
            dfpara[nop, 6] = dl
            dfpara[nop, 2] = strike
            dfpara[nop, 3] = dip
            if dtype.lower() == 'w':
                tur = (nr - 0.5) * dl + 1j * dw * nc * cosd(dip)
                tur = ll + tur * cmath.exp(1j * strkr)
                dfpara[nop, 0] = np.real(tur)
                dfpara[nop, 1] = np.imag(tur)
                dfpara[nop, 4] = col * dw * sind(dip) - nc * dw * sind(dip) + depth
            else:
                tur = (nr - 0.5) * dl + 1j * dw / sind(dip) * nc * cosd(dip)
                tur = ll + tur * cmath.exp(1j * strkr)
                dfpara[nop, 0] = np.real(tur)
                dfpara[nop, 1] = np.imag(tur)
                dfpara[nop, 4] = col * dw - nc * dw + depth
            dfpara[nop, 7] = sslip
            dfpara[nop, 8] = dslip
            nop += 1
    return dfpara


def fpara2index(fpara):
    """sim_fpara2index.m port -> (findex[n,7], tfpara reordered)"""
    fpara = np.asarray(fpara, dtype=float)
    udepth = np.sort(np.unique(fpara[:, 4]))
    findex = np.zeros((fpara.shape[0], 7))
    tfpara = []
    counter = 0
    for ni in range(udepth.size):
        rows = np.where(fpara[:, 4] == udepth[ni])[0]
        cfpara = fpara[rows, :]
        x0, y0 = cfpara[:, 0], cfpara[:, 1]
        cx, cy = rotaxs(x0, y0, np.mean(cfpara[:, 2]), 90,
                        np.mean(x0), np.mean(y0))
        if np.mod(np.mean(cfpara[:, 2]), 90) > 40:
            cx = cx - np.min(cx)
            subindex = np.argsort(cx, kind='stable')
        else:
            # NOTE: sim_fpara2index calls sim_rotaxs with dip=90, so the cy
            # key equals imag*cosd(90) ~ 1e-16 * geometry, i.e. pure floating
            # point noise for along-strike-aligned patch rows. MATLAB's sort
            # then effectively keeps the original row order. Reproduce that
            # by treating numerically-tied keys as ties (stable -> identity).
            cy = cy - np.min(cy)
            scale = max(1.0, float(np.max(np.abs(cy))))
            if np.ptp(cy) <= 1e-9 * scale:
                subindex = np.arange(cy.size)
            else:
                subindex = np.argsort(cy, kind='stable')
        cfpara = cfpara[subindex, :]
        for nj in range(subindex.size):
            counter += 1
            bd = np.zeros(4)
            if cfpara[nj, 4] == np.min(udepth):
                bd[0] = 1
            if cfpara[nj, 4] == np.max(udepth):
                bd[1] = 1
            if nj == 0:
                bd[2] = 1
            if nj == subindex.size - 1:
                bd[3] = 1
            findex[counter - 1, :] = [counter, ni + 1, nj + 1, bd[0], bd[1],
                                      bd[2], bd[3]]
            tfpara.append(cfpara[nj, :])
    return findex, np.array(tfpara)


def fpara2lapv2(fpara):
    """sim_fpara2lapv2.m port -> lap (n x n), identical to slap/dlap"""
    fpara = np.asarray(fpara, dtype=float)
    numf = fpara.shape[0]
    mstr = np.mean(fpara[:, 2])
    x0, y0 = fpara[0, 0], fpara[0, 1]
    cx, _ = rotaxs(fpara[:, 0], fpara[:, 1], mstr, 90, x0, y0)
    cy = fpara[:, 4]
    slap = np.zeros((numf, numf))
    for ni in range(numf):
        adist = np.sqrt((cx - cx[ni]) ** 2 + (cy - cy[ni]) ** 2)
        # quantize the key: geometrically equidistant neighbors differ in the
        # last ulp only; MATLAB's sort sees them as ties and keeps index
        # order, so collapse the noise before the stable sort (1e-13 km)
        key = np.round(adist, 13)
        ind = np.argsort(key, kind='stable')
        iend = min(ind.size, 17)
        idx = ind[1:iend]
        rdist = np.sqrt((fpara[ni, 0] - fpara[idx, 0]) ** 2 +
                        (fpara[ni, 1] - fpara[idx, 1]) ** 2 +
                        (fpara[ni, 4] - fpara[idx, 4]) ** 2)
        for nj in range(iend - 1):
            slap[ni, idx[nj]] = -1.0 / rdist[nj]
        slap[ni, ni] = np.sum(np.abs(1.0 / rdist))
    return slap


def laps2lap(laps):
    """sim_laps2lap.m port"""
    n = sum(c.shape[0] for c in laps)
    lap = np.zeros((n, n))
    off = 0
    for clap in laps:
        m = clap.shape[0]
        lap[off:off + m, off:off + m] = clap
        off += m
    return lap


def bdconstraints(fpara, ilbs, ilbd, iubs, iubd, whichnon):
    """sim_fpara2bdconstraints.m port -> (lb[2n], ub[2n])"""
    fpara = np.asarray(fpara, dtype=float)
    nf = fpara.shape[0]
    findex, _ = fpara2index(fpara)
    sf9 = np.zeros(nf) + iubs
    df9 = np.zeros(nf) + iubd
    sf9[findex[:, 3] == 1] = ilbs   # up
    sf9[findex[:, 4] == 1] = ilbs   # bottom
    sf9[findex[:, 5] == 1] = ilbs   # left
    sf9[findex[:, 6] == 1] = ilbs   # right
    df9[findex[:, 3] == 1] = ilbd
    df9[findex[:, 4] == 1] = ilbd
    df9[findex[:, 5] == 1] = ilbd
    df9[findex[:, 6] == 1] = ilbd
    nbound = 1
    for letter in whichnon:
        L = letter.upper()
        if L == 'L':
            sf9[findex[:, 5] == 1] = iubs
            df9[findex[:, 5] == 1] = iubd
        elif L == 'R':
            sf9[findex[:, 6] == 1] = iubs
            df9[findex[:, 6] == 1] = iubd
        elif L == 'U':
            sf9[findex[:, 3] == 1] = iubs
            df9[findex[:, 3] == 1] = iubd
        elif L == 'B':
            sf9[findex[:, 4] == 1] = iubs
            df9[findex[:, 4] == 1] = iubd
            nbound = 0
    if nbound == 1:
        sf9[findex[:, 4] == 1] = ilbs
        df9[findex[:, 4] == 1] = ilbs
    lb = np.concatenate([np.zeros(nf) + ilbs, np.zeros(nf) + ilbd])
    ub = np.concatenate([sf9, df9])
    return lb, ub


def fpara2lap_bydist(fpara, smoothingmodel='SXYZ'):
    """sim_fpara2lap_bydist.m port: 8-nearest-patch distance Laplacian.

    Each patch row connects to its 8 nearest neighbours (by patch-center
    distance) with weights -1/d; the diagonal holds the sum of weights.
    Rows are NOT symmetric, matching the MATLAB original.
    NOTE: the 'SXYZ' branch of the MATLAB source (2017-2025 copies) has a
    syntax error and can never have run; the strike-distance term is
    implemented here as intended. 'XZ' follows the original formula
    (Cz term; the MATLAB copy-paste used Cx/Cy).
    Patch centers are computed with the same complex arithmetic as
    sim_fpara2corners(fpara,'cc').
    """
    fpara = np.asarray(fpara, dtype=float)
    n = fpara.shape[0]
    lap = np.zeros((n, n))
    x0, y0, dep = fpara[:, 0], fpara[:, 1], fpara[:, 4]
    wid, rlen = fpara[:, 5], fpara[:, 6]
    strkr = np.radians(90. - fpara[:, 2])
    dipr = np.radians(fpara[:, 3])
    ul = -0.5 * rlen + 0j
    ur = 0.5 * rlen + 0j
    ll = -0.5 * rlen - 1j * wid * np.cos(dipr)
    lr = 0.5 * rlen - 1j * wid * np.cos(dipr)
    cc = (x0 + 1j * y0) + 0.25 * (ul + ur + ll + lr) * np.exp(1j * strkr)
    cx, cy = cc.real - 0.01, cc.imag - 0.01   # -0.01: avoid the 1/0 term
    cz = dep + 0.5 * wid * np.sin(dipr) - 0.01
    strikes = fpara[:, 2]
    sm = str(smoothingmodel).upper()
    for ni in range(n):
        if sm == 'SXYZ':
            dist = np.sqrt((cx - cx[ni]) ** 2 + (cy - cy[ni]) ** 2
                           + (cz - cz[ni]) ** 2
                           + (strikes - strikes[ni]) ** 2)
        elif sm == 'XYZ':
            dist = np.sqrt((cx - cx[ni]) ** 2 + (cy - cy[ni]) ** 2
                           + (cz - cz[ni]) ** 2)
        elif sm == 'XY':
            dist = np.sqrt((cx - cx[ni]) ** 2 + (cy - cy[ni]) ** 2)
        elif sm == 'XZ':
            dist = np.sqrt((cx - cx[ni]) ** 2 + (cz - cz[ni]) ** 2)
        elif sm == 'YZ':
            dist = np.sqrt((cz - cz[ni]) ** 2 + (cy - cy[ni]) ** 2)
        else:
            raise ValueError('unknown smoothing model: %s' % smoothingmodel)
        sorind = np.argsort(dist, kind='stable')
        negd = 1. / dist[sorind[1:9]]
        lap[ni, ni] = negd.sum()
        lap[ni, sorind[1:9]] = -negd
    return lap


# ----------------------------------------------------------------------
# Batched Okada 2D kernel: evaluate many patches against all observation
# points in one sweep (all elementwise ops broadcast over (P, N)), to
# avoid per-patch kernel-launch overhead. Formulas replicate
# pokada_cupy._dc2dtodis_dev exactly (same op order per element), so
# results are elementwise identical to the per-patch loop.
# ----------------------------------------------------------------------
def _msrectg_batched(xp, ALP, XI, ET, Q, SD, CD):
    """
    Vectorized MSRECTG_OKADA over (P, N) arrays, evaluated for unit
    strike-slip and unit dip-slip simultaneously (tensile DISL3 == 0).

    Per-patch scalars (SD, CD) arrive as (P, 1) column vectors and broadcast
    against the (P, N) coordinate arrays. Returns strike (U1s,U2s,U3s) and
    dip (U1d,U2d,U3d) displacement components.
    """
    F0 = 0.
    F1 = 1.
    F2 = 2.
    PI2 = 6.283185307179586
    #
    XI2 = XI ** 2
    ET2 = ET ** 2
    Q2  = Q ** 2
    R2  = XI2 + ET2 + Q2
    R   = xp.sqrt(R2)
    D   = ET * SD - Q * CD
    Y   = ET * CD + Q * SD
    RET = xp.maximum(R + ET, F0)          # RET[RET<F0] = F0
    RD  = R + D
    #
    with np.errstate(divide='ignore', invalid='ignore'):
        TT  = xp.where(Q != F0, xp.arctan(XI * ET / (Q * R)), F0)
        RE  = xp.where(RET != F0, F1 / RET, F0)
        DLE = xp.where(RET != F0, xp.log(RET), -xp.log(R - ET))
        RRX = F1 / (R * (R + XI))
        RRE = RE / R
        # branch CD == 0
        RD2 = RD * RD
        A1z = -ALP / F2 * XI * Q / RD2
        A3z = ALP / F2 * (ET / RD + Y * Q / RD2 - DLE)
        A4z = -ALP * Q / RD
        A5z = -ALP * XI * SD / RD
        # branch CD != 0
        TD  = SD / CD
        X   = xp.sqrt(XI2 + Q2)
        A5n = xp.where(XI != F0,
                       ALP * F2 / CD *
                       xp.arctan((ET * (X + Q * CD) + X * (R + X) * SD) /
                                 ((R + X) * XI * CD)), F0)
        A4n = ALP / CD * (xp.log(RD) - SD * DLE)
        A3n = ALP * (Y / RD / CD - DLE) + TD * A4n
        A1n = -ALP / CD * XI / RD - TD * A5n
    iszero = (CD == F0)
    A1 = xp.where(iszero, A1z, A1n)
    A3 = xp.where(iszero, A3z, A3n)
    A4 = xp.where(iszero, A4z, A4n)
    A5 = xp.where(iszero, A5z, A5n)
    A2 = -ALP * DLE - A3
    #
    ZERO = XI * F0
    REQ = RRE * Q
    # ----- STRIKE-SLIP CONTRIBUTION (unit DISL1) -----
    U1s = -(REQ * XI + TT + A1 * SD) / PI2
    U2s = -(REQ * Y + Q * CD * RE + A2 * SD) / PI2
    U3s = -(REQ * D + Q * SD * RE + A4 * SD) / PI2
    # ----- DIP-SLIP CONTRIBUTION (unit DISL2) -----
    SDCD = SD * CD
    U1d = -(Q / R - A3 * SDCD) / PI2
    U2d = -(Y * Q * RRX + CD * TT - A1 * SDCD) / PI2
    U3d = -(D * Q * RRX + SD * TT - A5 * SDCD) / PI2
    #
    return U1s, U2s, U3s, U1d, U2d, U3d


def _dc2dtodis_batched(fpara_batch, x, y, alpha, dtype):
    """
    Batched port of pokada_cupy._dc2dtodis_dev for (P, 10) fpara rows
    sharing one observation cloud x, y (N,). Returns (P, N) E/N/U on the
    same backend as x/y. Vertical patches (dip == 90) must be handled by
    the caller (see oksargreen); NaN patches are flagged, not offset here.
    """
    xp = pokada._xp()
    fp = np.asarray(fpara_batch, dtype='float64')
    P  = fp.shape[0]
    #
    # --- okada-frame coordinate transform (batched geo2okada2d) ---
    xstart, ystart = fp[:, 0], fp[:, 1]
    strike, dip    = fp[:, 2], fp[:, 3]
    width, flen    = fp[:, 5], fp[:, 6]
    dipr = np.where(dip == 90., 89.9999, dip)
    ll   = -flen / 2 - 1j * (width * np.cos(dipr / 180. * np.pi))
    skr  = 1j * (90. - strike) * np.pi / 180.
    lld  = (xstart + 1j * ystart) + ll * np.exp(skr)
    comxy = xp.empty(x.shape, dtype='complex')
    comxy.real = x
    comxy.imag = y
    pokadaxy = (comxy[None, :] - xp.asarray(lld)[:, None]) * \
        xp.asarray(np.exp(-skr))[:, None]
    fx = pokadaxy.real.astype(dtype)
    fy = pokadaxy.imag.astype(dtype)
    #
    SD  = np.sin(fp[:, 3] / 180 * np.pi)
    CD  = np.cos(fp[:, 3] / 180 * np.pi)
    DEP = fp[:, 4] + fp[:, 5] * SD
    SDd = xp.asarray(SD)[:, None]
    CDd = xp.asarray(CD)[:, None]
    DEPd = xp.asarray(DEP)[:, None]
    FLEN = xp.asarray(flen)[:, None]
    WID  = xp.asarray(width)[:, None]
    #
    # --- okadaDC2D: 4 corner contributions accumulated with SIGN ---
    Pxy = fy * CDd + DEPd * SDd
    Qxy = fy * SDd - DEPd * CDd
    Us = [fx * 0., fx * 0., fx * 0.]
    Ud = [fx * 0., fx * 0., fx * 0.]
    for k in (1, 2):
        ET = Pxy - (0. if k == 1 else WID)
        for j in (1, 2):
            XI = fx - (0. if j == 1 else FLEN)
            SIGN = 1. if (j + k) != 3 else -1.
            XI = xp.where(XI != 0., XI, 0.0001)
            ETc = xp.where(ET != 0., ET, 0.0001)
            DU = _msrectg_batched(xp, alpha, XI, ETc, Qxy, SDd, CDd)
            for i in range(3):
                Us[i] = Us[i] + SIGN * DU[i]
                Ud[i] = Ud[i] + SIGN * DU[i + 3]
    #
    # --- rotate back to geographic E/N ---
    skr2 = xp.asarray(np.exp(1j * (90. - strike) * np.pi / 180.))[:, None]
    disxys = (Us[0] + 1j * Us[1]) * skr2
    disxyd = (Ud[0] + 1j * Ud[1]) * skr2
    oute_s, outn_s, outu_s = disxys.real, disxys.imag, Us[2]
    oute_d, outn_d, outu_d = disxyd.real, disxyd.imag, Ud[2]
    return oute_s, outn_s, outu_s, oute_d, outn_d, outu_d


# ----------------------------------------------------------------------
# Green function (sim_oksargreenALP.m ELA branch, isopening==0)
# ----------------------------------------------------------------------
def oksargreen(wfpara, inp, alpha):
    """
    Build [sgreen dgreen], columns = per-patch strike-slip (rake 0) and
    dip-slip (rake 90) unit-slip LOS Green functions.
    inp columns: x y obs los_e los_n los_u w

    Coordinates and LOS vectors are transferred to the compute device
    (GPU when available) once. All non-vertical patches are evaluated in
    one batched sweep (_dc2dtodis_batched, (P, N) arrays); only vertical
    patches or numerical singularities (NaN) fall back to the per-patch
    kernel. Only the final Green matrix moves back to the host.
    """
    wfpara = np.asarray(wfpara, dtype=float)
    n = inp.shape[0]
    ndim = wfpara.shape[0]
    dt = np.float64
    xp = pokada._xp()
    x = pokada._to_dev(inp[:, 0], dt)
    y = pokada._to_dev(inp[:, 1], dt)
    le = pokada._to_dev(inp[:, 3], dt)
    ln = pokada._to_dev(inp[:, 4], dt)
    lu = pokada._to_dev(inp[:, 5], dt)
    sgreen = xp.zeros((n, ndim), dtype=dt)
    dgreen = xp.zeros((n, ndim), dtype=dt)
    #
    # split into batchable (dip != 90) and per-patch fallback rows
    isvert = wfpara[:, 3] == 90.
    batch_idx = np.where(~isvert)[0]
    solo_idx = np.where(isvert)[0]
    #
    if batch_idx.size:
        es, ns_, us, ed, nd_, ud = _dc2dtodis_batched(
            wfpara[batch_idx, :], x, y, alpha, dt)
        los_s = es * le[None, :] + ns_ * ln[None, :] + us * lu[None, :]
        los_d = ed * le[None, :] + nd_ * ln[None, :] + ud * lu[None, :]
        # rows containing NaN (surface-trace singularity) -> per-patch
        bad = xp.isnan(los_s).any(axis=1)
        bad = pokada._to_host(bad).astype(bool)
        bad |= pokada._to_host(xp.isnan(los_d).any(axis=1))
        good = ~bad
        if good.any():
            gi = batch_idx[good]
            sgreen[:, gi] = los_s[good, :].T
            dgreen[:, gi] = los_d[good, :].T
        solo_idx = np.concatenate([solo_idx, batch_idx[bad]])
    #
    for nd in solo_idx:
        fp = wfpara[nd, :].copy()
        # strike-slip basis, rake = 0 deg
        fp[7] = cosd(0.0)
        fp[8] = sind(0.0)
        fp[9] = 0.0
        e, nn, u = pokada._dc2dtodis_dev(fp, x, y, alpha, dt)
        sgreen[:, nd] = e * le + nn * ln + u * lu
        # dip-slip basis, rake = 90 deg
        fp[7] = cosd(90.0)
        fp[8] = sind(90.0)
        e, nn, u = pokada._dc2dtodis_dev(fp, x, y, alpha, dt)
        dgreen[:, nd] = e * le + nn * ln + u * lu
    if pokada._GPU_OK and pokada.GPU:
        import cupy as cp
        cp.cuda.Stream.null.synchronize()
    return np.hstack([pokada._to_host(sgreen), pokada._to_host(dgreen)])


# ----------------------------------------------------------------------
# solvers
# ----------------------------------------------------------------------
def sim_nnls(C, d):
    """
    sim_nnls.m port (Lawson-Hanson NNLS with normal equations + incremental
    Cholesky updates, including the tt<=AA*tol -> 1e300 singular guard).
    """
    C = np.asarray(C, dtype=float)
    d = np.asarray(d, dtype=float).ravel()
    m, n = C.shape
    maxiter = int(np.ceil(4 * n)) * 100
    P = np.zeros(n, dtype=bool)
    x = np.zeros(n)
    z = np.zeros(n)
    A = C.T @ C
    b = C.T @ d
    w = b.copy()
    wsc0 = np.sqrt(np.sum(w ** 2))
    wsc = np.zeros(n)
    tol = 3 * np.finfo(float).eps
    accy = 1
    pn1 = 0
    pn = np.zeros(n, dtype=int)
    topz = np.zeros(n) + 1e100
    ind = True
    LL = np.zeros((0, 0))
    UU = np.zeros((0, 0))
    iter_ = 0
    while True:
        if ind and (np.all(P) or np.all(w[~P] <= wsc[~P])):
            if accy != 1:
                break
            accy = 2
            ind = False
        if ind:
            ind1 = np.where(~P)[0]
            cand = w[ind1] - wsc[ind1]
            ind2 = np.argmax(cand)
            ind1 = ind1[ind2]
            P[ind1] = True
            pn2 = pn1 + 1
            pn[pn2 - 1] = ind1
        while True:
            iter_ += 1
            if iter_ >= 2 * n:
                if iter_ > maxiter:
                    print('warning: nnls failed to converge in %d iterations' % iter_)
                    return x
                elif iter_ % n == 0:
                    wsc = (wsc + wsc0 * tol) * 2
            z[:] = 0
            if accy >= 2:
                z[P] = np.linalg.lstsq(C[:, P], d, rcond=None)[0]
            else:
                for i in range(pn1, pn2):
                    i1 = i
                    if LL.shape[0] < i1:
                        pass
                    t = np.linalg.solve(LL[:i1, :i1], A[pn[:i1], pn[i]]) if i1 > 0 else np.zeros(0)
                    AA = A[pn[i], pn[i]]
                    tt = AA - t @ t
                    if tt <= AA * tol:
                        tt = 1e300
                    else:
                        tt = np.sqrt(tt)
                    newLL = np.zeros((i1 + 1, i1 + 1))
                    newUU = np.zeros((i1 + 1, i1 + 1))
                    if i1 > 0:
                        newLL[:i1, :i1] = LL[:i1, :i1]
                        newUU[:i1, :i1] = UU[:i1, :i1]
                    newLL[i1, :i1] = t
                    newLL[i1, i1] = tt
                    newUU[:i1, i1] = t
                    newUU[i1, i1] = tt
                    LL = newLL
                    UU = newUU
                pn1 = pn2
                t = np.linalg.solve(LL, b[pn[:pn1]])
                z[pn[:pn1]] = np.linalg.solve(UU, t)
            pn1 = pn2
            zP = z[P]
            if np.all(zP >= 0):
                x = z
                if accy < 2:
                    w = b - A @ x
                else:
                    w = C.T @ (d - C @ x)
                wsc[P] = np.maximum(wsc[P], 2 * np.abs(w[P]))
                ind = True
                break
            ind1 = np.where(z < 0)[0]
            denom = x[ind1] - z[ind1] + np.finfo(float).tiny
            alpha_r, ind2 = np.min(x[ind1] / denom), np.argmin(x[ind1] / denom)
            ind1 = ind1[ind2]
            if x[ind1] == 0 and ind:
                w = C.T @ (d - C @ z)
                wsc[ind1] = (np.abs(w[ind1]) + wsc[ind1]) * 2
            P[ind1] = False
            x = x - alpha_r * (x - z)
            # remove ind1 from the permutation set
            pos = np.where(pn == ind1)[0][0]
            pn[pos:-1] = pn[pos + 1:]
            pn[-1] = 0
            pn1 = pn1 - 1
            pn2 = pn2 - 1
            if accy < 2:
                LL = LL[:pn1, :pn1]
                UU = UU[:pn1, :pn1]
            ind = True
    return x


def cgls_bvls(A, b, l=None, u=None, crit=None, itern=None, std=None, x0=None):
    """cgls_bvls.m port (bounded CGLS with clipping, identical stopping)."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    Ac = A.shape[1]
    if crit is None:
        crit = 10e-10
    if itern is None:
        itern = Ac
    if std is None:
        std = np.zeros(b.size)
    crit2 = Ac * crit ** 2
    X = np.zeros(Ac) if x0 is None else np.asarray(x0, dtype=float).ravel()
    bsq = np.sum(b ** 2)
    xi = A @ X - b
    rp = np.sum(xi ** 2)
    g = -(A.T @ xi)
    h = g.copy()
    qual = 4
    for it in range(1, 100 * Ac + 1):
        xi = A @ h
        anum = np.sum(g * h)
        aden = np.sum(xi ** 2)
        if aden == 0:
            print('very singular matrix')
        anum = anum / aden
        X = X + anum * h
        X = np.clip(X, l, u)
        xj = A @ X - b
        xj[np.abs(xj) <= std] = 0
        rsq = np.sum(xj ** 2)
        if rsq == rp or rsq <= bsq * crit2 or it == itern:
            qual = 1
            return X, rsq, qual
        rp = rsq
        xi = A.T @ xj
        gg = np.sum(g ** 2)
        dgg = np.sum((xi + g) * xi)
        if gg == 0:
            qual = 3
            print('gg=0')
            X[:] = np.inf
            return X, rsq, qual
        g = -xi
        h = g + dgg / gg * h
    return X, rsq, qual


def green4lapweight(green, obs, amfactor):
    """sim_green4lapweight.m port"""
    dims2 = green.shape[1]
    w = np.zeros((dims2, dims2))
    for ni in range(dims2):
        cgreen = green[:, ni]
        # bounded scalar least squares min||g*x-obs||, 0<=x<=200
        gtg = cgreen @ cgreen
        x = 0.0
        if gtg > 0:
            x = (cgreen @ obs) / gtg
            x = min(max(x, 0.0), 200.0)
        res = np.std(obs - cgreen * x, ddof=1)
        w[ni, :] = res
    w = np.exp(w) / np.mean(np.exp(w))
    minv, maxv = np.min(w), np.max(w)
    if amfactor <= 0.95:
        amfactor = 1
    rng = [0.95, amfactor]
    w = (w - minv) / (maxv - minv) * (rng[1] - rng[0]) + rng[0]
    return w


# ----------------------------------------------------------------------
# main entry: psmest
# ----------------------------------------------------------------------
def psmest(cfgfile, check=False):
    """
    Run the distributed slip inversion (ps_smest/sim_smest port).

    Parameters
    ----------
    cfgfile : str   SM cfg file (same format as MATLAB ps_smest)
    check   : bool  compare intermediate products against the MATLAB
                    reference <cfgdir>/<bname>_No<F>Fault_Dip<dip>.mat
                    and SMEST.mat when they exist.

    Returns
    -------
    result dict with disf, dismodel (n x 3), osim, smest (per alpha),
            input, abc, G, lap, lb, ub, mrakecons, cfg info.
    """
    cfgdir = os.path.dirname(os.path.abspath(cfgfile))
    info = get_smcfg(cfgfile)
    if info is None:
        return None
    # paths in the sm cfg are relative to its own directory (MATLAB uses CWD)
    unifmat = info['unifmat'] if os.path.isabs(info['unifmat']) \
        else os.path.join(cfgdir, info['unifmat'])
    unifinp = info['unifinp'] if os.path.isabs(info['unifinp']) \
        else os.path.join(cfgdir, info['unifinp'])

    # ---- fault model ----
    # Two modes (sim_smest.m):
    #   indist == NULL : uniform model (mat outfpara best / simp) that is
    #                    discretized automatically below;
    #   indist given   : the discretized subfaults are read from that
    #                    simp AS IS (sim_dist4inv), fpara = disf(1,:) is
    #                    only bookkeeping for the mdip machinery.
    indist = info['indist'] if os.path.isabs(info['indist']) \
        else os.path.join(cfgdir, info['indist'])
    use_indist = info['indist'].upper() != 'NULL'
    if use_indist and not os.path.exists(indist):
        raise SystemExit('indist subfault model not found: %s' % indist)
    if use_indist:
        disf_in, _ = simp2fpara(indist)
        fpara = disf_in[[0]]
    elif unifmat.lower().endswith('.mat'):
        import scipy.io
        mat = scipy.io.loadmat(unifmat)
        outstd = mat['outstd']
        fpara = mat['outfpara'][0, int(np.argmin(outstd[:, 0]))]
    else:
        fpara, zone = simp2fpara(unifmat)

    nf = fpara.shape[0]

    # ---- mdip (abicang(1)==0 branch, single dip) ----
    if info['abicang'][0] != 0 and use_indist:
        raise NotImplementedError(
            'ABIC dip search with a given discretized model (indist) is '
            'not supported; set the ABIC flag to 0')
    if info['abicang'][0] == 0:
        mdip = np.array([[1, 4, fpara[0, 3], 4]], dtype=float)
    else:
        a = info['abicang']
        angs = np.arange(a[2], a[4] + 1e-9, a[3])
        mdip = np.zeros((angs.size, 3))
        mdip[:, 0] = a[0]
        mdip[:, 1] = a[1]
        mdip[:, 2] = angs

    extendingtype = info['extendingtype']
    outmat = info['unifouts']

    # ---- run log (console + <cfgdir>/<bname>/<bname>.log) ----
    import pslog
    logfile = os.path.join(cfgdir, info['bname'], info['bname'] + '.log')
    log = pslog.RunLog('psmest', logfile)
    log.header(sys.argv, cfg=os.path.abspath(cfgfile),
               unifmat=info['unifmat'], unifinp=info['unifinp'],
               indist=info['indist'], nfaults=nf,
               extendingtype=info['extendingtype'],
               dampingfactor=info['dampingfactor'],
               smoothing=info['unifsmps'], maxvalue=info['maxvalue'],
               outmat=outmat)

    def nfloat(s, n, name):
        v = [float(t) for t in str(s).split()]
        if len(v) < n:
            v = v + [v[0]] * (n - len(v))
        return np.array(v[:n])

    wid = nfloat(info['unifwid'], nf, 'wid')
    ln_ = nfloat(info['uniflen'], nf, 'len')
    px = nfloat(info['uniflsize'], nf, 'px')
    py = nfloat(info['unifwsize'], nf, 'py')
    if info['topdepth']:
        topdepth = np.array(info['topdepth'], dtype=float)
    else:
        topdepth = np.zeros(nf)

    tmp = [float(t) for t in str(info['unifsmps']).split()]
    alpha = np.array(tmp)
    if alpha.size < 3:
        alpha = np.array([alpha[0]] * 3)
    alpha = np.arange(alpha[0], alpha[1] + 1e-12, alpha[2])

    minscale = float(info['minscale'])

    # ---- boundary constraints (bdconts) ----
    bnds = [float(t) for t in str(info['bdconts']).split()]
    bnds = np.array(bnds[:4 * nf]).reshape(4, nf, order='F')
    txt = ['L', 'R', 'U', 'B']
    bdcontsc = []
    for nof in range(nf):
        letters = [txt[ni] for ni in range(4) if bnds[ni, nof] == 1]
        bdcontsc.append(letters)

    # ---- mdip loop (dip update; foc handled like sim_smest) ----
    results = []
    for nag in range(mdip.shape[0]):
        fpara_ = fpara.copy()
        if int(mdip[nag, 0]) > fpara_.shape[0]:
            print('You set a big ABIC coefficient...')
            return None
        if extendingtype.lower() == 'foc':
            cfpara = fparaconv(fpara_[int(mdip[nag, 0]) - 1, :].reshape(1, -1), 0, 3)
            cfpara[0, int(mdip[nag, 1]) - 1] = mdip[nag, 2]
            fpara_[int(mdip[nag, 0]) - 1, :] = fparaconv(cfpara, 3, 0)
        else:
            fpara_[int(mdip[nag, 0]) - 1, int(mdip[nag, 1]) - 1] = mdip[nag, 2]

        # ---- read data (sim_sminpudata port) ----
        ucfg = read_uniform_cfg(unifinp)
        cinput = ucfg['cinput']
        # resolve relative data paths against the uniform cfg directory
        inpdf = os.path.dirname(os.path.abspath(unifinp))
        cinput_full = [c if os.path.isabs(c) else os.path.join(inpdf, c)
                       for c in cinput]
        abccof = ucfg['abccof']
        weighs = ucfg['weighs']
        datas = [np.loadtxt(c) for c in cinput_full]
        dweight = np.concatenate([d[:, 6] * weighs[ni]
                                  for ni, d in enumerate(datas)])
        # sim_mergin port: abc-enabled datasets come first in `input`
        index_abc = [ni for ni in range(len(datas)) if abccof[ni, 1] == 1]
        index_no = [ni for ni in range(len(datas)) if abccof[ni, 1] != 1]
        am = []
        for ni in index_abc:
            inp = datas[ni]
            tmp1 = inp[:, 0:2] if abccof[ni, 2] == 1 else np.zeros((inp.shape[0], 0))
            tmp2 = np.ones((inp.shape[0], 1)) if abccof[ni, 3] == 1 else np.zeros((inp.shape[0], 0))
            am.append(np.hstack([tmp1, tmp2]))
        am = np.vstack(am) if am else np.zeros((0, 0))
        input_ = np.vstack([datas[ni] for ni in index_abc + index_no])

        # vcm handling (isvcm==0 -> scalar 1)
        vcm = 1.0

        # ---- Green-function cache (sim_smest matname mechanism, npz) ----
        # Each mdip iteration caches disf/G/lap/lb/ub/mrakecons so reruns
        # skip fault discretization and Green's function computation.
        # Data (input_/dweight/am) is always re-read from the .inp files;
        # weight.info is applied after the cache, so weight tuning does
        # NOT require deleting the cache. A parameter mismatch (patch
        # sizes, plane size, topdepth, elastic property, coordinates or
        # point count of the data) forces recomputation.
        outdir0 = os.path.join(cfgdir, info['bname'])
        os.makedirs(outdir0, exist_ok=True)
        cachename = os.path.join(
            outdir0, '%s_No%dFault_Dip%g.npz'
            % (info['bname'], int(mdip[nag, 0]), mdip[nag, 2]))
        cached = None
        if os.path.exists(cachename):
            try:
                c = np.load(cachename, allow_pickle=False)
                pars = np.concatenate([np.atleast_1d(ln_.ravel()),
                                       np.atleast_1d(wid.ravel()),
                                       np.atleast_1d(px.ravel()),
                                       np.atleast_1d(py.ravel()),
                                       np.atleast_1d(topdepth.ravel())])
                ok = (c['pars'].shape == pars.shape
                      and bool(np.all(c['pars'] == pars))
                      and float(c['elasticALP']) == info['elasticALP']
                      and str(c['indist']) == str(info['indist'])
                      and str(c['refoksar']) == str(info['refoksar'])
                      and c['xydep'].shape == input_[:, :3].shape
                      and bool(np.all(c['xydep'] == input_[:, :3])))
                if ok:
                    cached = c
                    print('PSMEST: Green matrix cache found, loading %s'
                          % os.path.basename(cachename))
                else:
                    print('PSMEST: cache %s outdated (parameters or data '
                          'changed), recomputing...' % os.path.basename(cachename))
            except Exception as e:
                print('PSMEST: unreadable cache %s (%s), recomputing...'
                      % (os.path.basename(cachename), e))

        if cached is not None:
            disf = cached['disf']
            G = cached['G']
            lap = cached['lap']
            lb = cached['lb']
            ub = cached['ub']
            mrakecons = cached['mrakecons']
        else:
            # ---- discretize (sim_fpara4G / sim_dist4inv branches) ----
            wfpara = []
            laps = []
            lb_s, ub_s, lb_d, ub_d = [], [], [], []
            mrakecons = []
            rakecons = info['rakecons']
            lap_ext = None
            if use_indist:
                # sim_dist4inv: use the given subfaults AS IS. Col 8 of
                # the discretized simp is the per-patch slip bound /
                # boundary code (1/2/3/4 = U/B/R/L edge code, >=10 bound,
                # 0 forbidden); enabled edge codes (cfg Boundary zero,
                # 1 = disabled) are relaxed to 2000, any remaining value
                # < 10 becomes 0.
                tem = disf_in.copy()
                tem[:, 7] = 0
                tem[:, 8] = 0
                ubc = disf_in[:, 7].copy()
                for letter in bdcontsc[0]:      # whichnon{1} in MATLAB
                    if letter == 'L':
                        ubc[ubc == 3] = 2000
                    elif letter == 'R':
                        ubc[ubc == 4] = 2000
                    elif letter == 'U':
                        ubc[ubc == 1] = 2000
                    elif letter == 'B':
                        ubc[ubc == 2] = 2000
                ubc[ubc < 10] = 0
                lb_s.append(np.zeros(tem.shape[0]) + 0)
                ub_s.append(ubc)
                lb_d.append(np.zeros(tem.shape[0]) + 0)
                ub_d.append(ubc)
                curcons = np.zeros((tem.shape[0], 4))
                curcons[:, 0] = rakecons[0, 0]  # single global rakecons row
                curcons[:, 1] = rakecons[0, 1]
                curcons[:, 2] = rakecons[0, 2]
                # col 4 stays 0: the per-group override below then leaves
                # every patch untouched, as in MATLAB (mrakecons(:,4)==0)
                mrakecons.append(curcons)
                wfpara.append(tem)
                # external smoothing matrix: <indist>.lap.mat in the same
                # directory overrides the distance-based Laplacian
                lapfile = indist + '.lap.mat'
                if os.path.exists(lapfile):
                    import scipy.io
                    lap_ext = scipy.io.loadmat(lapfile)['lap']
                    print('PS_SMEST: LAP is being updated with an external '
                          'input, %s' % lapfile)
                else:
                    lap_ext = fpara2lap_bydist(tem, info['smoothingmodel'])
            else:
                if rakecons.shape[0] < nf:
                    rakecons = np.tile(rakecons, (nf, 1))
                for nof in range(nf):
                    tmp = fpara_[nof, :].reshape(1, -1)
                    tem = fpara2dist(tmp, ln_[nof], wid[nof], px[nof],
                                     py[nof], extendingtype, topdepth[nof],
                                     dampingfactor=info['dampingfactor'])
                    _, tem = fpara2index(tem)
                    laps.append(fpara2lapv2(tem))
                    tlb, tub = bdconstraints(tem, 0, 0, 10000, 10000,
                                             bdcontsc[nof])
                    lb_s.append(tlb[:tlb.size // 2])
                    ub_s.append(tub[:tub.size // 2])
                    lb_d.append(tlb[tlb.size // 2:])
                    ub_d.append(tub[tub.size // 2:])
                    wfpara.append(tem)
                    numf = tem.shape[0]
                    curcons = np.zeros((numf, 4))
                    curcons[:, 0] = rakecons[nof, 0]
                    curcons[:, 1] = rakecons[nof, 1]
                    curcons[:, 2] = rakecons[nof, 2]
                    curcons[:, 3] = nof + 1
                    mrakecons.append(curcons)
            wfpara = np.vstack(wfpara)
            mrakecons = np.vstack(mrakecons)
            lb = np.concatenate([np.concatenate(lb_s), np.concatenate(lb_d)])
            ub = np.concatenate([np.concatenate(ub_s), np.concatenate(ub_d)])
            lap = lap_ext if lap_ext is not None else laps2lap(laps)
            disf = wfpara

            # ---- refoksar: per-patch upper bounds from a simp file ----
            # Injected BEFORE the maxvalue fold (same order as
            # sim_smest.m): a zero bound forbids slip on that patch, any
            # positive bound is folded to maxvalue by the fold below.
            refoksar = info['refoksar']
            if refoksar.upper() != 'NULL':
                refpath = refoksar if os.path.isabs(refoksar) \
                    else os.path.join(cfgdir, refoksar)
                if os.path.exists(refpath):
                    print('PS_SMEST: Updating the slip bounds from %s'
                          % refpath)
                    inref, _ = simp2fpara(refpath)
                    tub = np.concatenate([inref[:, 7], inref[:, 7]])
                    if tub.size != ub.size:
                        raise ValueError(
                            'refoksar patches (%d) != model patches (%d)'
                            % (inref.shape[0], ub.size // 2))
                    ub = tub.copy()

            # ---- Green ----
            G = oksargreen(wfpara, input_, info['elasticALP'])
            np.savez_compressed(
                cachename, disf=disf, G=G, lap=lap, lb=lb, ub=ub,
                mrakecons=mrakecons,
                pars=np.concatenate([np.atleast_1d(ln_.ravel()),
                                     np.atleast_1d(wid.ravel()),
                                     np.atleast_1d(px.ravel()),
                                     np.atleast_1d(py.ravel()),
                                     np.atleast_1d(topdepth.ravel())]),
                elasticALP=info['elasticALP'], indist=str(info['indist']),
                refoksar=str(info['refoksar']), xydep=input_[:, :3])
        nsub = disf.shape[0]

        # ---- weight.info override (sim_updatedweight port) ----
        workdir = os.path.join(cfgdir, info['bname'])
        wfile = os.path.join(workdir, 'weight.info')
        if os.path.exists(wfile):
            dweight = []
            with open(wfile) as fid:
                for line in fid:
                    tok = line.split()
                    if len(tok) >= 2:
                        wdat = tok[0] if os.path.isabs(tok[0]) \
                            else os.path.join(cfgdir, tok[0])
                        d = np.loadtxt(wdat)
                        dweight.append(np.zeros(d.shape[0]) + float(tok[1]))
            dweight = np.concatenate(dweight)

        if check:
            _check_intermediate(cfgdir, info['bname'], mdip[nag], disf, G,
                                lap, lb, ub, mrakecons, input_, dweight,
                                px, py, ln_, wid, topdepth, rakecons)

        # ---- rake basis assembly (sim_smest port, isopening==0) ----
        sG = G[:, :nsub]
        dG = G[:, nsub:]
        crakecons = info['rakecons']
        for nkkkk in range(crakecons.shape[0]):
            sel = mrakecons[:, 3] == nkkkk + 1
            mrakecons[sel, 1] = crakecons[nkkkk, 1]
            mrakecons[sel, 2] = crakecons[nkkkk, 2]

        lo = mrakecons[:, 1]
        hi = mrakecons[:, 2]
        r1G = sG * cosd(lo) + dG * sind(lo)
        r2G = sG * cosd(hi) + dG * sind(hi)
        tbrake = mrakecons.copy()
        tbrake[lo == hi, 0] = 0
        nz = np.where(tbrake[:, 0] != 0)[0]

        maxvalue = info['maxvalue']
        ub[ub != 0] = maxvalue
        tub = ub[nsub:]
        lb2 = np.concatenate([ub[:nsub] * 0, tub[nz] * 0])  # lb = ub.*0
        ub2 = np.concatenate([ub[:nsub], tub[nz]])
        lb2 = ub2 * 0
        G2 = np.hstack([r1G, r2G[:, nz]])

        # Laplacian (isopening==0, isrefine==0)
        L = np.zeros((2 * nsub, 2 * nsub))
        L[:nsub, :nsub] = lap
        L[nsub:, nsub:] = lap
        L = L[np.ix_(np.concatenate([np.arange(nsub), nsub + nz]),
                    np.concatenate([np.arange(nsub), nsub + nz]))]

        # G2.T @ W scales columns by the diagonal weights. Form the normal
        # equations without allocating an observation-by-observation matrix.
        weighted_transpose = G2.T * dweight
        normal = weighted_transpose @ G2
        D = weighted_transpose @ input_[:, 2]
        del weighted_transpose

        if info['smoothing'] != 0:
            print('SIM_SMEST: Weighting Smoothing factor -> %s' % info['smoothing'])
            lapw = green4lapweight(G2, input_[:, 2], info['smoothing'])
        else:
            lapw = 1.0
        L = L * lapw
        cL = L / 400.0

        num_offsets = am.shape[1] if am.size else 0

        nalpha = alpha.size
        smest = np.zeros((nalpha, 5))
        dismodel = []
        osim = []
        mabc = []
        for ni in range(nalpha):
            al = alpha[ni]
            if al < 0:
                A = normal
            else:
                A = normal + al * cL
            if am.size:
                nG = A.shape[0]
                nABC = am.shape[1]
                Mabc = np.zeros((nG, nABC))
                Mabc[:am.shape[0], :] = am
                AA = np.hstack([A, Mabc])
            else:
                AA = A
            np_ = A.shape[0]
            if minscale != 0:
                raise NotImplementedError('minscale != 0 not ported')
            if am.size:
                LB = np.concatenate([lb2, np.zeros(am.shape[1]) - maxvalue])
                UB = np.concatenate([ub2, np.zeros(am.shape[1]) + maxvalue])
            else:
                LB = lb2
                UB = ub2
            print('PS_SMEST: the dimension of AA are in [%d,%d]'
                  % (AA.shape[0], AA.shape[1]))
            # initial value: Lawson-Hanson NNLS (scipy's implementation is
            # numerically equivalent to sim_nnls.m and far more robust on
            # the rank-deficient normal-equations matrix of this problem)
            from scipy.optimize import nnls as _sp_nnls
            aslip, _ = _sp_nnls(AA, D)
            Maslip, rsq, qual = cgls_bvls(AA, D, LB, UB, x0=aslip)
            if am.size:
                aslip_ = Maslip[:Maslip.size - am.shape[1]]
                outabc = Maslip[Maslip.size - am.shape[1]:]
            else:
                aslip_ = Maslip
                outabc = np.zeros(0)
            upSlip = Maslip[Maslip.size - nsub - num_offsets:
                            Maslip.size - num_offsets] * 0
            slip_str = np.zeros(nsub)
            slip_dip = np.zeros(nsub)
            luSlip = Maslip[:nsub]
            slip_str = luSlip * cosd(lo)
            slip_dip = luSlip * sind(lo)
            if nz.size:
                lwSlip = Maslip[nsub:nsub + nz.size]
                slip_str[nz] = slip_str[nz] + lwSlip * cosd(hi[nz])
                slip_dip[nz] = slip_dip[nz] + lwSlip * sind(hi[nz])
            Rakeaslip = np.column_stack([slip_str, slip_dip, upSlip])
            #
            if am.size < 1:
                res = dweight * (G2 @ aslip_ - input_[:, 2])
                smest[ni, 1] = rms(res)
            else:
                offsets = am @ outabc
                simoffs = input_[:, 2] * 0.0
                simoffs[:offsets.size] = offsets
                smest[ni, 1] = rms(dweight * (G2 @ aslip_ - input_[:, 2]) - simoffs)
            slip_on_faults = Maslip[:Maslip.size - num_offsets]
            roug = np.abs(L @ slip_on_faults)
            roug = np.sort(roug)[::-1]
            smest[ni, 0] = al
            smest[ni, 2] = np.sum(roug) / roug.size
            smest[ni, 3] = 0
            smest[ni, 4] = mdip[nag, 1]
            dismodel.append(Rakeaslip)
            if am.size < 1:
                osim.append(G2 @ aslip_)
            else:
                simoffsets = input_[:, 2] * 0
                simoffsets[:am.shape[0]] = am @ outabc
                osim.append(G2 @ aslip_ + simoffsets)
            mabc.append([outabc, cinput, abccof])
            print('  PS_SMEST-> The No:%d (alpha:%f) loop has been finished!'
                  % (ni + 1, al))
        order = index_abc + index_no
        results.append(dict(smest=smest, dismodel=dismodel, osim=osim,
                            disf=disf, input=input_, lap=lap, lb=lb, ub=ub,
                            G=G, mrakecons=mrakecons, mabc=mabc,
                            dweight=dweight, am=am,
                            dset_names=[cinput_full[ni] for ni in order],
                            dset_counts=[datas[ni].shape[0] for ni in order],
                            zone=locals().get('zone', '')))
        log.phase('fault %d dip %g done (best rms %.4f m)'
                  % (int(mdip[nag, 0]), mdip[nag, 2],
                     float(np.min(smest[:, 1]))))

    # ---- final save (smest.mat + simp export) ----
    res = results[0]
    outdir = os.path.join(cfgdir, info['bname'])
    os.makedirs(outdir, exist_ok=True)
    npz = os.path.join(outdir, os.path.splitext(outmat)[0] + '.npz')
    np.savez_compressed(
        npz, smest=res['smest'],
        dismodel=np.dstack(res['dismodel']),
        osim=np.column_stack(res['osim']) if res['osim'] else np.zeros(0),
        disf=res['disf'], input=res['input'], dweight=res['dweight'],
        mrakecons=res['mrakecons'])
    simpout = os.path.join(outdir, os.path.splitext(outmat)[0] + '.simp')
    fpara_slip = res['disf'].copy()
    dm = res['dismodel'][0]
    fpara_slip[:, 7] = dm[:, 0]
    fpara_slip[:, 8] = dm[:, 1]
    fpara_slip[:, 9] = dm[:, 2]
    export_simp(fpara_slip, simpout, zone=res['zone'] or '46N')
    print('PSMEST: distributed-slip model (simp) saved to %s' % simpout)

    # ---- residual report (overall + per input .inp file) ----
    _print_residual_report(res)

    # ---- run log footer ----
    _o = res['input'][:, 2]
    _s = res['osim'][0]
    _r = _s - _o
    _w = res['dweight']
    log.phase('inversion finished')
    log.info('final fit: npts=%d rms=%.4f wrms=%.4f std=%.4f corr=%.4f',
             _r.size, float(np.sqrt(np.sum(_r ** 2) / _r.size)),
             float(np.sqrt(np.sum((_w * _r) ** 2) / _r.size)),
             float(np.std(_r, ddof=1)) if _r.size > 1 else 0.0,
             float(np.corrcoef(_o, _s)[0, 1]) if _r.size > 1 else 1.0)
    log.close()

    if check:
        _check_final(cfgdir, info['bname'], outmat, res)
    return res


def _print_residual_report(res):
    """Print overall and per-dataset residual levels of the final model.

    The final model is the first alpha entry (index 0), matching the
    exported simp. osim already contains the planar (a,b,c) nuisance
    offsets when abc terms are enabled, so res = osim - obs is the
    full residual. wrms is the rms after applying the data weights
    (column 7 of each .inp times the cfg dataset weight).
    """
    if not res['osim']:
        return
    obs = res['input'][:, 2]
    sim = res['osim'][0]
    w = res['dweight']
    resd = sim - obs

    def _stats(r, wt, o, s_):
        stdr = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
        corr = float(np.corrcoef(o, s_)[0, 1]) if r.size > 1 else 1.0
        return (float(np.sqrt(np.sum(r ** 2) / r.size)),
                float(np.sqrt(np.sum((wt * r) ** 2) / r.size)),
                float(np.max(np.abs(r))), stdr, corr)

    print('')
    print('PSMEST: residual report of the final model '
          '(std: sample std of sim-obs, ddof=1; corr: Pearson r of obs vs sim)')
    print('  %-40s %8s %10s %10s %11s %10s %8s'
          % ('dataset', 'npts', 'rms(m)', 'wrms(m)', 'max|res|(m)', 'std(m)',
             'corr'))
    s0 = _stats(resd, w, obs, sim)
    print('  %-40s %8d %10.4f %10.4f %11.4f %10.4f %8.4f'
          % ('ALL', resd.size, s0[0], s0[1], s0[2], s0[3], s0[4]))
    p0 = 0
    for name, n in zip(res['dset_names'], res['dset_counts']):
        r = resd[p0:p0 + n]
        wt = w[p0:p0 + n]
        s = _stats(r, wt, obs[p0:p0 + n], sim[p0:p0 + n])
        print('  %-40s %8d %10.4f %10.4f %11.4f %10.4f %8.4f'
              % (os.path.basename(name), r.size, s[0], s[1], s[2], s[3], s[4]))
        p0 += n


def _check_intermediate(cfgdir, bname, mdiprow, disf, G, lap, lb, ub,
                        mrakecons, input_, dweight, px, py, l, w, topdepth,
                        rakecons):
    """Compare against the MATLAB reference Green mat when available."""
    matname = os.path.join(
        cfgdir, bname,
        '%s_No%dFault_Dip%g.mat' % (bname, int(mdiprow[0]), mdiprow[2]))
    if not os.path.exists(matname):
        print('CHECK: %s not found, skip intermediate check' % matname)
        return
    import scipy.io
    ref = scipy.io.loadmat(matname)
    print('=== intermediate check vs %s ===' % os.path.basename(matname))
    def cmp(name, mine, refv):
        mine = np.asarray(mine, dtype=float).squeeze()
        refv = np.asarray(refv, dtype=float).squeeze()
        d = np.max(np.abs(mine - refv)) if mine.shape == refv.shape else np.nan
        print('  %-12s shape %s vs %s  max|diff| = %.3e'
              % (name, mine.shape, refv.shape, d))
        return d
    cmp('disf', disf, ref['disf'])
    cmp('G', G, ref['G'])
    lapref = ref['lap']
    if lapref.dtype == object:
        lapref = lapref[0, 0]
    cmp('lap', lap, lapref)
    cmp('lb', lb, ref['lb'])
    cmp('ub', ub, ref['ub'])
    cmp('mrakecons', mrakecons, ref['mrakecons'])
    cmp('input', input_, ref['input'])
    cmp('dweight', dweight, ref['dweight'])
    cmp('px', px, ref['px'].ravel())
    cmp('py', py, ref['py'].ravel())
    cmp('l', l, ref['l'].ravel())
    cmp('w', w, ref['w'].ravel())
    cmp('topdepth', topdepth, ref['topdepth'].ravel())
    cmp('rakecons', rakecons, ref['rakecons'])


def _check_final(cfgdir, bname, outmat, res):
    """Compare final results against SMEST.mat when available."""
    matname = os.path.join(cfgdir, bname, outmat)
    if not os.path.exists(matname):
        print('CHECK: %s not found, skip final check' % matname)
        return
    import scipy.io
    ref = scipy.io.loadmat(matname)
    print('=== final check vs %s ===' % matname)
    dm_ref = ref['dismodel'][0, 0]          # n x 3
    osim_ref = ref['osim'][0, 0].ravel()
    dm = res['dismodel'][0]
    osim = res['osim'][0]
    d1 = np.max(np.abs(dm - dm_ref))
    d2 = np.max(np.abs(osim - osim_ref))
    print('  dismodel max|diff| = %.3e' % d1)
    print('  osim     max|diff| = %.3e' % d2)
    print('  rms  mine=%.6f  mat=%.6f' % (res['smest'][0, 1],
                                           float(ref['std'].ravel()[0])))
    print('  roughness mine=%.6e mat=%.6e'
          % (res['smest'][0, 2], float(ref['roughness'].ravel()[0])))


HELP_TEXT = """\
psmest.py - non-negative least-squares slip inversion on subfaults
          (linear step of PSOKINV; works from a uniform or discretized
          fault model and the .inp data files listed in the config)

usage:
  python psmest.py <smcfg> [--check]

arguments:
  smcfg    slip-inversion config file. A template can be produced with:
               python gen_smcfg.py
  --check  compare the forward chain against the MATLAB SMEST.mat result
           in the config directory, then exit

examples:
  python psmest.py lutan_sm.cfg
  python psmest.py lutan_sm.cfg --check
"""

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print(HELP_TEXT)
        sys.exit(0)
    cfg = sys.argv[1]
    chk = '--check' in sys.argv
    psmest(cfg, check=chk)
