#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
gen_psokinvcfg.py — generate a PSOKINV configure file (uniform-fault
                    inversion, the psokinv.m / psokinv.py stage)

This is the Python counterpart of the MATLAB cfg builders
(psokinv_psokinv_create_cfg.m / sim_psoksar4psokinvcfg.m). The output is
byte-compatible with both sim_readconfig.m (MATLAB) and read_config()
in psokinv.py: any generated file can be fed to either implementation.

Usage:
    # bare template, one placeholder fault block
    python gen_psokinvcfg.py psokinv.cfg

    # template pre-filled from a SIMP model + the InSAR .inp list
    python gen_psokinvcfg.py psokinv.cfg --simp result/eq_3s_v2_5.simp \
        --inp inp/a.inp inp/b.inp --zone 46N

    # four empty fault blocks to edit by hand
    python gen_psokinvcfg.py psokinv.cfg --nfaults 4 --inp inp/*.inp

Bounds used when pre-filling from a SIMP model (all overridable):
    x/y:        value +/- 15 km
    strike:     value +/- 20 deg
    dip:        value +/- 10 deg (clipped to [1, 89])
    depth:      [0.01, value + 8] km
    width/len:  [0.1, 2 * value] km
All geometry parameters are flagged for inversion (Inv = 1).

Created 2026-11, for the Python/GPU port of psokinv.
"""

import argparse
import os
import sys

SEP = '-' * 75

# column names of the 7 geometry rows of a fault block (order fixed)
PARAM_NAMES = ['x-start(km)', 'y-start(km)', 'strike(degree)', 'dip(degree)',
               'depth(km)', 'width(km)', 'length(km)']


def read_simp(simp):
    """Minimal SIMP reader -> list of 10-column fault rows.

    SIMP columns: x y strike dip dep wid len s_slip d_slip o_slip
    (only the first 7 are used here). Header layout matches
    psmest.simp2fpara: 1 title line, 1 'UTM ZONE:' line, 1 counter
    line, 1 column header line, then the data.
    """
    rows = []
    with open(simp, 'r') as fid:
        lines = fid.readlines()
    data = None
    for i, line in enumerate(lines):
        tok = line.split()
        if len(tok) >= 10:
            try:
                data = [[float(v) for v in l.split()[:10]]
                        for l in lines[i:] if len(l.split()) >= 10]
                break
            except ValueError:
                continue
    if data is None:
        raise SystemExit('no fault data found in %s' % simp)
    return data


def default_faults(nfaults):
    """Placeholder fault blocks for a bare template."""
    faults = []
    for _ in range(nfaults):
        faults.append(dict(
            vals=[500.00, 3500.00, 90.00, 45.00, 2.00, 10.00, 10.00],
            mins=[400.00, 3400.00, 0.00, 10.00, 0.01, 0.10, 0.10],
            maxs=[600.00, 3600.00, 180.00, 80.00, 15.00, 25.00, 25.00],
            invs=[1] * 7,
        ))
    return faults


def simp_faults(simp):
    """Fault blocks pre-filled from a SIMP model with default bounds."""
    faults = []
    for r in read_simp(simp):
        x, y, strike, dip, dep, wid, length = r[:7]
        faults.append(dict(
            vals=[x, y, strike, dip, dep, wid, length],
            mins=[x - 15., y - 15., strike - 20., max(dip - 10., 1.),
                  0.01, 0.1, 0.1],
            maxs=[x + 15., y + 15., strike + 20., min(dip + 10., 89.),
                  dep + 8., 2. * wid, 2. * length],
            invs=[1] * 7,
        ))
    return faults


def fault_block(idx, fault, coortype, rake, mw):
    """One fault block, layout identical to the example cfgs so that
    sim_readconfig.m / psokinv.read_config parse it line by line."""
    L = [SEP,
         '#     Value      MinV        MaxV    Inv(0/1)  '
         'Symbol Parameters of fault   %d' % idx,
         SEP,
         'COORTYPE:   %d ' % coortype,
         SEP]
    for nj in range(7):
        L.append('%10.2f %10.2f %10.2f %10d      f(%d,%d)     %s'
                 % (fault['vals'][nj], fault['mins'][nj],
                    fault['maxs'][nj], fault['invs'][nj],
                    idx, nj + 1, PARAM_NAMES[nj]))
    # RakeCons: value min max flag (flag 1 = constrained interval)
    L.append('%10.2f %10.2f %10.2f %10d    RakeCons    Rake(degree)'
             % (0.0, rake[0], rake[1], 1))
    # MagnCons: must contain 'MW'; flag 0 = inactive
    L.append('%10.2f %10.2f %10.2f %10d    MagnCons         MW(mag)'
             % (0.0, mw[0], mw[1], 0))
    return L


def build_cfg(args, faults):
    L = [SEP,
         'General information: PS-OKINV parameter file',
         SEP,
         '# elastic constant: lambda',
         '%g' % args.lamda,
         '# elastic constant: mu',
         '%g' % args.myu,
         '# unit of displacements: m,cm or mm',
         args.unit,
         '# utmzone of displacements, e.g. 19Q',
         args.zone,
         '# number of particles',
         ' %d' % args.particles,
         '# PSO: maximum restart number',
         ' %d' % args.restarts,
         '# PSO: total iteration number (default: 25)',
         ' %d' %args.psoiter,
         '# PSO: minimum distance among the particles  (default: 10^(-1))',
         ' %g' % args.disofparts,
         '# SIMPLEX: maximum iteration number (default: 1000)',
         '%d' % args.simplexiter,
         '# SIMPLEX: Info to be shown (1: Yes; 0: No)',
         '0',
         '# Monte Carlo Estimation: 1: Yes; 0: No',
         '0',
         '# Monte Carlo: Loop numbers, e.g. from to',
         ' 1 100',
         '# Monte Carlo: Directory of InputFiles',
         'perts',
         '# Monte Carlo: Directory of OutputFiles',
         'result',
         '# Weight Matrix from VCM: 1: YES; 0: NO',
         '0',
         '# the mode of moment magnitudes for use in constraints',
         '1',
         '# output file name: simp format (oksar deprecated) ',
         args.out_simp,
         '# output file name: matlab format',
         args.out_mat,
         SEP,
         'Number of inputfiles:      %d' % len(args.inp),
         SEP,
         '#No Inv(0/1)  A&&B   C    Weight  VCM  MC(0/1)  PathFileName']
    for k, path in enumerate(args.inp, 1):
        # Inv=0: plain data (Inv=1 would add planar nuisance columns);
        # A&&B/C = 0: no nuisance terms; Weight 1; VCM NULL; MC 0
        L.append(' %d    0        0    0 1.000      NULL   0 %s' % (k, path))
    L.append(SEP)
    L.append('Number of faults:  %d' % len(faults))
    for ni, fault in enumerate(faults, 1):
        L.extend(fault_block(ni, fault, args.coortype,
                             args.rake, args.mw))
    return '\n'.join(L) + '\n'


def self_check(cfgfile, nfiles, nfaults):
    """Re-parse the generated file with psokinv.read_config."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import psokinv
    info = psokinv.read_config(cfgfile)
    assert info is not None, 'read_config returned None'
    assert len(info['insfile']) == nfiles, 'input file table broken'
    assert info['fpara'].shape[0] == nfaults, 'fault table broken'
    print('self-check: %d inputfiles, %d faults, unit=%s zone=%s '
          'particles=%d restarts=%d psoiter=%d'
          % (len(info['insfile']), info['fpara'].shape[0],
             info['obsunit'], info['utmzone'], info['psoPS'],
             info['ntimes'], info['iterations']))


def main():
    ap = argparse.ArgumentParser(
        description='Generate a PSOKINV uniform-inversion configure file '
                    '(MATLAB psokinv.m / Python psokinv.py compatible).')
    ap.add_argument('out', nargs='?', default='psokinv.cfg',
                    help='output cfg file (default psokinv.cfg)')
    ap.add_argument('--simp', default=None,
                    help='SIMP model to pre-fill the fault blocks from')
    ap.add_argument('--inp', nargs='+', default=[],
                    help='.inp files (ps_dsm output) for the data table')
    ap.add_argument('--nfaults', type=int, default=1,
                    help='number of placeholder fault blocks without --simp')
    ap.add_argument('--zone', default='46N',
                    help='UTM zone of the data (default 46N; not derivable '
                         'from .inp files)')
    ap.add_argument('--unit', default='m', choices=['m', 'cm', 'mm'])
    ap.add_argument('--lamda', type=float, default=2.56e+02)
    ap.add_argument('--myu', type=float, default=2.56e+02)
    ap.add_argument('--particles', type=int, default=400)
    ap.add_argument('--restarts', type=int, default=5)
    ap.add_argument('--psoiter', type=int, default=20)
    ap.add_argument('--disofparts', type=float, default=1)
    ap.add_argument('--simplexiter', type=int, default=1000)
    ap.add_argument('--rake', type=float, nargs=2, default=[-135., -45.],
                    help='RakeCons interval applied to every fault')
    ap.add_argument('--mw', type=float, nargs=2, default=[6.95, 7.05],
                    help='MagnCons MW interval (flag 0 = inactive)')
    ap.add_argument('--coortype', type=int, default=0,
                    help='COORTYPE flag of every fault block')
    ap.add_argument('--out-simp', dest='out_simp', default='eq.simp')
    ap.add_argument('--out-mat', dest='out_mat', default='eq.mat')
    args = ap.parse_args()

    faults = simp_faults(args.simp) if args.simp \
        else default_faults(args.nfaults)
    with open(args.out, 'w') as fid:
        fid.write(build_cfg(args, faults))
    print('written %s (%d faults%s)' % (args.out, len(faults),
          ', pre-filled from %s' % args.simp if args.simp else ''))
    self_check(args.out, len(args.inp), len(faults))


if __name__ == '__main__':
    main()
