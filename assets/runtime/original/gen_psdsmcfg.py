#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
gen_psdsmcfg.py — generate a ps_dsm downsampling configure file
                  from a netCDF interferogram (*.phs.grd)

Usage:
    python gen_psdsmcfg.py                          # scan for the unique *.grd
    python gen_psdsmcfg.py geo_xxx.phs_SUB.grd      # explicit interferogram
    python gen_psdsmcfg.py geo_xxx.phs_SUB.grd --alg QUAD --minb 4 --maxb 64
    python gen_psdsmcfg.py -d DATA_DIR -o mydsm.cfg

Metadata (wavelength / incidence / heading / looking direction / UTM zone)
is read from the companion .rsc header; the UTM zone is computed from the
grid center and can be overridden with --zone.

Created 2026-11, for the netCDF extension of psokinv/ps_dsm.
"""

import argparse
import glob
import os
import re
import sys


# ----------------------------------------------------------------------------
# rsc header parsing (keywords consistent with sim_roirsc.m)
# ----------------------------------------------------------------------------
def find_rsc(datafile):
    """Same rules as sim_rscname.m: try <file>.rsc first, then strip the
    extension and append .rsc"""
    cand = datafile + '.rsc'
    if os.path.isfile(cand):
        return cand
    alt = os.path.splitext(datafile)[0] + '.rsc'
    if os.path.isfile(alt):
        return alt
    return None


def parse_rsc(rscfile):
    """Parse a ROI_PAC style .rsc header; returns a dict of strings"""
    info = {}
    with open(rscfile, 'r', errors='ignore') as fid:
        for line in fid:
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].upper()] = parts[1]
    return info


def rsc_float(info, key, default=None):
    try:
        return float(info[key])
    except (KeyError, ValueError):
        return default


# ----------------------------------------------------------------------------
# UTM zone computation
# ----------------------------------------------------------------------------
def utm_zone(lon, lat):
    """UTM zone string from lon/lat, e.g. UTM45N / UTM59S"""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    hemi = 'N' if lat >= 0 else 'S'
    return 'UTM%d%s' % (zone, hemi)


# ----------------------------------------------------------------------------
# automatic matching of the inc / azi grids
# ----------------------------------------------------------------------------
def find_companion(grdfile, tag):
    """Find *.inc*.grd or *.azi*.grd in the same directory (case-insensitive)"""
    d = os.path.dirname(os.path.abspath(grdfile))
    hits = [f for f in glob.glob(os.path.join(d, '*.grd'))
            if tag in os.path.basename(f).lower()
            and os.path.abspath(f) != os.path.abspath(grdfile)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        print('  WARNING: several %s grids found; please pick one with --%s:'
              % (tag, tag.lstrip('.')))
        for h in hits:
            print('           %s' % h)
    return None


# ----------------------------------------------------------------------------
# configure file writer (comment lines identical to the sim_dsmcfg.m template)
# ----------------------------------------------------------------------------
def write_cfg(cfgfile, p):
    L = []
    L.append('    The Configure File for Down-Sampling InSAR Observation')
    L.append('**************************************************************')
    L.append('# Algorithm to downsample data, e.g , UNIFORM/QUAD/RBASED')
    L.append(p['alg'])
    L.append('# Data format, e.g , phase or displacements')
    L.append(p['dataformat'])
    L.append('# Input data file format, ROIPAC (default) or NETCDF')
    L.append(p['inputformat'])
    L.append('# Observation mode: range or azimuth')
    L.append(p['obsmodel'])
    L.append('# Data Unit, e.g , m,cm or mm')
    L.append(p['unit'])
    L.append('# Fixed Projection Vector, [ve,vn,vu]')
    L.append('nan nan nan')
    L.append('# Minimum blocksize, invalid to RBASED')
    L.append(str(p['minb']))
    L.append('# Maximum blocksize, invalid to RBASED')
    L.append(str(p['maxb']))
    L.append('# Smoothing Parameter, only valid to RBASED')
    L.append(str(p['smp']))
    L.append('# threshold of data resolution, only valid to RBASED')
    L.append(str(p['threshold']))
    L.append('# Looking direction. right in default')
    L.append(p['lookingdir'])
    L.append('# Uniform model parameters, .oksar , only valid to RBASED')
    L.append(p['psoksar'])
    L.append('# Length of Distributed model(km) , only valid to RBASED')
    L.append(str(p['flen']))
    L.append('# Width of Distributed model(km) , only valid to RBASED')
    L.append(str(p['fwid']))
    L.append('# topdepth of Distributed model(km) , only valid to RBASED')
    L.append(str(p['topdepth']))
    L.append('# extendingtype of Distributed model(km)')
    L.append(p['extendingtype'])
    L.append('# patch-size along strike of Distributed model(km) , only valid to RBASED')
    L.append(str(p['subx']))
    L.append('# patch-size along dip of Distributed model(km) , only valid to RBASED')
    L.append(str(p['suby']))
    L.append('# the variance value above the block which the image will be subdivided')
    L.append(str(p['minvar']))
    L.append('# the variance value above the block which the image will be nulled')
    L.append(str(p['maxvar']))
    L.append('# Propotion of non-zero elements')
    L.append(str(p['fractor']))
    L.append('# projection in UTM, as "UTM50S"')
    L.append(p['zone'])
    L.append('# Display the result,e.g 1(yes)or 0(no)')
    L.append(str(p['isdisp']))
    L.append('# the saving directory to inp file')
    L.append(p['outdir'])
    L.append('# number of InSAR files')
    L.append('1')
    L.append('********** INPUT/OUTPUT**********')
    L.append('NO    In/UNW     In/INC    In/AZI   Out/name')
    L.append('1   %s   %s   %s   %s' % (p['unwfile'], p['incfile'],
                                   p['azifile'], p['outname']))
    with open(cfgfile, 'w') as fid:
        fid.write('\n'.join(L) + '\n')


# ----------------------------------------------------------------------------
# read the grid's own coordinate variables (when netCDF4 is available)
# to cross-check the rsc header
# ----------------------------------------------------------------------------
def read_grid_geo(grdfile):
    try:
        from netCDF4 import Dataset
    except ImportError:
        return None
    try:
        nc = Dataset(grdfile)
        x = y = None
        for cand in ('x', 'lon', 'longitude'):
            if cand in nc.variables:
                x = nc[cand][:]
                break
        for cand in ('y', 'lat', 'latitude'):
            if cand in nc.variables:
                y = nc[cand][:]
                break
        nc.close()
        if x is None or y is None:
            return None
        return {'x': x, 'y': y}
    except Exception:
        return None


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='Generate a ps_dsm configure file from a .phs.grd '
                    '(netCDF) interferogram')
    ap.add_argument('grd', nargs='?', default=None,
                    help='interferogram path; default: the unique *.grd in --dir')
    ap.add_argument('-d', '--dir', default='.',
                    help='data directory (default: current directory)')
    ap.add_argument('-o', '--out', default=None, help='output cfg path')
    ap.add_argument('--inc', default=None,
                    help='incidence grid path (default: auto-matched)')
    ap.add_argument('--azi', default=None,
                    help='azimuth grid path (default: auto-matched)')
    ap.add_argument('--outname', default=None, help='output name prefix')
    ap.add_argument('--outdir', default='inp',
                    help='downsampling output directory (default: inp)')
    ap.add_argument('--alg', default='QUAD',
                    choices=['QUAD', 'UNIFORM', 'RBASED'],
                    help='downsampling algorithm')
    ap.add_argument('--inputformat', default='NETCDF',
                    choices=['NETCDF', 'ROIPAC'], help='input data format')
    ap.add_argument('--dataformat', default='phase',
                    choices=['phase', 'displacements'], help='data type')
    ap.add_argument('--obsmodel', default='range',
                    choices=['range', 'azimuth'], help='observation mode')
    ap.add_argument('--unit', default='m', choices=['m', 'cm', 'mm'])
    ap.add_argument('--minb', default='4', help='minimum quadtree block (pixels)')
    ap.add_argument('--maxb', default='64', help='maximum quadtree block (pixels)')
    ap.add_argument('--minvar', default='3.14',
                    help='variance above which a block is subdivided')
    ap.add_argument('--maxvar', default='628',
                    help='variance above which a block is nulled')
    ap.add_argument('--fractor', default='0.3',
                    help='fraction of valid pixels per block')
    ap.add_argument('--zone', default=None,
                    help='UTM zone, e.g. UTM45N (default: computed from the grid)')
    ap.add_argument('--lookingdir', default=None,
                    help='looking direction right/left '
                         '(default: LOOKDIR/LOOKINGDIR of the rsc header)')
    ap.add_argument('--isdisp', default='0', choices=['0', '1'],
                    help='display the result')
    # RBASED only
    ap.add_argument('--psoksar', default='NULL',
                    help='uniform fault model file (RBASED)')
    ap.add_argument('--flen', default='20', help='fault length in km (RBASED)')
    ap.add_argument('--fwid', default='20', help='fault width in km (RBASED)')
    ap.add_argument('--topdepth', default='0', help='fault top depth in km (RBASED)')
    ap.add_argument('--subx', default='1', help='subfault size along strike, km (RBASED)')
    ap.add_argument('--suby', default='1', help='subfault size along dip, km (RBASED)')
    ap.add_argument('--smp', default='0.1', help='smoothing weight (RBASED)')
    ap.add_argument('--threshold', default='0.1', help='resolution threshold (RBASED)')
    ap.add_argument('--extendingtype', default='foc', help='fault extending type (RBASED)')
    args = ap.parse_args()

    # ---------------- locate the interferogram ----------------
    grdfile = args.grd
    if grdfile is None:
        hits = [f for f in glob.glob(os.path.join(args.dir, '*.grd'))
                if '.inc' not in os.path.basename(f).lower()
                and '.azi' not in os.path.basename(f).lower()]
        if len(hits) != 1:
            sys.exit('No unique interferogram *.grd found (%d hits); '
                     'please give the path explicitly.' % len(hits))
        grdfile = hits[0]
    if not os.path.isfile(grdfile):
        sys.exit('File not found: %s' % grdfile)
    grdfile = os.path.abspath(grdfile)

    # ---------------- parse the rsc header ----------------
    rscfile = find_rsc(grdfile)
    if rscfile is None:
        sys.exit('No .rsc header found for %s' % grdfile)
    info = parse_rsc(rscfile)

    width = rsc_float(info, 'WIDTH')
    length = rsc_float(info, 'FILE_LENGTH')
    x_first = rsc_float(info, 'X_FIRST')
    y_first = rsc_float(info, 'Y_FIRST')
    x_step = rsc_float(info, 'X_STEP')
    y_step = rsc_float(info, 'Y_STEP')
    if None in (width, length, x_first, y_first, x_step, y_step):
        sys.exit('The rsc header misses WIDTH/FILE_LENGTH/'
                 'X_FIRST/Y_FIRST/X_STEP/Y_STEP.')

    wavelength = rsc_float(info, 'WAVELENGTH')
    heading = rsc_float(info, 'HEADING_DEG')
    incid = rsc_float(info, 'INCIDENCE')

    # looking direction: command line > rsc (LOOKINGDIR or LOOKDIR) > right
    look = args.lookingdir or info.get('LOOKINGDIR') or info.get('LOOKDIR') or 'right'
    look = {'R': 'right', 'L': 'left'}.get(look.upper(), look.lower())

    # ---------------- cross-check with the grid coordinates ----------------
    geo = read_grid_geo(grdfile)
    rsc_consistent = True
    if geo is not None:
        nx, ny = len(geo['x']), len(geo['y'])
        dx = (geo['x'][-1] - geo['x'][0]) / (nx - 1)
        dy = (geo['y'][-1] - geo['y'][0]) / (ny - 1)
        if (int(width) != nx or int(length) != ny
                or abs(abs(x_step) - abs(dx)) > 1e-6 * max(1.0, abs(dx))
                or abs(abs(y_step) - abs(dy)) > 1e-6 * max(1.0, abs(dy))):
            rsc_consistent = False
            print('  WARNING: the rsc header disagrees with the grid '
                  'coordinates (rsc %d x %d @ %.8f/%.8f'
                  % (width, length, x_step, y_step))
            print('           vs grid %d x %d @ %.8f/%.8f);' % (nx, ny, dx, dy))
            print('           ps_dsm will trust the grid '
                  '(repaired automatically by sim_rscinfo).')
        # the grid coordinates are more reliable: zone from the grid center
        lon_c = (float(geo['x'][0]) + float(geo['x'][-1])) / 2.0
        lat_c = (float(geo['y'][0]) + float(geo['y'][-1])) / 2.0
    else:
        lon_c = x_first + (width - 1) / 2.0 * x_step
        lat_c = y_first + (length - 1) / 2.0 * y_step

    # ---------------- UTM zone ----------------
    zone = args.zone or utm_zone(lon_c, lat_c)

    # ---------------- inc / azi ----------------
    incfile = args.inc or find_companion(grdfile, '.inc') or 'NULL'
    azifile = args.azi or find_companion(grdfile, '.azi') or 'NULL'

    # ---------------- output names ----------------
    outname = args.outname
    if outname is None:
        outname = os.path.splitext(os.path.basename(grdfile))[0]
        outname = re.sub(r'[^A-Za-z0-9_\-]', '_', outname)
    cfgfile = args.out or os.path.splitext(grdfile)[0] + '_dsm.cfg'

    # ---------------- summary ----------------
    print('----------------------------------------------------------')
    print(' interferogram : %s' % grdfile)
    print(' rsc header    : %s' % rscfile)
    if geo is not None and not rsc_consistent:
        print(' size          : rsc %d x %d, grid %d x %d '
              '(WIDTH x FILE_LENGTH, grid wins)'
              % (width, length, len(geo['x']), len(geo['y'])))
    else:
        print(' size          : %d x %d (WIDTH x FILE_LENGTH)' % (width, length))
    print(' center lon/lat: %.6f, %.6f' % (lon_c, lat_c))
    print(' wavelength    : %s m' % wavelength)
    print(' incidence     : %s deg' % incid)
    print(' heading       : %s deg' % heading)
    print(' looking dir   : %s' % look)
    print(' UTM zone      : %s%s' % (zone, '  (auto)' if args.zone is None
                                    else '  (command line)'))
    print(' inc grid      : %s' % incfile)
    print(' azi grid      : %s' % azifile)
    print('----------------------------------------------------------')

    p = dict(alg=args.alg, dataformat=args.dataformat,
             inputformat=args.inputformat, obsmodel=args.obsmodel,
             unit=args.unit, minb=args.minb, maxb=args.maxb,
             minvar=args.minvar, maxvar=args.maxvar, fractor=args.fractor,
             smp=args.smp, threshold=args.threshold, lookingdir=look,
             psoksar=args.psoksar, flen=args.flen, fwid=args.fwid,
             topdepth=args.topdepth, extendingtype=args.extendingtype,
             subx=args.subx, suby=args.suby, zone=zone, isdisp=args.isdisp,
             outdir=args.outdir, unwfile=grdfile, incfile=incfile,
             azifile=azifile, outname=outname)
    write_cfg(cfgfile, p)
    print(' configure file: %s' % cfgfile)
    print(" run in MATLAB :  ps_dsm('" + cfgfile + "')")


if __name__ == '__main__':
    main()
