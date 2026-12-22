#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pdsm.py
=======
Python port of the PSOKINV downsampling chain for interferograms:
ps_dsm.m -> sim_getdsmcfg.m -> sim_quadfunc.m -> sim_quad2okinv.m
         -> sim_quadsub.m -> do_quadtree.m / split_test.m / process_quadtree.m
         -> sim_roi2profile.m

Supported (0.3.0 separates direct UNIFORM from the collected QUAD path):
  - UNIFORM selects exact native pixels at fixed row/column strides,
    preserving finite zeros and skipping selected nonfinite phase/geometry.
    It writes *_UNIFORM_{LL,UTM}_<zone>.inp and pixel-index/provenance files.
  - algorithms QUAD and RBASED (resolution-based sampling driven
    by a uniform fault model, sim_rbfunc.m / sim_rquads.m port)
  - input rasters: ROI_PAC binary (.unw + .rsc) and netCDF/GMT grids
    (.grd + .rsc), auto-detected per file or forced with the
    'Input data file format' cfg keyword (ROIPAC/NETCDF)
  - datatype phase (converted with wavelength/(-4pi)) or displacements
  - observation mode range (LOS vector from incidence/azimuth/lookingdir)
    and the E/N/V/AZIMUTH presets; left-looking sign convention
  - LOOKINGDIR in the rsc header has priority over the cfg value
  - outputs (QUAD): <outname>_QUAD_{LL,UTM}_<zone>.inp and
    <outname>_QUAD_{LL,UTM}_<zone>.quad.box.xy in the cfg outdir
    (the MATLAB intermediates *.qtd.dat/*.qtc.dat/*.wht.dat/*.qti.r4 are
    not written; nothing downstream uses them)
  - outputs (RBASED): <outname>_RB_{UTM,LL}_<zone>.inp and
    <outname>_<PROJ>_<zone>.rb.box.xy

Usage:
    python pdsm.py dsmcfg.cfg

The UTM conversions use the same public `utm_conversion` module as
py_insarfitting_LOSSIM.py (add its directory to PYTHONPATH).

Created 2026-11, completing the Python/GPU port of the psokinv chain.
"""

import os
import sys

import numpy as np


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def rmspace(s):
    """MCM_rmspace.m port: remove all whitespace."""
    return ''.join(str(s).split())


def sind(d):
    return np.sin(np.radians(d))


def cosd(d):
    return np.cos(np.radians(d))


# ----------------------------------------------------------------------
# dsm cfg parsing (sim_getdsmcfg.m port)
# ----------------------------------------------------------------------
CFG_DEFAULTS = dict(
    obsmodel='range', inputformat='', unit='m',
    presetvec=[np.nan, np.nan, np.nan], dataformat='phase',
    alg='UNIFORM', minb='', maxb='', smp=[], subx=[], suby=[],
    uniform_stride_rows=None, uniform_stride_cols=None, uniform_offset_row=None, uniform_offset_col=None,
    psoksar=[], lookingdir='right', extendingtype='foc',
    outdir='inp', zone='', isdisp=0, threshold='0.1',
)


def read_dsmcfg(cfgfile):
    """Parse a ps_dsm configure file. Returns a dict (sim_getdsmcfg)."""
    info = dict(CFG_DEFAULTS)
    if not os.path.exists(cfgfile):
        print('dsmcfg not found: %s' % cfgfile)
        return None
    with open(cfgfile, 'r', errors='replace') as fid:
        lines = fid.read().splitlines()

    def next_value(i):
        return lines[i + 1] if i + 1 < len(lines) else ''

    i = 0
    while i < len(lines):
        tline = lines[i]
        if '# Looking direction.' in tline:
            v = rmspace(next_value(i))
            info['lookingdir'] = {'R': 'right', 'RIGHT': 'right',
                                  'L': 'left', 'LEFT': 'left'}.get(
                                  v.upper(), v)
            i += 1
        elif '# Observation mode' in tline:
            info['obsmodel'] = next_value(i)
            i += 1
        elif '# Algorithm to downsample data' in tline:
            info['alg'] = next_value(i)
            i += 1
        elif '# Uniform stride rows' in tline:
            info['uniform_stride_rows'] = int(next_value(i)); i += 1
        elif '# Uniform stride columns' in tline:
            info['uniform_stride_cols'] = int(next_value(i)); i += 1
        elif '# Uniform offset row' in tline:
            info['uniform_offset_row'] = int(next_value(i)); i += 1
        elif '# Uniform offset column' in tline:
            info['uniform_offset_col'] = int(next_value(i)); i += 1
        elif '# Data format' in tline:
            info['dataformat'] = next_value(i)
            i += 1
        elif '# Input data file format' in tline:
            info['inputformat'] = rmspace(next_value(i))
            i += 1
        elif '# Fixed Projection Vector' in tline:
            info['presetvec'] = [float(t) for t in
                                 next_value(i).replace(',', ' ').split()]
            i += 1
        elif '# extendingtype of Distributed model(km)' in tline:
            info['extendingtype'] = rmspace(next_value(i))
            i += 1
        elif '# Data Unit' in tline:
            info['unit'] = rmspace(next_value(i))
            i += 1
        elif '# Minimum blocksize' in tline:
            info['minb'] = next_value(i)
            i += 1
        elif '# Maximum blocksize' in tline:
            info['maxb'] = next_value(i)
            i += 1
        elif '# Smoothing Parameter' in tline:
            info['smp'] = next_value(i)
            i += 1
        elif '# threshold of data resolution' in tline:
            info['threshold'] = next_value(i)
            i += 1
        elif '# Uniform model parameters' in tline:
            info['psoksar'] = next_value(i)
            i += 1
        elif '# Length of Distributed model(km)' in tline:
            info['flen'] = next_value(i)
            i += 1
        elif '# Width of Distributed model(km)' in tline:
            info['fwid'] = next_value(i)
            i += 1
        elif '# patch-size along strike' in tline:
            info['subx'] = next_value(i)
            i += 1
        elif '# patch-size along dip of Distributed model(km)' in tline:
            info['suby'] = next_value(i)
            i += 1
        elif ('# the variance value above the block which the image will be '
              'subdivided') in tline:
            info['minvar'] = next_value(i)
            i += 1
        elif ('# the variance value above the block which the image will be '
              'nulled') in tline:
            info['maxvar'] = next_value(i)
            i += 1
        elif '# Propotion of non-zero elements' in tline:
            info['fractor'] = next_value(i)
            i += 1
        elif '# Display the result,e.g 1(yes)or 0(no)' in tline:
            info['isdisp'] = float(next_value(i).split()[0])
            i += 1
        elif '# projection in UTM, as "UTM50S"' in tline:
            info['zone'] = next_value(i)
            i += 1
        elif '# the saving directory to inp file' in tline:
            info['outdir'] = next_value(i)
            i += 1
        elif '# number of InSAR files' in tline:
            info['numf'] = int(float(next_value(i).split()[0]))
            # sim_getdsmcfg consumes exactly two more lines (the
            # '**** INPUT/OUTPUT ****' banner and the column header)
            i += 4
            unwfile, incfile, azifile, outname = [], [], [], []
            for _ in range(info['numf']):
                tmp = lines[i].split()
                unwfile.append(tmp[1])
                incfile.append(tmp[2])
                azifile.append(tmp[3])
                outname.append(tmp[4])
                i += 1
            info.update(unwfile=unwfile, incfile=incfile,
                        azifile=azifile, outname=outname)
            continue
        i += 1
    return info


# ----------------------------------------------------------------------
# rsc header (sim_roirsc.m / sim_rscinfo.m subset port)
# ----------------------------------------------------------------------
RSC_DEFAULTS = dict(
    width=0, file_length=0, x_first=1., y_first=1., x_step=1., y_step=1.,
    x_unit='degres', y_unit='degres', heading_deg=-167.,
    projection='LATLON', incidence=np.nan, wavelength=0.056,
    lookingdir='right', lookingdir_from_rsc=0,
)


def rsc_name(datafile):
    """sim_rscname.m: <file>.rsc first, then strip-ext + .rsc."""
    cand = datafile + '.rsc'
    if os.path.isfile(cand):
        return cand
    alt = os.path.splitext(datafile)[0] + '.rsc'
    return alt if os.path.isfile(alt) else cand


def read_rsc(datafile):
    """Parse the .rsc header -> dict (flat KEY VALUE pairs)."""
    info = dict(RSC_DEFAULTS)
    rsc = rsc_name(datafile)
    if not os.path.isfile(rsc):
        print('%s is not found...' % rsc)
        return info
    with open(rsc, 'r', errors='ignore') as fid:
        for line in fid:
            tok = line.split()
            if len(tok) < 2:
                continue
            key, val = tok[0].upper(), tok[1]
            try:
                if key == 'WIDTH':
                    info['width'] = int(float(val))
                elif key in ('FILE_LENGTH', 'LENGTH'):
                    info['file_length'] = int(float(val))
                elif key == 'X_FIRST':
                    info['x_first'] = float(val)
                elif key == 'Y_FIRST':
                    info['y_first'] = float(val)
                elif key == 'X_STEP':
                    info['x_step'] = float(val)
                elif key == 'Y_STEP':
                    info['y_step'] = float(val)
                elif key == 'X_UNIT':
                    info['x_unit'] = val
                elif key == 'Y_UNIT':
                    info['y_unit'] = val
                elif key == 'HEADING_DEG':
                    info['heading_deg'] = float(val)
                elif key == 'PROJECTION':
                    info['projection'] = val
                elif key == 'INCIDENCE':
                    info['incidence'] = float(val)
                elif key == 'WAVELENGTH':
                    wl = float(val)
                    info['wavelength'] = wl * 100 if wl < 0.005 else wl
                elif key in ('LOOKINGDIR', 'LOOKDIR'):
                    v = val.upper()
                    info['lookingdir'] = 'left' if v.startswith('L') \
                        else 'right'
                    info['lookingdir_from_rsc'] = 1
            except ValueError:
                continue
    return info


def is_ncfile(datafile, declared=None):
    """sim_isncfile.m: extension + magic bytes; a non-empty declared
    ('NETCDF'/'ROIPAC') is honoured."""
    if declared in ('NETCDF', 'ROIPAC'):
        return declared == 'NETCDF'
    ext = os.path.splitext(datafile)[1].lower()
    if ext not in ('.grd', '.nc', '.cdf', '.nc4'):
        return False
    if not os.path.isfile(datafile):
        return False
    with open(datafile, 'rb') as fid:
        head = fid.read(8)
    return head[:3] == b'CDF' or head[:4] == b'\x89HDF'


def read_nc_grid(datafile):
    """Read a netCDF/GMT grid in the ROI_PAC orientation: matrix
    [file_length, width], row 1 = north, col 1 = west. Returns
    (data, xcoords or None, ycoords or None) (sim_readnc/sim_ncgeo)."""
    import xarray as xr
    ds = xr.open_dataset(datafile)
    varname = None
    for name, da in ds.data_vars.items():
        if da.ndim == 2:
            varname = name
            break
    if varname is None:
        raise ValueError('no 2-D data variable in %s' % datafile)
    da = ds[varname]
    dims = list(da.dims)
    # locate the x/y coordinate dims
    xdim = next((d for d in dims if d.lower() in
                 ('x', 'lon', 'longitude')), None)
    ydim = next((d for d in dims if d.lower() in
                 ('y', 'lat', 'latitude')), None)
    if xdim is None or ydim is None:
        raise ValueError('cannot identify x/y dims in %s: %s'
                         % (datafile, dims))
    raw = np.asarray(da.transpose(ydim, xdim).values, dtype=float)
    xcoords = np.asarray(ds[xdim].values, dtype=float) \
        if xdim in ds.coords else None
    ycoords = np.asarray(ds[ydim].values, dtype=float) \
        if ydim in ds.coords else None
    ds.close()
    if xcoords is not None and xcoords[-1] < xcoords[0]:
        raw = raw[:, ::-1]
        xcoords = xcoords[::-1]
    if ycoords is not None and ycoords[-1] > ycoords[0]:
        raw = raw[::-1, :]
        ycoords = ycoords[::-1]
    return raw, (xcoords, ycoords)


def rsc_info(datafile):
    """sim_rscinfo.m: rsc metadata, cross-checked against the grid's own
    coordinates for netCDF inputs (the grid wins on disagreement)."""
    info = read_rsc(datafile)
    if not is_ncfile(datafile):
        return info
    try:
        _, (xc, yc) = read_nc_grid(datafile)
    except Exception:
        return info
    if xc is None or yc is None:
        return info
    nx, ny = xc.size, yc.size
    dx = (xc[-1] - xc[0]) / (nx - 1)
    dy = (yc[-1] - yc[0]) / (ny - 1)
    tol = 1e-6
    mismatch = (info['width'] != nx or info['file_length'] != ny or
                abs(abs(info['x_step']) - abs(dx)) >
                tol * max(1., abs(dx)) or
                abs(abs(info['y_step']) - abs(dy)) >
                tol * max(1., abs(dy)) or
                abs(info['x_first'] - xc.min()) > abs(dx) / 2 or
                abs(info['y_first'] - yc.max()) > abs(dy) / 2)
    if mismatch:
        print(' sim_rscinfo: WARNING - the rsc header of')
        print('   %s' % datafile)
        print('   disagrees with the grid coordinates: rsc %d x %d vs '
              'grid %d x %d.' % (info['width'], info['file_length'],
                                 nx, ny))
        print('   the georeferencing of the GRID is used.')
        info['width'] = nx
        info['file_length'] = ny
        info['x_first'] = xc.min()
        info['x_step'] = abs(dx)
        info['y_first'] = yc.max()          # northern edge
        info['y_step'] = -abs(dy)
    # the netCDF reader normalises the grid to north-first (row 1 = north,
    # see sim_readnc), and sim_defreadroi forces y_step<0 accordingly
    # (cinfo.y_step = -abs(y_step)); do the same so that
    # y = y_first + (row-1)*y_step stays inside the grid
    if info['y_step'] > 0:
        info['y_step'] = -info['y_step']
    return info


def read_raster(datafile, info, declared=None):
    """Read an interferogram raster: netCDF grid or ROI_PAC float32.

    NaN cells are zeroed exactly like sim_defreadroi does
    (cdata(isnan(cdata)) = 0), so the quadtree statistics only see
    genuine non-zero samples."""
    if is_ncfile(datafile, declared):
        data, _ = read_nc_grid(datafile)
        if data.shape != (info['file_length'], info['width']):
            print(' sim_readnc: WARNING - grid size [%d x %d] disagrees '
                  'with the header [%d x %d].'
                  % (data.shape[0], data.shape[1], info['file_length'],
                     info['width']))
    else:
        n = info['file_length'] * info['width']
        data = np.fromfile(datafile, dtype='<f4', count=n)
        data = data.reshape(info['file_length'], info['width'])
    data[np.isnan(data)] = 0
    return data


# ----------------------------------------------------------------------
# quadtree decomposition (do_quadtree.m / split_test.m port)
# ----------------------------------------------------------------------
def split_test(block, minvar, maxvar, mindim, maxdim, fraction):
    """split_test.m port -> 0 keep, 1 subdivide, 2 ignore (null).

    NOTE: NaN never reaches this function - read_raster zeroes masked
    cells exactly like sim_defreadroi (cdata(isnan(cdata)) = 0)."""
    m = block.shape[1]
    nz = np.count_nonzero(block)
    if m > maxdim:
        return 1
    if nz == 0:
        return 2
    if (nz / float(m * m)) < fraction and m > mindim:
        return 1
    if (nz / float(m * m)) < fraction and m <= mindim:
        return 2
    nzs = block[block != 0]
    mn = nzs.mean()
    variance = nzs.var(ddof=1)          # MATLAB var normalizes by N-1
    if variance >= minvar and m > mindim:
        return 1
    if variance >= maxvar and m > mindim:
        return 2
    return 0


def do_quadtree(indata, minvar, maxvar, mindim, maxdim, fraction):
    """do_quadtree.m port. Returns a square decomposition matrix whose
    nonzero entries mark block sizes at their top-left corners."""
    nrow, ncol = indata.shape
    # pad to a square power-of-two (sim_quadsub: next pow2 per dim, then
    # square at the larger side; padding at bottom/right)
    def next_pow2(n):
        d = int(np.floor(np.log2(n)))
        return 2 ** d if 2 ** d == n else 2 ** (d + 1)
    s = max(next_pow2(nrow), next_pow2(ncol))
    if s != nrow or s != ncol:
        tmp = np.zeros((s, s), dtype=indata.dtype)
        tmp[:nrow, :ncol] = indata
        indata = tmp
    decomp = np.zeros((s, s))
    sys.setrecursionlimit(max(1000, s * 2))

    def recurse(block, sr, sc):
        m = block.shape[0]
        split = split_test(block, minvar, maxvar, mindim, maxdim, fraction)
        if split in (0, 2):
            decomp[sr, sc] = m
            return
        h = m // 2
        recurse(block[:h, :h], sr, sc)
        recurse(block[h:, :h], sr + h, sc)
        recurse(block[:h, h:], sr, sc + h)
        recurse(block[h:, h:], sr + h, sc + h)

    recurse(indata, 0, 0)
    return decomp


def process_quadtree(decomp, indata, mindim, qtfrac):
    """process_quadtree.m port -> qtc array (col center, row center,
    mean of nonzeros, size), 1-based centers as in MATLAB."""
    s = decomp.shape[0]
    rows = []
    i = int(np.log2(mindim))
    imax = int(np.log2(s))
    while i <= imax:
        size = 2 ** i
        pos = np.argwhere(decomp == size)      # top-left corners
        for r, c in pos:
            block = indata[r:r + size, c:c + size]
            if np.count_nonzero(block) / float(size * size) >= qtfrac:
                col1b = c + 1                    # 1-based top-left col
                row1b = r + 1
                center_col = (col1b + col1b - 1 + size) / 2.
                center_row = (row1b + row1b - 1 + size) / 2.
                rows.append((center_col, center_row,
                             block[block != 0].mean(), size))
        i += 1
    if not rows:
        return np.zeros((0, 4))
    return np.array(rows)


# ----------------------------------------------------------------------
# profile sampling (sim_roi2profile.m port, xstep=ystep=1)
# ----------------------------------------------------------------------
def roi2profile(datafile, info, x, y, declared=None):
    """Sample a raster at (x, y); returns per-point mean (1x1 window).
    Out-of-range samples give NaN (sim_roi2profile, xstep=ystep=1)."""
    alldata = read_raster(datafile, info, declared)
    xfirst, yfirst = info['x_first'], info['y_first']
    xstep, ystep = info['x_step'], info['y_step']
    nx, ny = info['width'], info['file_length']
    outp = np.zeros(len(x))
    for ni in range(len(x)):
        coffx = int(np.floor((x[ni] - xfirst) / xstep + 1e-9)) + 1
        coffy = int(np.floor((yfirst - y[ni]) / abs(ystep) + 1e-9)) + 1
        if coffx < 1 or coffx > nx or coffy < 1 or coffy > ny:
            outp[ni] = np.nan
        else:
            outp[ni] = alldata[coffy - 1, coffx - 1]
    return outp


def _sanitize_profile(vals):
    """The inc/azi NaN & outlier replacement of sim_quad2okinv."""
    m = np.nanmean(vals)
    vals = np.where(np.isnan(vals), m, vals)
    vals[np.abs(vals) < 0.0001] = m
    vals[vals <= m - 10] = m
    vals[vals > m + 10] = m
    return vals


# ----------------------------------------------------------------------
# UTM helpers (via the public utm_conversion module)
# ----------------------------------------------------------------------
def _utm_zone(zone):
    """'46 N'/'46N'/'UTM46N' -> (zone_number:int, zone_letter:str)."""
    z = rmspace(zone).upper()
    num = ''.join(ch for ch in z if ch.isdigit())
    letter = z[-1] if z and z[-1].isalpha() else 'N'
    return int(num), letter


def ll2utm(lon, lat, zone):
    import utm_conversion
    zn, zl = _utm_zone(zone)
    lat = np.atleast_1d(np.asarray(lat, float))
    lon = np.atleast_1d(np.asarray(lon, float))
    scalar = lat.shape == (1,) and lon.shape == (1,)
    e, n = utm_conversion.lltoutm(lat, lon,
                                  force_zone_number=zn,
                                  force_zone_letter=zl)
    if scalar:
        return float(np.asarray(e)[0]), float(np.asarray(n)[0])
    return e, n


def utm2ll(easting, northing, zone):
    import utm_conversion
    zn, zl = _utm_zone(zone)
    e = np.atleast_1d(np.asarray(easting, float))
    nn = np.atleast_1d(np.asarray(northing, float))
    scalar = e.shape == (1,) and nn.shape == (1,)
    lat, lon = utm_conversion.utmtoll(e, nn, zn, zl)
    if scalar:
        return float(np.asarray(lon)[0]), float(np.asarray(lat)[0])
    return lon, lat


# ----------------------------------------------------------------------
# per-file processing (sim_quad2okinv.m port)
# ----------------------------------------------------------------------
def quad2okinv(unwfile, incfile, azifile, output_path,
               qtblocksize, qtmaxblocksize, qtminvar, qtmaxvar,
               qtfrac, outname, zone, info_cfg, declared=None,
               smethod='QUAD'):
    """Downsample one interferogram and write the .inp / .quad.box.xy
    products (LL + UTM pair), following sim_quad2okinv.m. Returns the
    7-column data array."""
    info = rsc_info(unwfile)
    data = read_raster(unwfile, info, declared)
    print('ps_dsm: lookingdir from UNWFILE   is %s' % info['lookingdir'])
    print('ps_dsm: lookingdir from configure is %s' % info_cfg['lookingdir'])
    lookingdir = info_cfg['lookingdir']
    if info['lookingdir'] != lookingdir:
        if info['lookingdir_from_rsc']:
            lookingdir = info['lookingdir']
            print('ps_dsm: lookingdir is forced based on the rsc '
                  'header to %s' % lookingdir)
        elif lookingdir:
            print('ps_dsm: info.lookingdir is forced based on the cfg '
                  'to %s' % lookingdir)

    # ---- quadtree decomposition
    decomp = do_quadtree(data, qtminvar, qtmaxvar, qtblocksize,
                         qtmaxblocksize, qtfrac)
    qtc = process_quadtree(decomp, data, qtblocksize, qtfrac)
    if qtc.size == 0:
        print('pdsm: no datapoints generated for %s' % unwfile)
        return None
    print('pdsm: %d datapoints generated' % qtc.shape[0])

    x_ref, y_ref = info['x_first'], info['y_first']
    x_grid, y_grid = info['x_step'], info['y_step']
    quad = np.zeros((qtc.shape[0], 3))
    quad[:, 0] = qtc[:, 0] * x_grid + x_ref
    quad[:, 1] = qtc[:, 1] * y_grid + y_ref
    quad[:, 2] = qtc[:, 2]

    # ---- datatype conversion (phase -> displacement, times outputunit)
    unit = info_cfg['unit'].upper()
    outputunit = {'M': 1., 'CM': 100., 'MM': 1000.}.get(unit, 1.)
    print('ps_dsm: datatype->%s' % info_cfg['dataformat'])
    #
    print(outputunit, info_cfg['dataformat'])
    #
    if info_cfg['dataformat'].upper() == 'PHASE':
        tmpdata = quad[:, 2] * info['wavelength'] / (-4. * np.pi) \
            * outputunit
    else:
        tmpdata = quad[:, 2]
    ok = ~np.isnan(tmpdata)
    quad[ok, 2] = tmpdata[ok]

    # ---- incidence / azimuth profiles
    if not incfile or incfile.upper() == 'NULL' or \
            not os.path.isfile(incfile):
        print(' %s is not available...' % incfile)
        incs = quad[:, 2] * 0 + info['incidence']
    else:
        incs = roi2profile(incfile, rsc_info(incfile), quad[:, 0],
                           quad[:, 1], declared)
        incs = _sanitize_profile(incs)
    if not azifile or azifile.upper() == 'NULL' or \
            not os.path.isfile(azifile):
        azis = quad[:, 2] * 0 + info['heading_deg']
    else:
        azis = roi2profile(azifile, rsc_info(azifile), quad[:, 0],
                           quad[:, 1], declared)
        azis = _sanitize_profile(azis)

    # ---- coordinate conversion (OUTPROJ is 'LL' in the ps_dsm chain)
    OUTPROJ = 'LL'
    if 'utm' in info['projection'].lower():
        if not info['x_unit'].lower().startswith('k'):
            quad[:, 0] = quad[:, 0] / 1000.
        if not info['y_unit'].lower().startswith('k'):
            quad[:, 1] = quad[:, 1] / 1000.
        if 'utm' not in OUTPROJ.lower():
            lat, lon = utm2ll(quad[:, 0] * 1000., quad[:, 1] * 1000., zone)
            quad[:, 1], quad[:, 0] = lat, lon
    else:
        if 'utm' in OUTPROJ.lower():
            e0, n0 = ll2utm(quad[:, 0], quad[:, 1], zone)
            quad[:, 0] = e0 / 1000.
            quad[:, 1] = n0 / 1000.

    data_out = np.column_stack([quad, incs, azis,
                                quad[:, 2] * 0 + 1, quad[:, 2] * 0 + 1])

    # ---- LOS vector per observation mode
    leftlooking_sign = -1. if lookingdir == 'left' else 1.
    aziangle = data_out[:, 4]          # 5th column (azis), 0-based 4
    obs = info_cfg['obsmodel'].upper()
    inp = data_out.copy()
    if obs == 'E':
        inp[:, 3], inp[:, 4], inp[:, 5] = 1., 0., 0.
    elif obs == 'N':
        inp[:, 3], inp[:, 4], inp[:, 5] = 0., 1., 0.
    elif obs == 'V':
        inp[:, 3], inp[:, 4], inp[:, 5] = 0., 0., 1.
    elif obs == 'AZIMUTH':
        inp[:, 3] = sind(aziangle)
        inp[:, 4] = cosd(aziangle)
        inp[:, 5] = 0.
    elif obs == 'RANGE':
        inp[:, 3] = -cosd(aziangle) * sind(data_out[:, 3]) * \
            leftlooking_sign
        inp[:, 4] = sind(aziangle) * sind(data_out[:, 3]) * \
            leftlooking_sign
        inp[:, 5] = cosd(data_out[:, 3])
    presetvec = info_cfg['presetvec']
    if not any(np.isnan(presetvec)):
        inp[:, 3], inp[:, 4], inp[:, 5] = presetvec

    # ---- outputs
    zr = rmspace(zone)
    zfmt = '%15.8f %15.8f %11.8f %11.8f %11.8f %11.8f %11.8f\n'
    wfile = os.path.join(output_path, '%s_%s_%s_%s.inp'
                         % (outname, smethod, OUTPROJ, zr))
    with open(wfile, 'w') as fid:
        for row in inp:
            fid.write(zfmt % tuple(row))
    # companion UTM .inp
    if 'utm' not in OUTPROJ.lower():
        e0, n0 = ll2utm(inp[:, 0], inp[:, 1], zone)
        data_u = inp.copy()
        data_u[:, 0] = e0 / 1000.
        data_u[:, 1] = n0 / 1000.
        outinpT = os.path.join(output_path, '%s_%s_UTM_%s.inp'
                               % (outname, smethod, zr))
        with open(outinpT, 'w') as fid:
            for row in data_u:
                fid.write(zfmt % tuple(row))
    else:
        lon, lat = utm2ll(inp[:, 0], inp[:, 1], zone)
        data_u = inp.copy()
        data_u[:, 0], data_u[:, 1] = lon, lat
        outinpT = os.path.join(output_path, '%s_%s_LL.inp'
                               % (outname, smethod))
        with open(outinpT, 'w') as fid:
            for row in data_u:
                fid.write(('%12.6f' * 7 + '\n') % tuple(row))

    # Row order matches the .inp: preserve each mean's native-grid support.
    sizes = qtc[:, 3].astype(int)
    rows = (qtc[:, 1] - (sizes + 1) / 2).astype(int)
    cols = (qtc[:, 0] - (sizes + 1) / 2).astype(int)
    np.savez_compressed(os.path.join(output_path, f'{outname}_{smethod}_blocks.npz'),
                        row0=rows, col0=cols, size=sizes)

    # ---- quad box polygons (LL and UTM), following sim_quadsub
    box_ll = os.path.join(output_path, '%s_%s_LL_%s.quad.box.xy'
                          % (outname, smethod, zr))
    box_utm = os.path.join(output_path, '%s_%s_UTM_%s.quad.box.xy'
                           % (outname, smethod, zr))
    fid_ll = open(box_ll, 'w')
    fid_utm = open(box_utm, 'w')
    for j in range(qtc.shape[0]):
        csize = qtc[j, 3]
        x1 = (qtc[j, 0] - csize / 2. - 0.5) * x_grid + x_ref
        x2 = (qtc[j, 0] + csize / 2. - 0.5) * x_grid + x_ref
        y1 = (qtc[j, 1] - csize / 2. - 0.5) * y_grid + y_ref
        y2 = (qtc[j, 1] + csize / 2. - 0.5) * y_grid + y_ref
        if 'utm' in info['projection'].lower():
            if not info['x_unit'].lower().startswith('k'):
                x1, x2, y1, y2 = x1 / 1000., x2 / 1000., \
                    y1 / 1000., y2 / 1000.
            utmx1, utmx2, utmy1, utmy2 = x1, x2, y1, y2
            llx1, lly1 = utm2ll(utmx1 * 1000., utmy1 * 1000., zone)
            llx2, lly2 = utm2ll(utmx2 * 1000., utmy2 * 1000., zone)
        else:
            llx1, lly1 = x1, y1
            llx2, lly2 = x2, y2
            utmx1, utmy1 = ll2utm(x1, y1, zone)
            utmx2, utmy2 = ll2utm(x2, y2, zone)
            utmx1, utmy1 = utmx1 / 1000., utmy1 / 1000.
            utmx2, utmy2 = utmx2 / 1000., utmy2 / 1000.
        for fx, fy in ((fid_ll, (llx1, lly1)), (fid_ll, (llx1, lly2)),
                       (fid_ll, (llx2, lly2)), (fid_ll, (llx2, lly1)),
                       (fid_ll, (llx1, lly1))):
            fx.write('%18.10f %18.10f \n' % (fy[0], fy[1]))
        fid_ll.write('> \n')
        for fx, fy in ((fid_utm, (utmx1, utmy1)), (fid_utm, (utmx1, utmy2)),
                       (fid_utm, (utmx2, utmy2)), (fid_utm, (utmx2, utmy1)),
                       (fid_utm, (utmx1, utmy1))):
            fx.write('%18.10f %18.10f \n' % (fy[0], fy[1]))
        fid_utm.write('> \n')
    fid_ll.close()
    fid_utm.close()
    print('pdsm: written %s' % wfile)
    return inp


# ----------------------------------------------------------------------
# RBASED resolution sampling (sim_rbfunc.m / sim_rquads.m port)
# ----------------------------------------------------------------------
def _parse_fault_vec(text, nf):
    """textscan(cfgline, '%f', nf): parse floats, keep at most nf.
    A single value is left as a scalar (sim_fpara4G broadcasts it)."""
    vals = [float(t) for t in str(text).replace(',', ' ').split()]
    if len(vals) > nf:
        vals = vals[:nf]
    return np.asarray(vals, dtype=float)


def _input2li(infile):
    """sim_input2li.m port: parse an oksar file -> (cxy, focal, slip, fgeo,
    k)."""
    cxy, focal, slip, fgeo = [], [], [], []
    with open(infile, 'r', errors='replace') as fid:
        lines = fid.read().splitlines()
    i = 0
    while i < len(lines):
        tline = lines[i]
        if '--- Fault' in tline:
            tok = tline.split()
            cxy.append([float(tok[0]), float(tok[1])])
            out = lines[i + 1].split()
            focal.append([float(out[j]) if j < len(out) else np.nan
                            for j in range(3)])
            out = lines[i + 2].split()
            slip.append([float(out[j]) if j < len(out) else np.nan
                         for j in range(2)])
            out = lines[i + 3].split()
            fgeo.append([float(out[j]) if j < len(out) else np.nan
                         for j in range(3)])
            i += 4
            continue
        i += 1
    k = len(cxy)
    return (np.asarray(cxy).reshape(k, 2), np.asarray(focal).reshape(k, 3),
            np.asarray(slip).reshape(k, 2), np.asarray(fgeo).reshape(k, 3),
            k)


def oksar2sim(inpf):
    """sim_oksar2SIM.m port: oksar -> fpara (m x 10), merging duplicate
    faults by summing their slips."""
    cxy, focal, slip, fgeo, k = _input2li(inpf)
    fpara = np.zeros((k, 10))
    for ni in range(k):
        dell = fgeo[ni, 1] * cosd(focal[ni, 2])
        fpara[ni, 0] = cxy[ni, 0] / 1000. + dell * sind(focal[ni, 1] + 90.)
        fpara[ni, 1] = cxy[ni, 1] / 1000. + dell * cosd(focal[ni, 1] + 90.)
        fpara[ni, 2] = focal[ni, 1]
        fpara[ni, 3] = focal[ni, 2]
        fpara[ni, 4] = fgeo[ni, 1] * sind(focal[ni, 2])
        fpara[ni, 5] = fgeo[ni, 2] - fgeo[ni, 1]
        fpara[ni, 6] = fgeo[ni, 0]
        fpara[ni, 7] = slip[ni, 0] * cosd(focal[ni, 3])
        fpara[ni, 8] = slip[ni, 0] * sind(focal[ni, 3])
        fpara[ni, 9] = slip[ni, 1]
    fpara = fpara[~np.isnan(fpara[:, 0])]
    # merge duplicated faults (same geometry), summing the slip
    cfpara = []
    work = fpara.tolist()
    while work:
        ref = work[0]
        dist = np.sqrt((ref[0] - fpara[:, 0]) ** 2 +
                       (ref[1] - fpara[:, 1]) ** 2 +
                       (ref[4] - fpara[:, 4]) ** 2 +
                       (ref[2] - fpara[:, 2]) ** 2 +
                       (ref[3] - fpara[:, 3]) ** 2)
        index = np.where(dist <= 10e-8)[0]
        merged = fpara[index[0]].copy()
        merged[7:] = 0.
        for idx in index:
            merged[7] += fpara[idx, 7]
            merged[8] += fpara[idx, 8]
            merged[9] += fpara[idx, 9]
        cfpara.append(merged)
        work = [r for r in work if not any(
            np.sqrt(sum((np.asarray(r)[[0, 1, 4, 2, 3]] -
                         fpara[idx][[0, 1, 4, 2, 3]]) ** 2)) <= 10e-8
            for idx in index)]
    return np.asarray(cfpara).reshape(-1, 10)


def openfault(modelfile):
    """sim_openfault.m port: load a .simp or .oksar uniform fault model
    -> (fpara[n,10], zone str or None)."""
    ext = os.path.splitext(modelfile)[1].upper()
    if ext == '.SIMP':
        from psmest import simp2fpara
        fpara, zone = simp2fpara(modelfile)
        return fpara, zone
    if ext == '.OKSAR':
        return oksar2sim(modelfile), None
    raise ValueError('unsupported fault model format: %s' % modelfile)


def fpara2rand_up(fpara, wid, length):
    """sim_fpara2rand_UP.m port: move each fault up to the surface
    (depth = 0), reset its width/length from wid/length, and re-centre
    x/y on the mid-point of the up-dip (top) edge."""
    fpara = np.asarray(fpara, dtype=float)
    rfpara = fpara.copy()
    wid = np.zeros(len(fpara)) + np.asarray(wid, dtype=float).ravel()[0] \
        if np.ndim(wid) == 0 else np.asarray(wid, dtype=float).ravel()
    length = np.zeros(len(fpara)) + np.asarray(length, dtype=float).ravel()[0] \
        if np.ndim(length) == 0 else np.asarray(length, dtype=float).ravel()
    for p in range(len(fpara)):
        xcent = fpara[p, 0]
        ycent = fpara[p, 1]
        rlen = fpara[p, 6]
        depth = fpara[p, 4]
        strike = fpara[p, 2]
        dip = fpara[p, 3]
        ul = -0.5 * rlen + 1j * 0. * cosd(dip)
        strkr = np.radians(90. - strike)
        ul = (xcent + 1j * ycent) + ul * np.exp(1j * strkr)
        top = depth
        rwidth = top / sind(dip)
        rul = 0. * rlen + 1j * rwidth * cosd(dip)
        rur = 1. * rlen + 1j * rwidth * cosd(dip)
        rul = ul + rul * np.exp(1j * strkr)
        rur = ul + rur * np.exp(1j * strkr)
        rfpara[p, 4] = 0.
        rfpara[p, 0] = (np.real(rul) + np.real(rur)) / 2.
        rfpara[p, 1] = (np.imag(rul) + np.imag(rur)) / 2.
        rfpara[p, 5] = wid[p]
        rfpara[p, 6] = length[p]
    return rfpara


def calrake(fpara, thld=0.):
    """sim_calrake.m port -> rake angles (deg) of faults with
    slip magnitude >= thld."""
    slip = np.sqrt(fpara[:, 7] ** 2 + fpara[:, 8] ** 2)
    index = np.where(slip >= thld)[0]
    return np.degrees(np.arctan2(fpara[index, 8], fpara[index, 7]))


def _rquads_green(fpara, subxsize, subysize, flen, fwid, extendingtype,
                  inp7, alpha=0.5):
    """sim_fpara4G.m subset for the RBASED chain (dampingfactor = 1,
    isfix = 0, listmodel = 0, isrefine = 0, isopening = 0, thd = 0,
    topdepth = 0): discretize each fault with sim_fpara2dist, build the
    per-fault Laplacians and the [strike dip] unit-slip Green matrix.
    Returns (G[npts, 2*npatch], laps = list of per-fault Laplacians)."""
    from psmest import fpara2dist, fpara2index, fpara2lapv2, oksargreen
    nf = fpara.shape[0]
    flen = np.zeros(nf) + flen.ravel()[0] if flen.size < nf else flen
    fwid = np.zeros(nf) + fwid.ravel()[0] if fwid.size < nf else fwid
    subxsize = np.zeros(nf) + subxsize.ravel()[0] \
        if subxsize.size < nf else subxsize
    subysize = np.zeros(nf) + subysize.ravel()[0] \
        if subysize.size < nf else subysize
    wfpara = []
    laps = []
    for nof in range(nf):
        tem = fpara2dist(fpara[nof], flen[nof], fwid[nof],
                         subxsize[nof], subysize[nof],
                         extendingtype, 0.)
        _, tem = fpara2index(tem)
        laps.append(fpara2lapv2(tem))
        wfpara.append(tem)
    wfpara = np.vstack(wfpara)
    G = oksargreen(wfpara, inp7, alpha)
    return G, laps


def _rb_sanitize(vals, is_inc):
    """inc/azi outlier replacement of sim_rquads.m (slightly different
    from the sim_quad2okinv variant: the valid mask excludes zeros, and
    there is no abs() test for the azimuth)."""
    vals = np.asarray(vals, dtype=float)
    flag = (~np.isnan(vals)) & (vals != 0)
    m = vals[flag].mean() if flag.any() else np.nan
    vals = np.where(np.isnan(vals), m, vals)
    if is_inc:
        vals[np.abs(vals) < 0.0001] = m
    vals[vals <= m - 10] = m
    vals[vals > m + 10] = m
    return vals, m


def rquads(fpara, unwfile, incfile, azifile, outfile, maxblocksize,
           minblocksize, fractor, qtminvar, qtmaxvar, threshold, lamd,
           subxsize, subysize, zone, flen, fwid, info_cfg, declared=None):
    """sim_rquads.m port: resolution-based quadtree downsampling.

    Multi-scale loop (blocksize maxb -> minb): quadtree-decompose the
    still-unresolved area at the current blocksize, add the block centres
    to the running point set, build the damped Green resolution matrix
    N = GG(GG'GG)^-1GG' with GG = [G; L], and keep the blocks whose new
    diagonal falls below the threshold; the rest are re-examined at the
    next finer scale. Returns input[n,7] in UTM km (x, y, los, E, N, U,
    w) and writes the sampling polygons to `outfile`."""
    info = rsc_info(unwfile)
    data = read_raster(unwfile, info, declared)
    # lookingdir: rsc keyword wins over the cfg value (ps_dsm.m rule)
    lookingdir = info_cfg['lookingdir']
    if info['lookingdir'] != lookingdir:
        if info['lookingdir_from_rsc']:
            lookingdir = info['lookingdir']
            print('ps_dsm: lookingdir is forced based on the rsc '
                  'header to %s' % lookingdir)
        elif lookingdir:
            print('ps_dsm: info.lookingdir is forced based on the cfg '
                  'to %s' % lookingdir)
    leftlooking_sign = -1. if lookingdir == 'left' else 1.
    print(' sim_rquads: lookingdir is %s (e/n sign %d)'
          % (lookingdir, leftlooking_sign))

    x_ref, y_ref = info['x_first'], info['y_first']
    x_grid, y_grid = info['x_step'], info['y_step']
    wavelength = info['wavelength']
    nf = fpara.shape[0]

    # pad to square power-of-two (zeros), like sim_quadsub/sim_rquads
    def next_pow2(n):
        d = int(np.floor(np.log2(n)))
        return 2 ** d if 2 ** d == n else 2 ** (d + 1)
    s = max(next_pow2(data.shape[0]), next_pow2(data.shape[1]))
    if s != data.shape[0] or s != data.shape[1]:
        tmp = np.zeros((s, s), dtype=data.dtype)
        tmp[:data.shape[0], :data.shape[1]] = data
        data = tmp
    mdim = data.shape[0]

    unit = info_cfg['unit'].upper()
    outputunit = {'M': 1., 'CM': 100., 'MM': 1000.}[unit]
    if info_cfg['dataformat'].upper() == 'DISPLACEMENTS':
        losfactor = 1.
    else:
        losfactor = wavelength / (-4. * 3.14159265)   # sim_rquads literal
    #
    # 
    #
    obs = info_cfg['obsmodel'].upper()

    input_ = np.zeros((0, 7))
    # MATLAB's rand() is clock-seeded, so its jitter differs every run;
    # a fixed seed keeps the Python port reproducible
    rng = np.random.default_rng(20261107)
    fid = open(outfile, 'w')
    for its in range(int(round(np.log2(maxblocksize))),
                     int(round(np.log2(minblocksize))) - 1, -1):
        blocksize = 2. ** its
        # sim_rquads line 158-163: NaN->0, then EARLY RETURN when no
        # nonzero phase remains. The early return skips the final
        # input(:,7)=1 fixup, so column 7 keeps its zeros (tinput is
        # initialized with zeros and column 7 is never set in the loop)
        data[np.isnan(data)] = 0.
        if np.count_nonzero(data) < 1:
            print(' sim_rquads: no valid data left, early return '
                  '(weights stay 0)')
            return input_
        print(' Starting downsampling with a blocksize of %d with a '
              'fractor of %s' % (blocksize, fractor))
        output = do_quadtree(data, qtminvar, qtmaxvar, blocksize,
                             blocksize, fractor)
        qtc = process_quadtree(output, data, minblocksize, fractor)
        if qtc.shape[0] == 0:
            continue
        # drop the padding points outside the real image
        keep = (qtc[:, 0] <= info['width']) & \
               (qtc[:, 1] <= info['file_length'])
        qtc = qtc[keep]
        npoints = qtc.shape[0]
        tinput = np.zeros((npoints, 7))
        tinput[:, 0] = qtc[:, 0] * x_grid + x_ref
        tinput[:, 1] = qtc[:, 1] * y_grid + y_ref

        # incidence profile
        if incfile and os.path.isfile(incfile):
            incs, meaninc = _rb_sanitize(
                roi2profile(incfile, rsc_info(incfile), tinput[:, 0],
                            tinput[:, 1], declared), True)
        else:
            incs = np.zeros(npoints) + info['incidence']
        # azimuth profile
        if azifile and os.path.isfile(azifile):
            azis, meanazi = _rb_sanitize(
                roi2profile(azifile, rsc_info(azifile), tinput[:, 0],
                            tinput[:, 1], declared), False)
            print('ps_dsm: mean azimuth %s' % meanazi)
        else:
            azis = np.zeros(npoints) + info['heading_deg']

        print(' sim_rquads: outputunit: %s' % outputunit)
        print('             the input data are in %s' % obs)
        #
        #
        tinput[:, 2] = qtc[:, 2] * losfactor * outputunit
        #
        if obs in ('PHASE', 'RANGE', 'RNG'):
            tinput[:, 3] = -1. * cosd(azis) * sind(incs) * leftlooking_sign
            tinput[:, 4] = sind(azis) * sind(incs) * leftlooking_sign
            tinput[:, 5] = cosd(incs)
        elif obs in ('AZI', 'AZIMUTH'):
            tinput[:, 3] = sind(azis)
            tinput[:, 4] = cosd(azis)
            tinput[:, 5] = 0.
        else:
            raise ValueError('unknown observation mode: %s' % obs)

        # projection conversion to UTM km (the resolution/G domain)
        if 'utm' in info['projection'].lower():
            if not info['x_unit'].lower().startswith('k'):
                tinput[:, 0] /= 1000.
            if not info['y_unit'].lower().startswith('k'):
                tinput[:, 1] /= 1000.
        else:
            e0, n0 = ll2utm(tinput[:, 0], tinput[:, 1], zone)
            tinput[:, 0], tinput[:, 1] = e0 / 1000., n0 / 1000.

        ns = input_.shape[0]
        input_ = np.vstack([input_, tinput])
        ne = input_.shape[0]

        # ---- resolution matrix (sim_rquads retry loop) ----
        # NOTE: the MATLAB loop applies the anti-singularity jitter after
        # EVERY build, including the final clean one, so the accepted
        # coordinates carry up to ~1e-2 km per axis per iteration of
        # random offset. The dr decisions use the pre-jitter G.
        while True:
            G, laps = _rquads_green(fpara, subxsize, subysize, flen, fwid,
                                    info_cfg['extendingtype'], input_)
            input_[:, 0] += rng.random() * 0.01
            input_[:, 1] += rng.random() * 0.01
            if not np.isnan(G).any():
                break
            print(' sim_rquads: NaN in G, jittering the input coords')
        numf = G.shape[1]
        L = np.zeros((numf, numf))
        norl = 0
        for nj in range(nf):
            tlap = laps[nj]
            nsize = tlap.shape[0]
            cnorl = norl
            norl += nsize * 2
            L[cnorl:norl, cnorl:norl] = lamd[0] * np.block(
                [[tlap, tlap * 0.], [tlap * 0., tlap]])
        GG = np.vstack([G, L])
        print(' >> Now G size: %d and %d' % (G.shape[0], G.shape[1]))
        # diag(N) without forming N: N = GG @ S, S = (GG'GG)^-1 GG'
        S = np.linalg.solve(GG.T @ GG, GG.T)
        dr = np.einsum('ij,ji->i', GG, S)[:ns + npoints]
        dr_new = dr[ns:ne]
        # sampling mode (isinv ~= 1 in the MATLAB chain): well-resolved
        # blocks (dr >= threshold) are accepted, the rest subdivided
        noindex = np.where(dr_new >= threshold)[0]
        yeindex = np.where(dr_new < threshold)[0]
        if its != int(round(np.log2(minblocksize))):
            input_ = np.delete(input_, ns + noindex, axis=0)
        isok = np.zeros_like(data)
        for ni in noindex:
            r0 = int(qtc[ni, 1] - qtc[ni, 3] / 2. - 0.5)
            r1 = int(qtc[ni, 1] + qtc[ni, 3] / 2. - 0.5)
            c0 = int(qtc[ni, 0] - qtc[ni, 3] / 2. - 0.5)
            c1 = int(qtc[ni, 0] + qtc[ni, 3] / 2. - 0.5)
            isok[r0:r1, c0:c1] = 1
        if its == int(round(np.log2(minblocksize))):
            yeindex = np.concatenate([yeindex, noindex])
        # sampling polygons of the accepted blocks
        for ni in yeindex:
            csize = qtc[ni, 3]
            x1 = (qtc[ni, 0] - csize / 2. - 0.5) * x_grid + x_ref
            x2 = (qtc[ni, 0] + csize / 2. - 0.5) * x_grid + x_ref
            y1 = (qtc[ni, 1] - csize / 2. - 0.5) * y_grid + y_ref
            y2 = (qtc[ni, 1] + csize / 2. - 0.5) * y_grid + y_ref
            if 'utm' in info['projection'].lower():
                if not info['x_unit'].lower().startswith('k'):
                    x1, x2 = x1 / 1000., x2 / 1000.
                if not info['y_unit'].lower().startswith('k'):
                    y1, y2 = y1 / 1000., y2 / 1000.
            fid.write('>\n')
            for xx, yy in ((x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)):
                fid.write('%10.8f %10.8f\n' % (xx, yy))
        data = data * isok
    fid.close()
    if input_.shape[0] == 0:
        return np.zeros((0, 7))
    # only reached when the loop runs to completion (sim_rquads line 417)
    input_[:, 6] = input_[:, 6] * 0 + 1
    print(' sim_rquads: %d datapoints kept' % input_.shape[0])
    return input_


def rbfunc(fpara, unwfile, incfile, azifile, outname, output_path,
           maxblocksize, minblocksize, threshold, lamd, subxsize,
           subysize, zone, flen, fwid, info_cfg, declared=None):
    """sim_rbfunc.m port: run rquads for one interferogram and write the
    <outname>_RB_UTM_<zone>.inp / <outname>_RB_LL_<zone>.inp pair plus
    the sampling polygon file. fractor is the sim_rbfunc default (0.2);
    ps_dsm does not pass the cfg value down."""
    fractor = 0.2
    info = rsc_info(unwfile)
    OUTPROJ = 'UTM' if 'utm' in info['projection'].lower() else 'LL'
    zr = rmspace(zone)
    outfile = os.path.join(output_path, '%s_%s_%s.rb.box.xy'
                           % (outname, OUTPROJ, zr))
    input_ = rquads(fpara, unwfile, incfile, azifile, outfile,
                    maxblocksize, minblocksize, fractor,
                    float(info_cfg['minvar']), float(info_cfg['maxvar']),
                    threshold, lamd, subxsize, subysize, zone, flen, fwid,
                    info_cfg, declared)
    if input_.shape[0] == 0:
        return None
    zfmt = '%12.6f %12.6f %12.6f %12.6f %12.6f %12.6f %12.6f\n'
    outinp = os.path.join(output_path, '%s_RB_UTM_%s.inp'
                          % (outname, zr))
    with open(outinp, 'w') as fid:
        for row in input_:
            fid.write(zfmt % tuple(row))
    data = input_.copy()
    lon, lat = utm2ll(data[:, 0] * 1000., data[:, 1] * 1000., zone)
    data[:, 0], data[:, 1] = lon, lat
    outinp_t = os.path.join(output_path, '%s_RB_LL_%s.inp'
                            % (outname, zr))
    with open(outinp_t, 'w') as fid:
        for row in data:
            fid.write(zfmt % tuple(row))
    print('pdsm: %s is done. value range: %s %s'
          % (unwfile, input_[:, 2].min(), input_[:, 2].max()))
    return input_


# ----------------------------------------------------------------------
# top level (ps_dsm.m port)
# ----------------------------------------------------------------------
def uniform2okinv(unwfile, incfile, azifile, output_path, outname, zone, info_cfg, declared=None):
    """Direct finite native pixels on a regular index lattice; never block means."""
    import json
    info = rsc_info(unwfile)
    def native(path):
        if is_ncfile(path, declared):
            return read_nc_grid(path)
        meta = rsc_info(path)
        a = np.fromfile(path, dtype='<f4').reshape(meta['file_length'], meta['width'])
        return a, (meta['x_first']+np.arange(a.shape[1])*meta['x_step'], meta['y_first']+np.arange(a.shape[0])*meta['y_step'])
    phase, (x,y) = native(unwfile)
    if x is None or y is None: raise ValueError('UNIFORM requires raster coordinates')
    def geometry(path, scalar):
        if not path: return np.full(phase.shape, scalar)
        a,(gx,gy)=native(path)
        if a.shape != phase.shape or not np.allclose(x,gx,rtol=0,atol=1e-10) or not np.allclose(y,gy,rtol=0,atol=1e-10):
            raise ValueError('UNIFORM phase/incidence/heading must share native coordinates')
        return a
    inc=geometry(incfile,info['incidence']);azi=geometry(azifile,info['heading_deg'])
    sr=info_cfg.get('uniform_stride_rows');sc=info_cfg.get('uniform_stride_cols')
    sr=int(float(info_cfg['minb'])) if sr is None else int(sr)
    sc=sr if sc is None else int(sc)
    off_r=info_cfg.get('uniform_offset_row');off_c=info_cfg.get('uniform_offset_col')
    off_r=sr//2 if off_r is None else int(off_r);off_c=sc//2 if off_c is None else int(off_c)
    if sr<1 or sc<1 or not 0<=off_r<sr or not 0<=off_c<sc:raise ValueError('Invalid UNIFORM stride/offset')
    rr,cc=np.meshgrid(np.arange(off_r,len(y),sr),np.arange(off_c,len(x),sc),indexing='ij');rr=rr.ravel();cc=cc.ravel()
    valid=np.isfinite(phase[rr,cc])&np.isfinite(inc[rr,cc])&np.isfinite(azi[rr,cc]);candidate=len(rr)
    rr,cc=rr[valid],cc[valid]
    if not len(rr):raise ValueError('UNIFORM produced no finite observations')
    xx,yy=x[cc],y[rr];ii,aa=inc[rr,cc],azi[rr,cc];values=phase[rr,cc].copy()
    if info_cfg['dataformat'].upper()=='PHASE':values *= -info['wavelength']/(4*np.pi)
    values *= {'M':1.,'CM':100.,'MM':1000.}[info_cfg['unit'].upper()]
    look=info['lookingdir'] if info.get('lookingdir_from_rsc') else info_cfg['lookingdir'];sign=-1 if look=='left' else 1
    vec=np.column_stack([-cosd(aa)*sind(ii)*sign,sind(aa)*sind(ii)*sign,cosd(ii)])
    obs=info_cfg['obsmodel'].upper()
    if obs in ['E','N','V']:vec[:]=np.eye(3)[['E','N','V'].index(obs)]
    elif obs=='AZIMUTH':vec=np.column_stack([sind(aa),cosd(aa),np.zeros(len(aa))])
    elif obs!='RANGE':raise ValueError('Unsupported UNIFORM observation mode: '+obs)
    if np.isfinite(info_cfg['presetvec']).all():vec[:]=info_cfg['presetvec']
    if 'utm' in info['projection'].lower():
        e=xx*(1000 if info['x_unit'].lower().startswith('k') else 1);n=yy*(1000 if info['y_unit'].lower().startswith('k') else 1)
        lon,lat=utm2ll(e,n,zone)
    else:lon,lat=xx,yy;e,n=ll2utm(lon,lat,zone)
    ll=np.column_stack([lon,lat,values,vec,np.ones(len(rr))]);utm=ll.copy();utm[:,0]=e/1000;utm[:,1]=n/1000
    prefix=os.path.join(output_path,outname+'_UNIFORM');zr=rmspace(zone)
    np.savetxt(prefix+'_LL_'+zr+'.inp',ll,fmt='%.17g');np.savetxt(prefix+'_UTM_'+zr+'.inp',utm,fmt='%.17g')
    np.savez_compressed(prefix+'_indices.npz',row0=rr,col0=cc,lon=lon,lat=lat,phase_rad=phase[rr,cc],incidence_deg=ii,heading_deg=aa,los_m=values,input=utm)
    with open(prefix+'_sampling.json','w') as f:
        json.dump(dict(algorithm='UNIFORM',operation='Direct native pixel stride, no averaging/interpolation/relocation',stride_rows=sr,stride_cols=sc,offset_row0=off_r,offset_col0=off_c,candidate_points=candidate,points=len(rr),nonfinite_selected_skipped=candidate-len(rr),finite_zero_is_valid=True),f,indent=2)
    return utm


def pdsm(cfgfile):
    info = read_dsmcfg(cfgfile)
    if info is None:
        return
    cfgdir = os.path.dirname(os.path.abspath(cfgfile))

    # input format declaration
    fmt = rmspace(info['inputformat']).upper()
    declared = 'NETCDF' if fmt in ('NETCDF', 'NC', 'GRD', 'GMT') else \
        ('ROIPAC' if fmt in ('ROIPAC', 'ROI_PAC', 'ROI', 'BIN', 'BINARY')
         else '')

    unit = info['unit'].upper()
    outputunit = {'M': 1., 'CM': 100., 'MM': 1000.}[unit]
    sdir = info['outdir'] if os.path.isabs(info['outdir']) \
        else os.path.join(cfgdir, info['outdir'])
    if not os.path.isdir(sdir):
        os.makedirs(sdir)

    qtblocksize = float(info['minb'])
    qtmaxblocksize = float(info['maxb'])
    qtminvar = float(info['minvar'])
    qtmaxvar = float(info['maxvar'])
    qtfrac = float(info['fractor'])
    zone = rmspace(info['zone'])
    zone = '%s %s' % (zone[-3:-1], zone[-1])   # MATLAB (end-2:end-1),end

    # ---- run log (console + <sdir>/<cfgbase>_dsm.log) ----
    import pslog
    logfile = os.path.join(
        sdir, os.path.splitext(os.path.basename(cfgfile))[0] + '_dsm.log')
    log = pslog.RunLog('pdsm', logfile)
    log.header(sys.argv, cfg=os.path.abspath(cfgfile),
               algorithm=info['alg'], dataformat=info['inputformat'],
               numf=info['numf'], outdir=sdir, zone=zone,
               minb=qtblocksize, maxb=qtmaxblocksize,
               minvar=qtminvar, maxvar=qtmaxvar, fractor=qtfrac)

    if info['alg'].upper() in ('UNIFORM', 'QUAD'):
        for ni in range(info['numf']):
            unw = info['unwfile'][ni]
            unw = unw if os.path.isabs(unw) else os.path.join(cfgdir, unw)
            inc = info['incfile'][ni]
            inc = '' if inc.upper() == 'NULL' else (
                inc if os.path.isabs(inc) else os.path.join(cfgdir, inc))
            azi = info['azifile'][ni]
            azi = '' if azi.upper() == 'NULL' else (
                azi if os.path.isabs(azi) else os.path.join(cfgdir, azi))
            outname = info['outname'][ni]
            if not os.path.isfile(unw):
                print('%s is not found. Check first.' % unw)
                return
            if info['alg'].upper() == 'UNIFORM':
                uniform2okinv(unw, inc, azi, sdir, outname, zone, info, declared or None)
            else:
                quad2okinv(unw, inc, azi, sdir, qtblocksize, qtmaxblocksize,
                             qtminvar, qtmaxvar, qtfrac, outname, zone,
                             info, declared or None)
            log.phase('sampled %s' % os.path.basename(unw))
    elif info['alg'].upper() == 'RBASED':
        # RBASED: resolution-based sampling driven by a uniform model
        # (ps_dsm.m else branch -> sim_rbfunc.m -> sim_rquads.m)
        psoksar = rmspace(info['psoksar'])
        if not psoksar or psoksar.upper() == 'NULL':
            raise SystemExit('pdsm: RBASED needs a uniform model (.oksar '
                             'or .simp) in the "Uniform model '
                             'parameters" cfg line, got: %s'
                             % info['psoksar'])
        if not os.path.isabs(psoksar):
            psoksar = os.path.join(cfgdir, psoksar)
        if not os.path.isfile(psoksar):
            raise SystemExit('pdsm: fault model not found: %s' % psoksar)
        fpara, _ = openfault(psoksar)
        nf = fpara.shape[0]
        threshold = _parse_fault_vec(info['threshold'], nf)
        lamd = _parse_fault_vec(info['smp'], nf)
        subx = _parse_fault_vec(info['subx'], nf)
        suby = _parse_fault_vec(info['suby'], nf)
        flen = _parse_fault_vec(info['flen'], nf)
        fwid = _parse_fault_vec(info['fwid'], nf)
        for name, vec in (('threshold', threshold), ('lamd', lamd),
                          ('subx', subx), ('suby', suby),
                          ('flen', flen), ('fwid', fwid)):
            if vec.size == 0:
                raise SystemExit('pdsm: RBASED cfg line "%s" is empty' % name)
        # extend every fault up to the surface as a 10 x 10 km rectangle
        # (sim_fpara2rand_UP with wid = len = 10, as in ps_dsm.m)
        fpara = fpara2rand_up(fpara, 10., 10.)
        print('pdsm: RBASED with %d fault(s) from %s' % (nf, psoksar))
        for ni in range(info['numf']):
            unw = info['unwfile'][ni]
            unw = unw if os.path.isabs(unw) else os.path.join(cfgdir, unw)
            inc = info['incfile'][ni]
            inc = '' if inc.upper() == 'NULL' else (
                inc if os.path.isabs(inc) else os.path.join(cfgdir, inc))
            azi = info['azifile'][ni]
            azi = '' if azi.upper() == 'NULL' else (
                azi if os.path.isabs(azi) else os.path.join(cfgdir, azi))
            outname = info['outname'][ni]
            if not os.path.isfile(unw):
                print('%s is not found. Check first.' % unw)
                return
            rbfunc(fpara, unw, inc, azi, outname, sdir,
                   qtmaxblocksize, qtblocksize, threshold[0], lamd, subx,
                   suby, zone, flen, fwid, info, declared or None)
            log.phase('sampled %s (RBASED)' % os.path.basename(unw))
        log.info('RBASED model: %d fault(s) from %s' % (nf, psoksar))
    else:
        raise ValueError('Unknown sampling algorithm: '+info['alg'])
    log.close()


HELP_TEXT = """\
pdsm.py - downsample InSAR interferograms (PSOKINV Python port of ps_dsm.m)
          Supports ROI_PAC and NetCDF (.grd) inputs, left/right looking
          geometries; UNIFORM native pixel stride, QUAD adaptive block
          averages, and model-resolution-based RBASED sampling.

usage:
  python pdsm.py <dsmcfg>

arguments:
  dsmcfg   downsampling config file listing the interferogram, incidence
           and azimuth files, sampling mode and output names. See
           examples/py_version/lutan_insars_dsm.cfg for a working
           template (the MATLAB equivalent template generator is
           sim_dsmcfg.m).

examples:
  python pdsm.py lutan_insars_dsm.cfg
"""

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print(HELP_TEXT)
        return
    pdsm(sys.argv[1])


if __name__ == '__main__':
    main()
