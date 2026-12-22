"""Apply one masked GMT long-wave correction and crop aligned InSAR grids."""
from pathlib import Path
import argparse
import json
import math
import shutil
import subprocess

import numpy as np
import xarray as xr
from pyproj import CRS, Geod, Transformer

CUT_HALF_WIDTH_KM = 25


def event_location(case):
    explicit = case.get('event_location')
    if explicit:
        return explicit['longitude_deg'], explicit['latitude_deg']
    geometry = case['uniform']['geometry']
    zone = case['utm_zone']
    epsg = (32600 if zone.endswith('N') else 32700) + int(zone[:-1])
    return Transformer.from_crs(epsg, 4326, always_xy=True).transform(
        1000 * geometry['x'][0], 1000 * geometry['y'][0])


def rectangles(case, config):
    lon, lat = event_location(case)
    geometry = case['uniform']['geometry']
    radius = config.get('mask_radius_km', max(12, math.hypot(
        geometry['length'][0] / 2,
        geometry['width'][0] * math.cos(math.radians(geometry['dip'][0])))) + 5)
    pad = config.get('crop_padding_km', 15)
    local = CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m')
    transform = Transformer.from_crs(local, 4326, always_xy=True)

    def bounds(half_size):
        distance = half_size * 1000
        return transform.transform_bounds(-distance, -distance, distance, distance, densify_pts=21)

    mask = config.get('deformation_bounds', bounds(radius))
    west, south, east, north = mask
    dx = pad / (111.32 * max(math.cos(math.radians(lat)), 0.01))
    dy = pad / 110.57
    crop = config.get('crop_bounds', [west-dx, south-dy, east+dx, north+dy])
    return list(mask), list(crop)


def epicenter_crop(lon, lat):
    """Bounds of the native lon/lat window, 25 km along each cardinal axis."""
    geod = Geod(ellps='WGS84')
    distance = CUT_HALF_WIDTH_KM * 1000
    west = geod.fwd(lon, lat, -90, distance)[0]
    east = geod.fwd(lon, lat, 90, distance)[0]
    south = geod.fwd(lon, lat, 180, distance)[1]
    north = geod.fwd(lon, lat, 0, distance)[1]
    return [west, south, east, north]


def read_grid(path, dtype=np.float32):
    with xr.open_dataset(path) as dataset:
        grid = next(var for var in dataset.data_vars.values() if var.ndim == 2)
        y_dim, x_dim = grid.dims
        x = np.asarray(grid[x_dim].values, dtype=float)
        y = np.asarray(grid[y_dim].values, dtype=float)
        values = np.asarray(grid.values, dtype=dtype)
        registration = int(dataset.attrs.get('node_offset', grid.attrs.get('node_offset', 0)))
    for axis in (x, y):
        spacing = np.diff(axis)
        if (len(axis) < 3 or spacing[0] == 0 or
                not np.allclose(spacing, spacing[0], rtol=1e-5, atol=1e-10)):
            raise ValueError(f'Expected regular geographic coordinates in {path}')
    if registration not in (0, 1) or np.any(abs(y) > 90) or np.any(abs(x) > 360):
        raise ValueError(f'Expected geographic lon/lat grid in {path}')
    return x, y, values, registration


def write_grid(path, x, y, values, registration, units):
    dataset = xr.Dataset(
        {'z': (('lat', 'lon'), values, {'units': units})},
        coords={'lat': ('lat', y, {'units': 'degrees_north'}),
                'lon': ('lon', x, {'units': 'degrees_east'})},
        attrs={'node_offset': registration})
    dataset.to_netcdf(path, engine='netcdf4', encoding={'z': {'zlib': True}})


def native_values(target_x, target_y, grid):
    x, y, values, _ = grid
    x_idx = np.rint((target_x-x[0])/(x[1]-x[0])).astype(int)
    y_idx = np.rint((target_y-y[0])/(y[1]-y[0])).astype(int)
    if (np.any(x_idx < 0) or np.any(y_idx < 0) or np.any(x_idx >= len(x))
            or np.any(y_idx >= len(y))
            or not np.allclose(x[x_idx], target_x, rtol=0, atol=1e-8)
            or not np.allclose(y[y_idx], target_y, rtol=0, atol=1e-8)):
        raise ValueError('GMT output is not aligned to the original pixels')
    return values[np.ix_(y_idx, x_idx)]


def write_header(source, target, x, y):
    fields = dict(line.split(None, 1) for line in source.read_text(
        encoding='utf-8').splitlines() if len(line.split(None, 1)) == 2)
    fields.update(WIDTH=len(x), FILE_LENGTH=len(y), X_FIRST=x[0], Y_FIRST=y[0],
                  X_STEP=x[1]-x[0], Y_STEP=y[1]-y[0], X_MIN=x.min(),
                  X_MAX=x.max(), Y_MIN=y.min(), Y_MAX=y.max(), Z_MIN='NONE', Z_MAX='NONE')
    target.write_text(''.join(f'{key:<23}{value}\n' for key, value in fields.items()),
                      encoding='utf-8')


def correct_phase(root, track, x, y, values, registration, valid, mask, script):
    values = np.where(valid, values, np.nan)
    west, south, east, north = mask
    inside = ((y[:, None] >= south) & (y[:, None] <= north)
              & (x[None, :] >= west) & (x[None, :] <= east))
    if not (valid & inside).any() or np.count_nonzero(valid & ~inside) < 100:
        raise ValueError(f'{track} needs valid pixels inside and enough background outside '
                         'the deformation mask. Set preprocessing.deformation_bounds to the case footprint.')
    work = root / 'preprocessing' / track
    work.mkdir(parents=True, exist_ok=True)
    xi = np.argsort(x)
    yi = np.argsort(y)
    write_grid(work/'input.grd', x[xi], y[yi], values[np.ix_(yi, xi)], registration, 'radian')
    # Expand outward by a tiny fraction of a pixel so GMT includes nodes on the mask boundary.
    epsilon = min(abs(x[1]-x[0]), abs(y[1]-y[0])) * 1e-3
    region = f'{west-epsilon:.14g}/{east+epsilon:.14g}/{south-epsilon:.14g}/{north+epsilon:.14g}'
    command = ['bash', str(script), '-i', 'input.grd', '-R', region,
               '-N', '6', '-o', 'corrected.grd', '-t', 'trend.grd']
    with (work/'gmt.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'GMT failed for {track}. See {work / "gmt.log"}')
    corrected = native_values(x, y, read_grid(work/'corrected.grd'))
    if not np.array_equal(np.isfinite(corrected), valid):
        raise ValueError(f'{track} corrected phase has a different valid-pixel mask')
    background = valid & ~inside
    details = dict(command=command, background_points=int(background.sum()),
                   background_rms_rad_before=float(np.sqrt(np.mean(values[background]**2))),
                   background_rms_rad_after=float(np.sqrt(np.mean(corrected[background]**2))))
    return corrected, details, inside


def preprocess_track(root, track, mask, crop, config, script):
    source = root / 'input'
    longwave = config['mode'] == 'longwave'
    dtype = np.float32 if longwave else None
    x, y, values, registration = read_grid(source / f'{track}.phs.grd', dtype)
    geometry = {}
    for suffix in ('inc', 'azi'):
        gx, gy, grid, greg = read_grid(source / f'{track}.{suffix}.grd', dtype)
        if not (np.array_equal(gx, x) and np.array_equal(gy, y) and greg == registration):
            raise ValueError(f'{track} phase and {suffix} grids must align')
        geometry[suffix] = grid
    valid = np.isfinite(values) & np.isfinite(geometry['inc']) & np.isfinite(geometry['azi'])
    details = {}
    if longwave:
        values, details, inside = correct_phase(root, track, x, y, values, registration, valid, mask, script)

    actual = [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
    rows, cols = np.arange(len(y)), np.arange(len(x))
    if config.get('cut') == 'y':
        west, south, east, north = crop
        x_lon = (x + 180) % 360 - 180
        in_lon = ((x_lon >= west) & (x_lon <= east) if west <= east
                  else (x_lon >= west) | (x_lon <= east))
        rows = np.flatnonzero((y >= south) & (y <= north))
        cols = np.flatnonzero(in_lon)
    elif longwave and 'cut' not in config and config.get('auto_crop', True):
        wider = (actual[2]-actual[0] > 1.25*(crop[2]-crop[0])
                 or actual[3]-actual[1] > 1.25*(crop[3]-crop[1]))
        if wider or 'crop_bounds' in config:
            rows = np.flatnonzero((y >= crop[1]) & (y <= crop[3]))
            cols = np.flatnonzero((x >= crop[0]) & (x <= crop[2]))
        if not (valid & inside)[np.ix_(rows, cols)].any():
            raise ValueError(f'{track} crop does not retain the deformation pixels')
    if min(len(rows), len(cols)) < 3 or not valid[np.ix_(rows, cols)].any():
        raise ValueError(f'{track} has insufficient valid pixels inside the crop. Check the center and input coverage.')
    if np.any(np.diff(cols) != 1):
        raise ValueError(f'{track} crop spans a longitude seam. Use a continuous longitude grid for this event.')
    cx, cy = x[cols], y[rows]
    arrays = dict(phs=values, **geometry)
    for suffix, grid in arrays.items():
        target = root/'data'/f'{track}.{suffix}.grd'
        write_grid(target, cx, cy, grid[np.ix_(rows, cols)], registration,
                   'radian' if suffix == 'phs' else 'degree')
        write_header(source/f'{track}.{suffix}.rsc', target.with_suffix('.rsc'), cx, cy)
    print(f'{track}: preprocessing complete, {len(cx)} × {len(cy)} pixels', flush=True)
    return dict(track=track, input_bounds=actual,
                output_bounds=[float(cx.min()), float(cy.min()), float(cx.max()), float(cy.max())],
                cropped=len(rows) != len(y) or len(cols) != len(x),
                **details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    case = json.loads((root/'case.json').read_text(encoding='utf-8'))
    config = case['preprocessing']
    longwave = config['mode'] == 'longwave'
    if longwave and (not shutil.which('gmt') or not shutil.which('bash')):
        raise RuntimeError('One-pass preprocessing requires GMT and Bash on PATH')
    mask, crop = rectangles(case, config) if longwave else (None, None)
    cut = config.get('cut')
    manifest = dict(mode=config['mode'], passes=int(longwave), trend='GMT N6r' if longwave else None,
                    deformation_bounds=mask)
    if cut == 'y':
        center = event_location(case)
        crop = epicenter_crop(*center)
        manifest.update(cut=cut, crop_half_width_km=CUT_HALF_WIDTH_KM,
                        crop_center_lon_lat=center,
                        crop_center_source='event_location' if 'event_location' in case else 'initial fault location')
    elif cut == 'n':
        crop = None
        manifest['cut'] = cut
    script = Path(__file__).resolve().with_name('gmt_detrend_v2.sh')
    tracks = [preprocess_track(root, track['name'], mask, crop, config, script)
              for track in case['tracks']]
    manifest.update(crop_bounds=crop, tracks=tracks)
    folder = root/'preprocessing'
    folder.mkdir(exist_ok=True)
    (folder/'manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
