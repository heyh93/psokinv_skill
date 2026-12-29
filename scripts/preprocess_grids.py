"""Detect deformation, then restart detrending with a shared exclusion box."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess

import numpy as np
import xarray as xr
from pyproj import Transformer

from workflow_options import geographic_box


WIDE_HALF_WIDTH_DEG = 0.5
DETECTION_HALF_WIDTH_DEG = 0.25


def event_location(case):
    explicit = case.get('event_location')
    if explicit:
        return explicit['longitude_deg'], explicit['latitude_deg']
    geometry = case['uniform']['geometry']
    zone = case['utm_zone']
    epsg = (32600 if zone.endswith('N') else 32700) + int(zone[:-1])
    return Transformer.from_crs(epsg, 4326, always_xy=True).transform(
        1000 * geometry['x'][0], 1000 * geometry['y'][0])


def epicentral_box(center, longitude_half_width, latitude_half_width):
    lon, lat = center
    return geographic_box((lon-longitude_half_width, lat-latitude_half_width,
                           lon+longitude_half_width, lat+latitude_half_width))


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


def box_indices(x, y, bounds):
    west, south, east, north = bounds
    lon = (x + 180) % 360 - 180
    tol = 1e-9
    rows = np.flatnonzero((y >= south-tol) & (y <= north+tol))
    cols = np.flatnonzero((lon >= west-tol) & (lon <= east+tol))
    if np.any(np.diff(cols) != 1):
        raise ValueError('Window spans a longitude seam. Use a continuous longitude grid for this event.')
    return rows, cols


def box_mask(x, y, bounds):
    rows, cols = box_indices(x, y, bounds)
    mask = np.zeros((len(y), len(x)), dtype=bool)
    mask[np.ix_(rows, cols)] = True
    return mask


def residual_metrics(values, mask):
    z = values[mask].astype(np.float64)
    return dict(rms_rad=float(np.sqrt(np.mean(z**2))), std_rad=float(np.std(z)),
                mean_rad=float(np.mean(z)))


def correct_phase(work, x, y, values, registration, fit_bounds, exclude_bounds):
    valid = np.isfinite(values)
    fit_rows, fit_cols = box_indices(x, y, fit_bounds)
    if min(len(fit_rows), len(fit_cols)) < 3:
        raise ValueError(f'{work.parent.name}/{work.name}: insufficient coverage within the fitting window')
    background = valid & box_mask(x, y, fit_bounds) & ~box_mask(x, y, exclude_bounds)
    if np.count_nonzero(background) < 100:
        raise ValueError(f'{work.parent.name}/{work.name}: need at least 100 valid pixels inside the '
                         f'fitting window {fit_bounds} and outside the exclusion box {exclude_bounds}')
    work.mkdir(parents=True, exist_ok=True)
    xi = np.argsort(x)
    yi = np.argsort(y)
    order = np.ix_(yi, xi)
    write_grid(work/'weights.grd', x[xi], y[yi], background[order].astype(np.float32), registration, '1')
    # GMT rewrites the supplied weights during robust fitting. Mask the fitting
    # copy of the phase as well so zero-weight pixels cannot reenter the fit.
    shutil.copyfile(work/'weights.grd', work/'robust_weights.grd')
    fit_values = np.where(background, values, np.nan)
    write_grid(work/'fit_input.grd', x[xi], y[yi], fit_values[order], registration, 'radian')
    command = ['gmt', 'grdtrend', 'fit_input.grd', '-N6r', '-Wrobust_weights.grd', '-Ttrend.grd', '-Vi']
    with (work/'gmt.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, cwd=work, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'GMT failed. See {work / "gmt.log"}')
    corrected = values - native_values(x, y, read_grid(work/'trend.grd'))
    if not np.array_equal(np.isfinite(corrected), valid):
        raise ValueError(f'{work.parent.name}/{work.name}: corrected phase has a different valid-pixel mask')
    write_grid(work/'corrected.grd', x, y, corrected, registration, 'radian')
    before = residual_metrics(values, background)
    after = residual_metrics(corrected, background)
    details = dict(command=command, weights_grid=str(work/'weights.grd'), fit_bounds_wsen=fit_bounds,
                   fit_grid_bounds_wsen=[x[fit_cols].min(), y[fit_rows].min(),
                                         x[fit_cols].max(), y[fit_rows].max()],
                   exclusion_bounds_wsen=exclude_bounds,
                   background_points=int(background.sum()),
                   background_before=before, background_after=after,
                   background_rms_rad_before=before['rms_rad'],
                   background_rms_rad_after=after['rms_rad'])
    return corrected, details


def read_track(source, track, config):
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
    coherence_path = source/f'{track}.cor.grd'
    if coherence_path.is_file():
        coherence = native_values(x, y, read_grid(coherence_path))
        valid &= np.isfinite(coherence) & (coherence >= config.get('detection', {}).get('coherence_min', 0.3))
    return x, y, values, registration, geometry, valid


def detection_longwave_pass(root, name, wide, initial_box, config):
    x, y, phase, registration, _, valid = read_track(root/'input', name, config)
    work = root/'preprocessing/detection_pass'/name
    rows, cols = box_indices(x, y, wide)
    if min(len(rows), len(cols)) < 3:
        raise ValueError(f'{name}: insufficient coverage within the detection fitting window {wide}')
    selection = np.ix_(rows, cols)
    phase = np.where(valid[selection], phase[selection], np.nan)
    _, details = correct_phase(work, x[cols], y[rows], phase, registration, wide, initial_box)
    print(f'{name}: long-wavelength correction for detection complete', flush=True)
    return dict(details, input_phase=f'input/{name}.phs.grd',
                corrected_phase=str((work/'corrected.grd').relative_to(root)))


def preprocess_track(root, track, bounds, crop, config, wide, sampling_bounds, detection_pass):
    source = root/'input'
    x, y, values, registration, geometry, valid = read_track(source, track, config)
    input_bounds = [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
    input_shape = [len(y), len(x)]
    passes = []
    comparison = None
    if detection_pass is not None:
        # Evaluate the fitted trends over the sampling and requested output windows.
        windows = [wide, sampling_bounds]
        if crop is not None:
            windows.append(crop)
        west, south, east, north = zip(*windows)
        coverage = [min(west), min(south), max(east), max(north)]
        wide_rows, wide_cols = box_indices(x, y, coverage)
        wide_selection = np.ix_(wide_rows, wide_cols)
        x, y = x[wide_cols], y[wide_rows]
        valid = valid[wide_selection]
        observed = np.where(valid, values[wide_selection], np.nan)
        geometry = {name: grid[wide_selection] for name, grid in geometry.items()}
        work = root/'preprocessing/pass1'/track
        values_first, first_pass = correct_phase(work, x, y, observed, registration, wide, bounds)
        first_pass.update(pass_number=1, input_phase=f'input/{track}.phs.grd',
                          corrected_phase=str((work/'corrected.grd').relative_to(root)))
        print(f'{track}: first long-wavelength correction with shared exclusion complete', flush=True)
        work = root/'preprocessing/pass2'/track
        values, second_pass = correct_phase(work, x, y, values_first, registration, sampling_bounds, bounds)
        second_pass.update(pass_number=2, input_phase=first_pass['corrected_phase'],
                           corrected_phase=str((work/'corrected.grd').relative_to(root)))
        passes = [first_pass, second_pass]
        local_mask = box_mask(x, y, sampling_bounds)
        background = valid & ~box_mask(x, y, bounds)
        comparison = dict(bounds_wsen=sampling_bounds, exclusion_bounds_wsen=bounds,
                          pixels=second_pass['background_points'],
                          raw=residual_metrics(observed, background & local_mask),
                          pass1=second_pass['background_before'], pass2=second_pass['background_after'])
        outside = background & ~local_mask & box_mask(x, y, wide)
        if outside.any():
            comparison['outside_second_fit_window'] = dict(
                pixels=int(outside.sum()), pass1=residual_metrics(values_first, outside),
                pass2=residual_metrics(values, outside))
    else:
        values = np.where(valid, values, np.nan)

    actual = [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
    rows, cols = np.arange(len(y)), np.arange(len(x))
    if crop is not None:
        rows, cols = box_indices(x, y, crop)
    if min(len(rows), len(cols)) < 3 or not valid[np.ix_(rows, cols)].any():
        raise ValueError(f'{track} has insufficient valid pixels inside the crop. Check the center and input coverage.')
    cx, cy = x[cols], y[rows]
    vcm_rows, vcm_cols = box_indices(x, y, sampling_bounds)
    if min(len(vcm_rows), len(vcm_cols)) < 3:
        raise ValueError(f'{track}: insufficient coverage inside the VCM sampling box {sampling_bounds}')
    covariance_phase = root/'data'/f'{track}.phs.grd'
    if not (np.array_equal(rows, vcm_rows) and np.array_equal(cols, vcm_cols)):
        covariance_phase = root/'preprocessing/vcm'/f'{track}.phs.grd'
        covariance_phase.parent.mkdir(parents=True, exist_ok=True)
        write_grid(covariance_phase, x[vcm_cols], y[vcm_rows], values[np.ix_(vcm_rows, vcm_cols)],
                   registration, 'radian')
    arrays = dict(phs=values, **geometry)
    for suffix, grid in arrays.items():
        target = root/'data'/f'{track}.{suffix}.grd'
        write_grid(target, cx, cy, grid[np.ix_(rows, cols)], registration,
                   'radian' if suffix == 'phs' else 'degree')
        write_header(source/f'{track}.{suffix}.rsc', target.with_suffix('.rsc'), cx, cy)
    print(f'{track}: preprocessing complete, {len(cx)} × {len(cy)} pixels', flush=True)
    return dict(track=track, input_bounds=input_bounds, processing_bounds=actual,
                output_bounds=[float(cx.min()), float(cy.min()), float(cx.max()), float(cy.max())],
                input_shape=input_shape, processing_shape=[len(y), len(x)], output_shape=[len(cy), len(cx)],
                cropped=[len(cy), len(cx)] != input_shape,
                covariance_phase=str(covariance_phase.relative_to(root)),
                detection_pass=detection_pass,
                shared_background_comparison=comparison,
                longwave_passes=passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    case = json.loads((root/'case.json').read_text(encoding='utf-8'))
    config = case['preprocessing']
    longwave = config['mode'] == 'longwave'
    if longwave and not shutil.which('gmt'):
        raise RuntimeError('Long-wavelength correction requires GMT on PATH')
    from deformation_preprocess import WINDOW_PADDING_KM, detect_input
    names = [track['name'] for track in case['tracks']]
    center = event_location(case) if longwave else None
    wide = epicentral_box(center, WIDE_HALF_WIDTH_DEG, WIDE_HALF_WIDTH_DEG) if longwave else None
    initial = epicentral_box(center, DETECTION_HALF_WIDTH_DEG, DETECTION_HALF_WIDTH_DEG) if longwave else None
    detection_passes = {name: detection_longwave_pass(root, name, wide, initial, config)
                        for name in names} if longwave else {}
    phase_sources = {name: detection_passes.get(name, {}).get('corrected_phase', f'input/{name}.phs.grd')
                     for name in names}
    mask, crop, detection = detect_input(root, case, phase_sources, initial)
    sampling_bounds = detection['expanded_bounds_wsen']
    manifest = dict(mode=config['mode'], passes=2 if longwave else 0,
                    trend='GMT N6r' if longwave else None,
                    processing_bounds=wide,
                    initial_exclusion_bounds=initial,
                    first_fit_half_width_deg=WIDE_HALF_WIDTH_DEG if longwave else None,
                    window_padding_km=WINDOW_PADDING_KM,
                    second_fit_bounds=sampling_bounds if longwave else None,
                    deformation_bounds=mask, cut=config.get('cut', 'auto'),
                    covariance_sampling_bounds=sampling_bounds,
                    covariance_exclusion_bounds=mask,
                    exclusion_source=detection['exclusion_source'])
    tracks = [preprocess_track(root, name, mask, crop, config, wide, sampling_bounds, detection_passes.get(name))
              for name in names]
    manifest.update(crop_bounds=crop, tracks=tracks)
    folder = root/'preprocessing'
    folder.mkdir(exist_ok=True)
    (folder/'manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
