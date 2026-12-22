"""Draw original LOS fits with a single GMT fault front and orbit directions."""
from pathlib import Path
import json
import os
import shutil
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset
from pyproj import Transformer


def fault_front(faults, zone):
    """Return the top-edge projection directed along the model strike."""
    strike = np.deg2rad(faults[0, 2])
    along = np.array([np.sin(strike), np.cos(strike)])
    across = np.array([np.cos(strike), -np.sin(strike)])
    positions = faults[:, :2] @ along
    top = float(np.min(faults[:, :2] @ across))
    ends = [float(np.min(positions-faults[:, 6]/2)),
            float(np.max(positions+faults[:, 6]/2))]
    coordinates = np.array([p*along+top*across for p in ends])
    epsg = (32600 if zone.endswith('N') else 32700)+int(zone[:-1])
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(
        *(coordinates.T*1000))
    return np.column_stack([lon, lat])


def fault_style(faults):
    """Classify the area-weighted slip vector, using 45-degree sector boundaries."""
    area = faults[:, 5]*faults[:, 6]
    ss = float(area @ faults[:, 7])
    ds = float(area @ faults[:, 8])
    rake = float(np.rad2deg(np.arctan2(ds, ss)))
    if np.hypot(ss, ds) < 1e-12:
        return dict(type='undetermined', rake_deg=None, sf=None)
    if abs(ds) >= abs(ss):
        kind, symbol = ('reverse', '+t+r') if ds >= 0 else ('normal', '+f+r')
        sf = '-Sf0.2i/0.05i'+symbol
    else:
        kind, symbol = ('sinistral', '+S+l') if ss >= 0 else ('dextral', '+S+r')
        sf = '-Sf0.4i/0.2i'+symbol
    return dict(type=kind, rake_deg=rake, sf=sf)


def read_grid(path):
    with Dataset(path) as dataset:
        var = dataset['z']
        values = np.ma.asarray(var[:], dtype=float).filled(np.nan)
        x = np.array(dataset[var.dimensions[1]][:])
        y = np.array(dataset[var.dimensions[0]][:])
    return x, y, values


def write_grid(path, x, y, values):
    with Dataset(path, 'w', format='NETCDF4_CLASSIC') as dataset:
        dataset.createDimension('lat', len(y))
        dataset.createDimension('lon', len(x))
        dataset.createVariable('lon', 'f8', ('lon',))[:] = x
        dataset.createVariable('lat', 'f8', ('lat',))[:] = y
        dataset.createVariable('z', 'f4', ('lat', 'lon'), fill_value=np.nan)[:] = values


def draw_fits(root, case, models):
    if not shutil.which('gmt'):
        raise RuntimeError('GMT is required to draw fault fronts with -Sf')
    work = root/'analysis/gmt_fit'
    work.mkdir(parents=True, exist_ok=True)
    metadata = {'single_line': 'model top-edge projection directed along strike',
                'classification': 'dominant area-weighted strike/dip slip, 45-degree sectors',
                'symbol_side': 'normal and reverse fronts use the right-hand dip side',
                'models': {}, 'tracks': {}}
    for name, faults in models.items():
        style = fault_style(faults)
        trace = fault_front(faults, case['utm_zone'])
        metadata['models'][name] = dict(style, endpoints_lonlat=trace.tolist())
        row_images = []
        for track in case['tracks']:
            track_name = track['name']
            directory = work/name/track_name
            directory.mkdir(parents=True, exist_ok=True)
            commands = []
            environment = dict(os.environ, GMT_SESSION_NAME=f'psokinv_{os.getpid()}_{name}_{track_name}')

            def gmt(*args, data=None):
                command = ['gmt', *map(str, args)]
                commands.append(command)
                with (directory/'gmt.log').open('a', encoding='utf-8') as log:
                    result = subprocess.run(command, cwd=directory, env=environment,
                                            input=data, text=True, stdout=log, stderr=log)
                if result.returncode:
                    raise RuntimeError(f'GMT map failed. See {directory / "gmt.log"}')

            x, y, phase = read_grid(root/'data'/f'{track_name}.phs.grd')
            _, _, simulation = read_grid(root/'forward'/name/f'{track_name}_SIM.grd')
            _, _, azimuth = read_grid(root/'data'/f'{track_name}.azi.grd')
            valid = np.isfinite(phase)
            angles = azimuth[valid & np.isfinite(azimuth)]
            if not len(angles):
                raise ValueError(f'Missing flight heading for {track_name}')
            mean = np.mean(np.exp(1j*np.deg2rad(angles)))
            if abs(mean) < .5:
                raise ValueError(f'Flight headings vary excessively for {track_name}')
            heading = float(np.rad2deg(np.angle(mean)))
            look = heading+(90 if case['looking_direction']=='right' else -90)
            metadata['tracks'][track_name] = dict(flight_heading_deg=heading,
                ground_look_azimuth_deg=look % 360, heading_source=f'data/{track_name}.azi.grd')
            conversion = -case['wavelength_m']/(4*np.pi)*100
            observed, predicted = phase*conversion, simulation*conversion
            limit = max(1, float(np.ceil(np.percentile(np.abs(observed[valid]), 99)*2)/2))
            for filename, field in zip(('observed', 'predicted', 'residual'),
                                        (observed, predicted, observed-predicted)):
                # Sort the display grids to GMT's geographic convention.
                ix, iy = np.argsort(x), np.argsort(y)
                values = np.where(valid, field, np.nan)
                write_grid(directory/f'{filename}.grd', x[ix], y[iy], values[np.ix_(iy, ix)])
            np.savetxt(directory/'fault.txt', trace, fmt='%.10f')
            west, east, south, north = x.min(), x.max(), y.min(), y.max()
            region = f'-R{west}/{east}/{south}/{north}'
            lat_center = (north+south)/2
            horizontal_km = (east-west)*111.32*np.cos(np.deg2rad(lat_center))
            scale_km = next((n for n in (100,50,20,10,5,2,1,.5,.2,.1)
                             if n <= horizontal_km*.23), .1)
            # Direction angles for GMT -Sv are counterclockwise from map east.
            arrow_x = west+.91*(east-west)
            arrow_y = south+(.21 if np.cos(np.deg2rad(heading)) < 0 else .13)*(north-south)
            gmt('begin', 'fit', 'png', 'E180')
            gmt('set', 'FONT_ANNOT_PRIMARY', '7p', 'MAP_FRAME_TYPE', 'plain',
                'MAP_FRAME_PEN', '.7p', 'MAP_TICK_LENGTH_PRIMARY', '2p',
                'FONT_LABEL', '7p', 'FORMAT_GEO_MAP', 'ddd:mmF')
            # -D assigns the endpoint colors to values outside the CPT range.
            # NaN observations retain their mask; they are not saturated values.
            gmt('makecpt', '-Cjet', f'-T{-limit}/{limit}/0.05', '-D')
            for index, (filename, label) in enumerate(zip(('observed','predicted','residual'),
                                                         ('a','b','c'))):
                frame = '-BWSen' if index == 0 else ('-BwSEn' if index == 2 else '-BwSen')
                args = ['grdimage', filename+'.grd', region, '-JM6c', '-C', '-Q',
                        '-Bxa', '-Bya', frame, '-nn']
                if index:
                    args.append('-X6.8c')
                gmt(*args)
                fault_args = ['plot', 'fault.txt', '-W1p,firebrick', '-Gfirebrick']
                if style['sf']:
                    fault_args.append(style['sf'])
                gmt(*fault_args)
                gmt('text', '-F+f10p,Helvetica,white+jTL', '-Gblack', '-C1p',
                    data=f'{west+.015*(east-west)} {north-.015*(north-south)} ({label})\n')
                gmt('basemap', f'-LjBL+c{lat_center}+w{scale_km}k+o0.35c/1.25c',
                    '--FONT_ANNOT_PRIMARY=6p', '--FONT_LABEL=6p')
                gmt('colorbar', '-C', '-DjBL+w2.1c/0.13c+h+ml+o0.25c/0.5c',
                    f'-Bxa{limit:g}+lLOS (cm)', '--FONT_ANNOT_PRIMARY=14p', '--FONT_LABEL=14p')
                # A long black vector follows flight. The short red vector is the ground look direction.
                gmt('plot', '-Sv0.09i+e', '-W.9p,black', '-Gblack',
                    data=f'{arrow_x} {arrow_y} {90-heading} 0.85c\n')
                gmt('plot', '-Sv0.065i+e', '-W.8p,firebrick', '-Gfirebrick',
                    data=f'{arrow_x} {arrow_y} {90-look} 0.42c\n')
            gmt('end')
            (directory/'commands.json').write_text(json.dumps(commands, indent=2)+'\n', encoding='utf-8')
            row_images.append(plt.imread(directory/'fit.png'))
        heights = [image.shape[0]/image.shape[1] for image in row_images]
        figure, axes = plt.subplots(len(row_images), 1, figsize=(14, 14*sum(heights)+.5),
                                    gridspec_kw={'height_ratios': heights}, squeeze=False)
        for axis, image, track in zip(axes[:,0], row_images, case['tracks']):
            axis.imshow(image)
            axis.set_axis_off()
            axis.set_title(f'{track["name"]} · {name} · {metadata["models"][name]["type"]}    '
                           '(a) Observation    (b) LOS simulation    (c) Residual', fontsize=10)
        figure.subplots_adjust(left=.01, right=.99, bottom=.01, top=.97, hspace=.12)
        figure.savefig(root/'analysis'/f'{name}_fit.png', dpi=180, bbox_inches='tight')
        plt.close(figure)
    (root/'analysis/fault_map_symbols.json').write_text(
        json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
