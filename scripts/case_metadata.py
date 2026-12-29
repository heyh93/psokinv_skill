"""Read case metadata from native grid filenames and their RSC headers."""
import math
from pathlib import Path
import re

from psokinv_workflow import rsc_for

GRID_NAME = re.compile(r'([A-Za-z0-9_-]+)\.(phs|inc|azi|cor)\.(grd|nc|cdf|nc4)', re.IGNORECASE)
GRID_TYPES = {'phase': 'phs', 'incidence': 'inc', 'azimuth': 'azi'}
LOOK_DIRECTIONS = {'R': 'right', 'RIGHT': 'right', 'L': 'left', 'LEFT': 'left'}
DEGREES = {'DEG', 'DEGREE', 'DEGREES'}


def read_header(path):
    fields = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        terms = line.split()
        if len(terms) >= 2 and not terms[0].startswith('#'):
            fields[terms[0].upper()] = terms[1]
    return fields


def geographic_extent(header):
    projection = header.get('PROJECTION', '').upper()
    if projection and projection not in {'LL', 'LATLON', 'LONLAT', 'GEOGRAPHIC'}:
        return None
    if not projection and not all(header.get(key, '').upper() in DEGREES for key in ('X_UNIT', 'Y_UNIT')):
        return None
    try:
        cols = int(float(header['WIDTH']))
        rows = int(float(header.get('FILE_LENGTH') or header['LENGTH']))
        x, y, dx, dy = (float(header[k]) for k in ('X_FIRST', 'Y_FIRST', 'X_STEP', 'Y_STEP'))
    except (KeyError, ValueError, OverflowError):
        return None
    if not all(map(math.isfinite, (x, y, dx, dy))) or min(cols, rows) < 2 or not dx or not dy:
        return None
    west, east = sorted((x, x+(cols-1)*dx))
    south, north = sorted((y, y+(rows-1)*dy))
    if -180 <= west <= east <= 180 and -80 <= south <= north <= 84:
        return west, south, east, north
    return None


def utm_zone(lon, lat):
    return f"{min(60, math.floor((lon+180)/6)+1)}{'N' if lat >= 0 else 'S'}"


def infer_case_inputs(root, requested_tracks, event_location):
    """Fill shared metadata only when the selected track headers agree."""
    files = {}
    for path in sorted(root.iterdir()) if root.is_dir() else ():
        match = GRID_NAME.fullmatch(path.name)
        if path.is_file() and match:
            name, kind, _ = match.groups()
            files.setdefault(name, {}).setdefault(kind.lower(), []).append(path)
    names = requested_tracks or sorted(files)
    if not names:
        raise ValueError(f'No track grids found in {root}. Use --track to create a template before adding data.')

    tracks, headers, warnings = [], [], []
    for name in names:
        track = {'name': name}
        phase_header = {}
        for role, kind in GRID_TYPES.items():
            options = files.get(name, {}).get(kind, [])
            default = f'{name}.{kind}.grd'
            if len(options) != 1:
                reason = 'missing' if not options else 'ambiguous: ' + ', '.join(p.name for p in options)
                warnings.append(f'{name} {role} grid {reason}; review tracks.{role}')
                track[role] = default
                continue
            path = options[0]
            track[role] = path.name
            try:
                header = read_header(rsc_for(path))
            except (OSError, UnicodeError) as exc:
                warnings.append(f'{name} {role}: {exc}')
                continue
            if role == 'phase':
                phase_header = header
                unit = header.get('UNIT')
                if unit and unit.lower() not in {'rad', 'radian', 'radians', 'none'}:
                    warnings.append(f'{name} phase UNIT={unit}; verify the input is in radians')
        coherence = files.get(name, {}).get('cor', [])
        if len(coherence) == 1:
            track['coherence'] = coherence[0].name
        tracks.append(track)
        headers.append(phase_header)

    detected = {}
    wavelengths = []
    views = []
    zones, footprints = set(), []
    for name, header in zip(names, headers):
        raw = header.get('WAVELENGTH')
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = math.nan
        # The original sampler interprets smaller header values differently.
        if math.isfinite(value) and value >= .005:
            wavelengths.append(value)
        else:
            warnings.append(f'{name}: missing or unsupported WAVELENGTH in phase RSC; verify wavelength in meters')

        directions = [LOOK_DIRECTIONS.get(header[k].upper()) for k in ('LOOKDIR', 'LOOKINGDIR') if k in header]
        if directions and None not in directions and len(set(directions)) == 1:
            views.append(directions[0])
        else:
            warnings.append(f'{name}: missing, unrecognized or conflicting LOOKDIR/LOOKINGDIR in phase RSC')

        extent = geographic_extent(header)
        if extent is not None:
            footprints.append(extent)
            west, south, east, north = extent
            zones.update(utm_zone(lon, lat) for lon in (west, east) for lat in (south, north))
        else:
            zones.add(None)

    if len(wavelengths) == len(names) and all(
            math.isclose(value, wavelengths[0], rel_tol=1e-7, abs_tol=1e-10) for value in wavelengths):
        detected['wavelength_m'] = wavelengths[0]
    elif len(wavelengths) > 1:
        warnings.append('Selected tracks must share a wavelength; verify the phase RSC headers')

    if len(views) == len(names) and len(set(views)) == 1:
        detected['looking_direction'] = views[0]
    elif len(set(views)) > 1:
        warnings.append('Selected tracks have different look directions; this workflow uses one common direction')

    if event_location is not None:
        lon, lat = event_location
        if not (-180 <= lon <= 180 and -80 <= lat <= 84):
            raise ValueError('--event-location expects longitude [-180,180] and latitude [-80,84] in degrees')
        detected['event_location'] = dict(longitude_deg=lon, latitude_deg=lat)
    if len(zones) == 1 and None not in zones:
        detected['utm_zone'] = zones.pop()
    return tracks, detected, warnings, footprints
