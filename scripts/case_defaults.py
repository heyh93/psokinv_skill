"""Propose starting models and explicit search constraints for a new case."""
import math
from pathlib import Path

from case_metadata import geographic_extent, read_header, rsc_for, utm_zone

DEFAULT_GEOMETRY = {
    'strike': (180, 0, 360),
    'dip': (49, 1, 89.9),
    'top_depth': (8, 0.01, 15),
    'width': (10, 0.1, 25),
    'length': (10, 0.1, 25),
}

def search_footprint(footprints):
    if footprints and all(footprints):
        west, south = max(f[0] for f in footprints), max(f[1] for f in footprints)
        east, north = min(f[2] for f in footprints), min(f[3] for f in footprints)
        if west < east and south < north:
            return (west, south, east, north), 'common phase RSC footprint'
        return (min(f[0] for f in footprints), min(f[1] for f in footprints),
                max(f[2] for f in footprints), max(f[3] for f in footprints)), 'combined phase RSC footprint'
    return None, None


def resolve_geometry(case, *, footprints=None):
    """Fill omitted search bounds before preprocessing and configuration generation."""
    from psokinv_workflow import GEOMETRY

    uniform = case['uniform']
    if uniform.get('geometry') is None:
        uniform['geometry'] = {}
    geometry = uniform['geometry']
    if not isinstance(geometry, dict):
        raise ValueError('uniform.geometry must be an object when supplied')
    missing = {key for key in GEOMETRY if geometry.get(key) in (None, [None, None, None])}
    if not missing:
        return

    sources = case.setdefault('parameter_sources', {})
    for key in missing & DEFAULT_GEOMETRY.keys():
        geometry[key] = list(DEFAULT_GEOMETRY[key])
        sources[f'uniform.geometry.{key}'] = 'standard single-fault search preset'
    if not missing & {'x', 'y'}:
        return

    initializing = footprints is not None
    if footprints is None:
        root = Path(case['data_root'])
        footprints = [geographic_extent(read_header(rsc_for(root/track['phase'])))
                      for track in case['tracks']]
    extent, source = search_footprint(footprints if len(footprints) == len(case['tracks']) else [])
    location = case.get('event_location')
    if extent:
        west, south, east, north = extent
        lon, lat = (west + east) / 2, (south + north) / 2
    elif location:
        lon, lat = location['longitude_deg'], location['latitude_deg']
        source = 'event_location fallback (±25 km)'
    elif initializing:
        return
    else:
        raise ValueError('Cannot derive x/y from phase grids. Supply geographic RSC bounds, event_location or explicit x/y.')
    if not (-180 <= lon <= 180 and -80 <= lat <= 84):
        raise ValueError('The geometry search center is outside the supported geographic UTM range.')
    zone = case.get('utm_zone') or utm_zone(lon, lat)
    if case.get('utm_zone') is None:
        case['utm_zone'] = zone
        sources['utm_zone'] = f'UTM zone of the center of {source}'
    hemisphere, number = zone[-1:], zone[:-1]
    if hemisphere not in ('N', 'S') or not number.isdigit() or not 1 <= int(number) <= 60:
        raise ValueError('utm_zone must be a hemisphere zone such as 38N')

    from pyproj import Transformer

    epsg = (32600 if hemisphere == 'N' else 32700) + int(number)
    transform = Transformer.from_crs(4326, epsg, always_xy=True)
    x, y = transform.transform(lon, lat, errcheck=True)
    bounds = (transform.transform_bounds(*extent, errcheck=True) if extent else
              (x - 25000, y - 25000, x + 25000, y + 25000))
    for key, initial, lower, upper in (('x', x, bounds[0], bounds[2]), ('y', y, bounds[1], bounds[3])):
        if key in missing:
            geometry[key] = [round(v / 1000, 6) for v in (initial, lower, upper)]
            sources[f'uniform.geometry.{key}'] = f'{source} projected to UTM {zone}'


def populate_defaults(case, case_folder, catalog_folder, footprints, args, warnings):
    from catalog_results import catalog_match

    explicit = tuple(args.event_location) if args.event_location is not None else None
    sources = case['parameter_sources'] = {}
    if explicit is not None:
        case['event_location'] = dict(longitude_deg=explicit[0], latitude_deg=explicit[1])
        sources['event_location'] = '--event-location'

    matches = {}
    for catalog in ('gcmt', 'usgs'):
        settings = case['catalogs'].copy()
        local_dir = case_folder/catalog
        if local_dir.is_dir():
            settings[f'{catalog}_dir'] = str(local_dir)
        match = catalog_match(catalog_folder.parent, catalog, case, settings, footprints=footprints)
        warnings.extend(f'{catalog.upper()}: {error}' for error in match['errors'])
        if match['status'] != 'matched':
            candidates = ', '.join(match['candidate_event_ids'])
            warnings.append(f'{catalog.upper()} catalog: {match["status"]}' + (f' ({candidates})' if candidates else ''))
            continue
        record, path = match['parameters'], match['source']
        case.setdefault('catalog_matches', {})[catalog] = match
        matches[catalog] = (record, path)
        if not case.get('event_location'):
            prefix = 'reference_' if catalog == 'gcmt' else ''
            case['event_location'] = {f'{axis}_deg': float(record[f'{prefix}{axis}_deg'])
                                      for axis in ('longitude', 'latitude')}
            sources['event_location'] = f'{catalog.upper()} {record["event_id"]} origin from {path}'
    if case['utm_zone'] is not None:
        sources['utm_zone'] = 'common UTM zone of the phase RSC footprints'

    mw, mw_source = args.event_mw, '--event-mw'
    for catalog, (record, path) in matches.items():
        source = f'{catalog.upper()} {record["event_id"]} in {path}'
        products = record.get('moment_tensors') or []
        product = max(products, key=lambda p: float(p.get('preferred_weight') or 0), default={})
        if mw is None:
            if catalog == 'gcmt':
                candidate = record.get('mw_gcmt_web') or record.get('mw_from_ndk_moment')
            elif str(record.get('magnitude_type', '')).lower().startswith('mw'):
                candidate = record.get('magnitude')
            else:
                candidate = product.get('magnitude') if str(product.get('magnitude_type', '')).lower().startswith('mw') else None
            if isinstance(candidate, (float, int)) and math.isfinite(candidate) and 0 < candidate <= 10:
                mw, mw_source = candidate, source

    u = case['uniform']
    case['lambda_pa'] = case['mu_pa'] = 3.2e10
    sources['lambda_pa/mu_pa'] = '32 GPa elastic half-space preset'
    u['magnitude_range'] = [round(mw - .5, 3), round(mw + .5, 3)] if mw is not None else [0, 10]
    sources['uniform.magnitude_range'] = (
        f'{mw_source}, Mw ±0.5; constraint disabled' if mw is not None
        else 'placeholder 0–10; constraint disabled')

    from workflow_options import rake_settings

    u['rake_initial_deg'], u['rake_basis_deg'] = rake_settings(args.rake_deg)
    case['rake_reference'] = dict(mode='fixed' if args.rake_deg is not None else 'gcmt',
                                  nodal_plane=args.nodal_plane)
    sources['uniform.rake_basis_deg'] = ('--rake-deg, ±60° on the −180–180° circle' if args.rake_deg is not None
                                         else 'Resolved at the pre-inversion GCMT review')
    if args.rake_deg is None and args.nodal_plane is not None:
        from preinvert_review import apply_plane_settings, plane_settings, usable_planes

        match = case.get('catalog_matches', {}).get('gcmt', {})
        review = dict(catalog=match, planes=match.get('parameters', {}).get('nodal_planes', []))
        if args.nodal_plane == 'none' or args.nodal_plane in usable_planes(review):
            apply_plane_settings(case, plane_settings(review, args.nodal_plane))

    if case['data_preparation'] is None:
        mode = case['preprocessing']['mode']
        case['data_preparation'] = (
            'Input unwrapped phase supplied for workflow long-wave correction. Prior processing and phase reference unspecified.'
            if mode == 'longwave' else
            'Input marked as prepared. Earlier corrections, masking and phase reference unspecified.')
        sources['data_preparation'] = f'generated from preprocessing.mode={mode}; verify input history'
