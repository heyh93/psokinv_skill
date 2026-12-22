"""Propose starting models and explicit search constraints for a new case."""
import math
from pathlib import Path

from case_metadata import geographic_extent, read_header, rsc_for, utm_zone


def common_footprint_center(footprints):
    if footprints and all(footprints):
        west, south = max(f[0] for f in footprints), max(f[1] for f in footprints)
        east, north = min(f[2] for f in footprints), min(f[3] for f in footprints)
        if west < east and south < north:
            return (west + east) / 2, (south + north) / 2
    return None


def resolve_geometry(case, *, initializing=False):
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

    bounds = dict(strike=(0, 360), dip=(10, 89.9), top_depth=(.2, 25),
                  width=(2, 35), length=(2, 40))
    sources = case.setdefault('parameter_sources', {})
    source = 'generic single-fault search bounds'
    if missing & {'x', 'y'} and (case.get('event_location') or not initializing):
        from pyproj import Transformer

        location = case.get('event_location')
        if location:
            lon, lat = location['longitude_deg'], location['latitude_deg']
            center = 'event_location'
        else:
            root = Path(case['data_root'])
            footprints = [geographic_extent(read_header(rsc_for(root/track['phase'])))
                          for track in case['tracks']]
            location = common_footprint_center(footprints)
            if location is None:
                raise ValueError('Cannot derive a shared phase-grid center. Supply event_location or x/y search bounds.')
            lon, lat = location
            center = 'common phase RSC footprint center'
        if not (-180 <= lon <= 180 and -80 <= lat <= 84):
            raise ValueError('The geometry search center is outside the supported geographic UTM range.')
        zone = case.get('utm_zone') or utm_zone(lon, lat)
        if case.get('utm_zone') is None:
            case['utm_zone'] = zone
            sources['utm_zone'] = f'UTM zone of {center}'
        hemisphere = zone[-1:]
        number = zone[:-1]
        if hemisphere not in ('N', 'S') or not number.isdigit() or not 1 <= int(number) <= 60:
            raise ValueError('utm_zone must be a hemisphere zone such as 38N')
        epsg = (32600 if hemisphere == 'N' else 32700) + int(number)
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat, errcheck=True)
        bounds.update(x=(x / 1000 - 25, x / 1000 + 25), y=(y / 1000 - 25, y / 1000 + 25))
        source = f'{source}; x/y within ±25 km of {center} in UTM {zone}'

    generated = [key for key in GEOMETRY if key in missing and key in bounds]
    for key in generated:
        lower, upper = bounds[key]
        geometry[key] = [round(v, 6) for v in ((lower + upper) / 2, lower, upper)]
    if generated:
        stage = 'init-case' if initializing else 'run preparation'
        sources['uniform.geometry'] = f'{source}; generated during {stage} for ' + ', '.join(generated)


def local_event(catalog, paths, time, location, footprints, warnings):
    from catalog_results import GEOD, local_records, timestamp

    errors = []
    matches = {}
    for record, path in local_records(catalog, [path for path in paths if path.exists()], errors):
        prefix = 'reference_' if catalog == 'gcmt' else ''
        try:
            origin_key = 'reference_origin_utc' if catalog == 'gcmt' else 'origin_time_utc'
            difference = abs((timestamp(record[origin_key]) - time).total_seconds())
            lon, lat = (float(record[prefix + axis + '_deg']) for axis in ('longitude', 'latitude'))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if difference > 10 or not (-180 <= lon <= 180 and -80 <= lat <= 84):
            continue
        if location and abs(GEOD.inv(*location, lon, lat)[2]) > 100_000:
            continue
        if not location and footprints and not any(
                w <= lon <= e and s <= lat <= n for w, s, e, n in footprints):
            continue
        key = record['event_id'].casefold()
        previous = matches.get(key)
        has_mechanism = record.get('nodal_planes') or record.get('moment_tensors')
        if previous is None or (has_mechanism and not (
                previous[0].get('nodal_planes') or previous[0].get('moment_tensors'))):
            matches[key] = record, path
    warnings.extend(f'{catalog.upper()} local catalog: {error}' for error in errors)
    if len(matches) > 1:
        warnings.append(f'{catalog.upper()} local event match is ambiguous: ' + ', '.join(sorted(matches)))
    return next(iter(matches.values())) if len(matches) == 1 else (None, None)


def online_gcmt_origin(time, footprints, warnings, location=None):
    from catalog_results import GEOD, online_records, timestamp

    errors = []
    matches = {}
    for record, url in online_records('gcmt', time, None, None, None, errors=errors):
        lon = record['reference_longitude_deg']
        lat = record['reference_latitude_deg']
        if not (-180 <= lon <= 180 and -80 <= lat <= 84):
            continue
        if abs((timestamp(record['reference_origin_utc']) - time).total_seconds()) > 10:
            continue
        if location and GEOD.inv(*location, lon, lat)[2] > 100_000:
            continue
        if not location and footprints and not any(
            abs(GEOD.inv(lon, lat, min(max(lon, west), east), min(max(lat, south), north))[2]) <= 100_000
            for west, south, east, north in footprints
        ):
            continue
        matches[record['event_id']] = (record, url)
    warnings.extend(f'GCMT online catalog: {error}' for error in errors)
    if len(matches) == 1:
        return next(iter(matches.values()))
    if matches:
        warnings.append('GCMT online event match is ambiguous: ' + ', '.join(sorted(matches)))
    else:
        warnings.append('No matching reference epicenter found in the online GCMT monthly catalog.')
    return None, None


def gcmt_geometry(case, record, source, mechanism, size_factor, mw_source):
    """Build broad search bounds for a selected GCMT nodal plane."""
    from pyproj import Proj

    strike, dip, _ = mechanism
    zone = case['utm_zone']
    epsg = (32600 if zone.endswith('N') else 32700) + int(zone[:-1])
    # GCMT strike is referenced to true north. The inversion uses UTM grid north.
    convergence = Proj(f'EPSG:{epsg}').get_factors(
        record['reference_longitude_deg'], record['reference_latitude_deg']).meridian_convergence
    strike = (strike - convergence) % 360
    geometry = case['uniform'].setdefault('geometry', {})
    sources = case['parameter_sources']
    geometry['strike'] = [round(v, 6) for v in (strike, strike - 30, strike + 30)]
    geometry['dip'] = [round(v, 6) for v in (dip, max(.1, dip - 20), min(89.9, dip + 20))]
    sources['uniform.geometry.strike'] = f'{source}; converted from true north to UTM grid north, ±30°'
    sources['uniform.geometry.dip'] = f'{source}; ±20°, limited to 0.1–89.9°'

    if mw_source:
        for key, scale in (('width', 12), ('length', 15)):
            estimate = max(2., scale * size_factor)
            geometry[key] = [round(v, 6) for v in (estimate, max(2., .1 * estimate), 3 * estimate)]
            sources[f'uniform.geometry.{key}'] = (
                f'Heuristic size estimate from {mw_source}; 0.1–3 times nominal, minimum 2 km')
    try:
        depth = float(record['centroid_depth_km'])
    except (KeyError, TypeError, ValueError):
        return
    if not math.isfinite(depth) or depth <= 0:
        return

    width, min_width, max_width = geometry.get('width', (18.5, 2, 35))
    _, min_dip, max_dip = geometry['dip']
    margin = max(5., .3 * depth)
    # For a rectangular plane, centroid depth = top depth + W sin(dip) / 2.
    estimate = max(.2, depth - width * math.sin(math.radians(dip)) / 2)
    lower = max(.2, depth - margin - max_width * math.sin(math.radians(max_dip)) / 2)
    upper = max(estimate + .1, depth + margin - min_width * math.sin(math.radians(min_dip)) / 2)
    geometry['top_depth'] = [round(v, 6) for v in (estimate, min(estimate, lower), upper)]
    sources['uniform.geometry.top_depth'] = (
        f'{source}; GCMT centroid depth {depth:g} km converted using half the down-dip vertical extent, '
        f'with a {margin:g} km centroid-depth margin and the width/dip bounds')


def populate_defaults(case, case_folder, catalog_folder, footprints, args, warnings):
    from catalog_results import timestamp

    time = timestamp(case['event_utc'])
    explicit = tuple(args.event_location) if args.event_location is not None else None
    matches = {
        catalog: local_event(catalog, (case_folder/catalog, catalog_folder/catalog),
                             time, explicit, footprints, warnings)
        for catalog in ('gcmt', 'usgs')
    }
    reference, url = online_gcmt_origin(time, footprints, warnings, explicit)
    if reference is not None:
        matches['gcmt'] = (reference, url)
    gcmt, gcmt_path = matches['gcmt']
    if gcmt is not None:
        case['catalogs']['gcmt_event_id'] = gcmt['event_id']
    sources = case['parameter_sources'] = {}
    if explicit:
        location = explicit
        sources['event_location'] = '--event-location'
    else:
        if reference is not None:
            location = (reference['reference_longitude_deg'], reference['reference_latitude_deg'])
            sources['event_location'] = f'GCMT online reference epicenter {reference["event_id"]} from {url}'
        else:
            location = None
            for catalog, (record, path) in matches.items():
                if record is not None:
                    prefix = 'reference_' if catalog == 'gcmt' else ''
                    location = tuple(float(record[prefix + axis + '_deg']) for axis in ('longitude', 'latitude'))
                    sources['event_location'] = f'{catalog.upper()} {record["event_id"]} origin in {path}'
                    break
    if location is not None:
        case['event_location'] = dict(longitude_deg=location[0], latitude_deg=location[1])
    elif len(footprints) == len(case['tracks']):
        location = common_footprint_center(footprints)
        if location is not None:
            warnings.append('Verify the automatic search center and exclusion area against the observed deformation.')

    if location is not None and (case.get('event_location') or not case['utm_zone']):
        case['utm_zone'] = utm_zone(*location)
        sources['utm_zone'] = ('UTM zone of the event location' if case.get('event_location')
                               else 'UTM zone of the common footprint center')
    elif case['utm_zone'] is None:
        warnings.append('No UTM zone could be derived. Supply --event-location or enter the zone and geometry in the case.')

    mw, mw_source = args.event_mw, '--event-mw'
    mechanism, mechanism_source = None, None
    gcmt_mechanism = None
    for catalog, (record, path) in matches.items():
        if record is None:
            continue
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
        planes = record.get('nodal_planes') or product.get('nodal_planes') or []
        if mechanism is None and len(planes) >= args.nodal_plane:
            plane = planes[args.nodal_plane - 1]
            try:
                strike, dip, rake = (float(plane[key + '_deg']) for key in ('strike', 'dip', 'rake'))
            except (KeyError, ValueError, TypeError):
                continue
            if math.isfinite(strike) and math.isfinite(rake) and 0 <= dip <= 90:
                mechanism = strike % 360, min(89.9, max(.1, dip)), rake
                mechanism_source = f'{source}, nodal plane {args.nodal_plane}'
                if catalog == 'gcmt':
                    gcmt_mechanism = mechanism
    if gcmt is not None and gcmt_mechanism is None:
        warnings.append(f'GCMT {gcmt["event_id"]} has no usable nodal plane {args.nodal_plane}; '
                        'using standard geometry bounds.')

    u = case['uniform']
    case['lambda_pa'] = case['mu_pa'] = 3.2e10
    sources['lambda_pa/mu_pa'] = '32 GPa elastic half-space preset'
    u['magnitude_range'] = [round(mw - .5, 3), round(mw + .5, 3)] if mw is not None else [0, 10]
    sources['uniform.magnitude_range'] = (
        f'{mw_source}, Mw ±0.5; constraint disabled' if mw is not None
        else 'placeholder 0–10; constraint disabled')

    if location is None:
        warnings.append('No reliable search center from the local catalogs or shared RSC footprint. Supply --event-location.')

    center = args.rake_deg if args.rake_deg is not None else mechanism[2] if mechanism else 0
    center = (center + 180) % 360 - 180
    half_width = 60 if args.rake_deg is not None or mechanism else 80
    u['rake_basis_deg'] = [round(center - half_width, 3), round(center + half_width, 3)]
    rake_source = '--rake-deg' if args.rake_deg is not None else mechanism_source
    sources['uniform.rake_basis_deg'] = (rake_source or 'preset centered at 0°') + f' ±{half_width}°'
    if rake_source is None:
        warnings.append('No focal mechanism found. The preset rake interval [-80°, 80°] limits slip direction. '
                        'Review it or supply --rake-deg before inversion.')

    # Same geometry-based radius rule used by preprocess_grids.rectangles.
    size_factor = 1.0 if mw is None else min(6, max(.25, 10**(.5*(mw - 6))))
    if gcmt_mechanism is not None:
        gcmt_geometry(case, gcmt, mechanism_source, gcmt_mechanism, size_factor, mw_source if mw is not None else None)
        warnings.append(f'GCMT nodal plane {args.nodal_plane} defines a fault hypothesis; '
                        'use --nodal-plane to test the other plane in a separate run.')
    mask_dip = mechanism[1] if mechanism else 45
    extent = size_factor * math.hypot(15 / 2, 12 * math.cos(math.radians(mask_dip)))
    mask_radius = round(max(12, extent) + 5, 3)
    case['preprocessing']['mask_radius_km'] = mask_radius
    case['bayesian']['noise_exclusion_radius_km'] = mask_radius
    sources['preprocessing.mask_radius_km/bayesian.noise_exclusion_radius_km'] = (
        'preset rule: 5 km plus the larger of 12 km and the initial geometry footprint estimate')

    if case['data_preparation'] is None:
        mode = case['preprocessing']['mode']
        case['data_preparation'] = (
            'Input unwrapped phase supplied for workflow long-wave correction. Prior processing and phase reference unspecified.'
            if mode == 'longwave' else
            'Input marked as prepared. Earlier corrections, masking and phase reference unspecified.')
        sources['data_preparation'] = f'generated from preprocessing.mode={mode}; verify input history'
