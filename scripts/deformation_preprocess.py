"""Detect a deformation footprint on the preliminary or prepared grids."""
import json

import numpy as np
from pyproj import Geod

from detect_deformation import (coarse_axes, coarse_los, detect, grid_info, limits,
                                multiscale, plot_result)
from preprocess_grids import event_location
from workflow_options import geographic_box


BOX_PADDING_KM = 1.0
WINDOW_PADDING_KM = 8.0
DEFAULTS = dict(cell_km=0.5, coherence_min=0.3, min_valid_fraction=0.3, scales_km=[1.25, 2.5, 5.0],
                search_radius_km=38, association_radius_km=12, far_field_start_km=48,
                seed_sigma=4.5, grow_sigma=2.2, min_seed_km2=1.5, min_region_km2=4,
                required_tracks=2, track_tolerance_km=4, close_gap_km=1.5, flank_distance_km=5,
                mask_buffer_km=1, include_nearby_components_in_mask=True)


def expand_box(bounds, distance_km):
    """Pad a geographic rectangle using WGS84 at the box's midpoint latitude."""
    west, south, east, north = bounds
    geod = Geod(ellps='WGS84')
    distance = distance_km * 1000
    latitude = np.deg2rad((south+north)/2)
    longitude_radius = geod.a * np.cos(latitude) / np.sqrt(1-geod.es*np.sin(latitude)**2)
    delta_lon = float(np.rad2deg(distance/longitude_radius))
    _, outer_south, _ = geod.fwd(west, south, 180, distance)
    _, outer_north, _ = geod.fwd(east, north, 0, distance)
    return geographic_box((west-delta_lon, outer_south, east+delta_lon, outer_north))


def detect_input(root, case, phase_sources, initial_box):
    pre = case['preprocessing']
    config = dict(DEFAULTS, **pre.get('detection', {}))
    config['event_location'] = event_location(case)
    config['required_tracks'] = min(config['required_tracks'], len(case['tracks']))
    lon, lat = config['event_location']
    phase = {name: root/path for name, path in phase_sources.items()}
    extents = np.array([grid_info(path) for path in phase.values()])
    bounds = np.r_[extents[:, :2].min(axis=0), extents[:, 2:].max(axis=0)]
    x, y, km_x, km_y = coarse_axes(bounds, (lon, lat), config['cell_km'])
    distance = np.hypot((x-lon)*km_x, (y[:, None]-lat)*km_y)
    los, responses, calibration = {}, {}, {}
    uses_coherence = {}
    for name, path in phase.items():
        coherence = root/'input'/f'{name}.cor.grd'
        uses_coherence[name] = coherence.is_file()
        # Preliminary grids already incorporate coherence at the source pixels.
        track = dict(name=name, phase=path,
                     coherence=coherence if uses_coherence[name] and initial_box is None else None,
                     wavelength_m=case['wavelength_m'])
        los[name], _ = coarse_los(track, x, y, config['coherence_min'], config['min_valid_fraction'])
        try:
            responses[name], calibration[name] = multiscale(los[name], distance, config)
        except ValueError as exc:
            if str(exc) != "Insufficient valid far-field pixels to calibrate any scale":
                raise
            responses[name], calibration[name] = [], []
    candidates, shared, footprint, mask, _ = detect(responses, distance, config, config['seed_sigma'])
    green_bounds = limits(mask, x, y)
    automatic_box = expand_box(green_bounds, BOX_PADDING_KM) if green_bounds else None
    fallback = pre.get('deformation_bounds')
    exclusion = geographic_box(automatic_box or fallback) if automatic_box or fallback else None
    expanded = expand_box(exclusion, WINDOW_PADDING_KM) if exclusion else None
    crop = (pre.get('crop_bounds') or expanded) if pre.get('cut', 'auto') != 'n' else None
    area = config['cell_km']**2
    record = dict(parameters=config, green_bounds_wsen=green_bounds,
                  automatic_box_wsen=automatic_box, exclusion_bounds_wsen=exclusion,
                  input_stage='after preliminary long-wavelength correction' if initial_box else 'prepared',
                  box_padding_km=BOX_PADDING_KM,
                  expanded_bounds_wsen=expanded, window_padding_km=WINDOW_PADDING_KM,
                  initial_exclusion_bounds_wsen=initial_box,
                  exclusion_source='automatic' if automatic_box else 'explicit fallback' if fallback else None,
                  actual_crop_wsen=crop, footprint_area_km2=float(footprint.sum()*area),
                  shared_area_km2=float(shared.sum()*area), mask_area_km2=float(mask.sum()*area),
                  tracks={name: dict(candidate_area_km2=float(array.sum()*area),
                                    phase_source=phase_sources[name],
                                    calibration=calibration[name],
                                    uses_coherence=uses_coherence[name])
                          for name, array in candidates.items()})
    record_path = root/'analysis/deformation_detection.json'
    record_path.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    span = config['search_radius_km']
    focus = [lon-span/km_x, lat-span/km_y, lon+span/km_x, lat+span/km_y]
    if expanded:
        focus = [min(focus[0], expanded[0]-1/km_x), min(focus[1], expanded[1]-1/km_y),
                 max(focus[2], expanded[2]+1/km_x), max(focus[3], expanded[3]+1/km_y)]
    plot_config = dict(config, historical_bounds=pre.get('historical_bounds'),
                       expanded_bounds=expanded,
                       los_label=('Preliminary correction LOS' if initial_box else 'Prepared LOS')
                       + ' (cm, centered for display)',
                       plot_legend='Yellow: track candidates   Green: buffered footprint   Black: exclusion box')
    plot_result(root/'analysis/deformation_detection.png',
                {case['event']: dict(los=los, per_track=candidates, mask=mask, crop=exclusion)}, x, y, plot_config, focus)
    if exclusion is None:
        raise ValueError(f'No event-associated deformation box. Review {record_path} and its PNG, '
                         'then adjust preprocessing.detection or supply preprocessing.deformation_bounds.')
    return exclusion, crop, record
