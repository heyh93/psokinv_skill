"""Export inversion parameters and compare them with GCMT and USGS catalogs."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import calendar
import json
import math
import re

import numpy as np
from pyproj import Geod, Transformer

from preprocess_grids import event_location


GEOD = Geod(ellps='WGS84')
USGS = 'https://earthquake.usgs.gov/fdsnws/event/1/query'
GCMT = 'https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/NEW_MONTHLY'
MATCH_SECONDS = 120
MATCH_KM = 100
NETWORK_ERRORS = (OSError, HTTPException)
LOOKUP_ERRORS = (*NETWORK_ERRORS, ValueError, KeyError, TypeError)


def timestamp(value):
    time = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return time.astimezone(timezone.utc) if time.tzinfo else time.replace(tzinfo=timezone.utc)


def fetch(url):
    request = Request(url, headers={'User-Agent': 'PSOKINV-InSAR/1.2'})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=25) as response:
                return response.read().decode('utf-8', errors='replace')
        except HTTPError as exc:
            if attempt or (exc.code < 500 and exc.code not in (408, 429)):
                raise
        except NETWORK_ERRORS:
            if attempt:
                raise


def ndk_records(body, url):
    lines = body.splitlines()
    for i, line in enumerate(lines):
        if i < 1 or i+3 >= len(lines) or not re.match(r'^\s*[CBM]\d{12}[A-Z]', line):
            continue
        try:
            origin = lines[i-1].split()
            centroid = lines[i+1].split()
            tensor = lines[i+2].split()
            solution = lines[i+3].split()
            moment = float(solution[10])*10**(int(tensor[0])-7)
            hour, minute, second = origin[2].split(':')
            time = timestamp(f'{origin[1].replace("/", "-")}T{hour}:{minute}:00Z') + timedelta(seconds=float(second))
            planes = [[float(angle) for angle in solution[j:j+3]] for j in (11, 14)]
            if any(len(plane) != 3 for plane in planes):
                continue
            yield dict(event_id=line.split()[0], reference_origin_utc=time.isoformat(),
                       reference_latitude_deg=float(origin[3]), reference_longitude_deg=float(origin[4]),
                       reference_depth_km=float(origin[5]), centroid_latitude_deg=float(centroid[3]),
                       centroid_longitude_deg=float(centroid[5]), centroid_depth_km=float(centroid[7]),
                       scalar_moment_Nm=moment, mw_from_ndk_moment=(math.log10(moment)-9.1)/1.5,
                       nodal_planes=[dict(zip(('strike_deg','dip_deg','rake_deg'), plane)) for plane in planes],
                       ndk_url=url)
        except (ValueError, IndexError, OverflowError):
            continue


def usgs_record(feature):
    props = feature['properties']
    lon, lat, depth = feature['geometry']['coordinates']
    products = props.get('products', {})
    tensors = [p for p in products.get('moment-tensor', []) if p.get('status') != 'DELETE']
    if not tensors:
        tensors = [p for p in products.get('focal-mechanism', []) if p.get('status') != 'DELETE']
    mechanisms = []
    for tensor in tensors:
        p = tensor['properties']
        planes = []
        for i in (1, 2):
            try:
                planes.append({f'{field}_deg':float(p[f'nodal-plane-{i}-{field}'])
                               for field in ('strike','dip','rake')})
            except (KeyError, ValueError, TypeError):
                continue
        mechanisms.append(dict(product_code=tensor.get('code'), preferred_weight=tensor.get('preferredWeight', 0),
                               magnitude=p.get('derived-magnitude'), magnitude_type=p.get('derived-magnitude-type'),
                               derived_depth_km=p.get('derived-depth'), scalar_moment_Nm=p.get('scalar-moment'),
                               nodal_planes=planes))
    return dict(event_id=feature['id'], aliases=(props.get('ids') or '').strip(',').split(','), origin_time_utc=datetime.fromtimestamp(
                props['time']/1000, tz=timezone.utc).isoformat(), longitude_deg=lon, latitude_deg=lat,
                depth_km=depth, magnitude=props.get('mag'), magnitude_type=props.get('magType'),
                moment_tensors=mechanisms, url=props.get('url'))


def local_records(catalog, paths, errors):
    for path in paths:
        path = Path(path)
        files = sorted(path.rglob('*.json')) + (sorted(path.rglob('*.ndk')) if catalog == 'gcmt' else []) if path.is_dir() else [path]
        if path.is_dir() and catalog == 'usgs':
            files += sorted(path.rglob('*.geojson'))
        for file in files:
            try:
                body = file.read_text(encoding='utf-8-sig')
                if file.suffix.lower() == '.ndk':
                    records = ndk_records(body, None)
                else:
                    payload = json.loads(body)
                    if isinstance(payload, list):
                        records = payload
                    elif payload.get('type') in ('Feature', 'FeatureCollection') and catalog == 'usgs':
                        records = [usgs_record(f) for f in payload.get('features', [payload])]
                    else:
                        records = payload.get('main_events', payload.get('events', [payload]))
                for record in records:
                    if isinstance(record, dict) and record.get('event_id'):
                        yield record, str(file)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
                errors.append(f'{file.name}: {err}')


def select(records, catalog, event_time, location, event_id, footprints=()):
    matches = {}
    for record, source in records:
        identifier = record['event_id']
        aliases = [identifier, *record.get('aliases', [])]
        if event_id and event_id.casefold() not in {alias.casefold() for alias in aliases}:
            continue
        try:
            prefix = 'reference_' if catalog == 'gcmt' else ''
            origin = record['reference_origin_utc' if catalog == 'gcmt' else 'origin_time_utc']
            dt = abs((timestamp(origin)-event_time).total_seconds()) if event_time else None
            lon, lat = float(record[prefix+'longitude_deg']), float(record[prefix+'latitude_deg'])
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                continue
            if location is not None:
                distance = GEOD.inv(*location, lon, lat)[2] / 1000
            elif footprints:
                distance = min(GEOD.inv(lon, lat, min(max(lon, w), e), min(max(lat, s), n))[2] / 1000
                               for w, s, e, n in footprints)
            else:
                distance = None
        except (KeyError, ValueError, TypeError):
            continue
        if not event_id and (dt is None or dt > MATCH_SECONDS or distance is None or distance > MATCH_KM):
            continue
        # Multiple representations of the same event are common in cached files.
        detail = record.get('moment_tensors', []) if catalog == 'usgs' else record.get('nodal_planes', [])
        candidate = record, source, dt, distance
        if identifier not in matches or detail:
            previous = matches.get(identifier)
            previous_has_detail = previous and (previous[0].get('moment_tensors') or previous[0].get('nodal_planes'))
            if not previous_has_detail:
                matches[identifier] = candidate
    return list(matches.values())


def usgs_detail(event_id):
    url = 'https://earthquake.usgs.gov/earthquakes/feed/v1.0/detail/' + quote(event_id, safe='') + '.geojson'
    return usgs_record(json.loads(fetch(url))), url


def online_records(catalog, event_time, location, event_id, footprints, errors):
    delta = timedelta(seconds=MATCH_SECONDS)
    if catalog == 'usgs':
        if event_id:
            yield usgs_detail(event_id)
        elif event_time and (location is not None or footprints):
            query = dict(format='geojson', starttime=(event_time-delta).isoformat(),
                         endtime=(event_time+delta).isoformat())
            if location is not None:
                query.update(longitude=location[0], latitude=location[1], maxradiuskm=MATCH_KM)
            url = USGS+'?'+urlencode(query)
            for feature in json.loads(fetch(url))['features']:
                yield usgs_record(feature), url
    elif event_time:
        months = {(date.year, date.month) for date in (
            event_time-delta, event_time, event_time+delta)}
        for year, month in sorted(months):
            url = f'{GCMT}/{year}/{calendar.month_abbr[month].lower()}{year%100:02d}.ndk'
            try:
                records = list(ndk_records(fetch(url), url))
                if not records:
                    errors.append(f'{url}: no valid NDK records in the response')
            except NETWORK_ERRORS as exc:
                errors.append(f'{url}: {exc}')
                continue
            yield from ((record, url) for record in records)


def catalog_match(root, catalog, case, settings, *, footprints=()):
    event_id = settings.get(catalog+'_event_id')
    requested_time = case.get('event_utc')
    event_time = None
    if requested_time:
        try:
            if re.fullmatch(r'\d{4}-\d{2}-\d{2}', requested_time.strip()):
                raise ValueError('event_utc needs the UTC origin time, including hours, minutes and seconds')
            event_time = timestamp(requested_time)
        except (ValueError, AttributeError) as exc:
            if catalog != 'usgs' or not event_id:
                return dict(status='insufficient_metadata', candidate_event_ids=[], errors=[str(exc)])
    location = event_location(case) if case.get('event_location') else None
    if location is None and not footprints:
        from case_metadata import geographic_extent, read_header
        footprints = [extent for track in case.get('tracks', [])
                      if (header := root/'input'/f'{track["name"]}.phs.rsc').is_file()
                      and (extent := geographic_extent(read_header(header)))]
    if location is None and not footprints and case.get('utm_zone') and all(
            key in case.get('uniform', {}).get('geometry', {}) for key in ('x', 'y')):
        location = event_location(case)
    if (not event_id and (event_time is None or (location is None and not footprints))) or (
            catalog == 'gcmt' and event_time is None):
        return dict(status='insufficient_metadata', candidate_event_ids=[], errors=[])
    paths = [root/'catalogs'/catalog]
    if settings.get(catalog+'_dir'):
        paths.insert(0, settings[catalog+'_dir'])
    paths = [p for p in paths if Path(p).exists()]
    errors = []
    records = list(local_records(catalog, paths, errors))
    cached = (case.get('catalog_matches', {}).get(catalog) or
              (case.get('rake_reference', {}).get('catalog') if catalog == 'gcmt' else None) or {})
    if cached.get('status') == 'matched':
        records.insert(0, (cached['parameters'], cached['source']))
    matches = select(records, catalog, event_time, location, event_id, footprints)
    online = settings.get('online', True)
    if len(matches) != 1 and online:
        try:
            remote = list(online_records(catalog, event_time, location, event_id, footprints, errors))
            matches = select([*records, *remote], catalog, event_time, location, event_id, footprints)
        except LOOKUP_ERRORS as err:
            errors.append(f'{catalog.upper()} event lookup: {err}')
    if len(matches) != 1:
        status = 'ambiguous' if matches else 'lookup_error' if errors else 'unavailable'
        return dict(status=status,
                    candidate_event_ids=[m[0]['event_id'] for m in matches], errors=errors)
    record, source, dt, distance = matches[0]
    if catalog == 'usgs' and online and not record.get('moment_tensors') and '/detail/' not in source:
        try:
            record, source = usgs_detail(record['event_id'])
        except LOOKUP_ERRORS as err:
            errors.append(f'USGS detail for {record["event_id"]}: {err}')
    return dict(status='matched', event_id=record['event_id'], source=source,
                origin_time_difference_s=dt, distance_km=distance, parameters=record, errors=errors)


def fault_parameters(faults, case):
    zone = case['utm_zone']
    epsg = (32600 if zone.endswith('N') else 32700) + int(zone[:-1])
    transform = Transformer.from_crs(epsg, 4326, always_xy=True)
    strike, dip = np.deg2rad(faults[:, 2]), np.deg2rad(faults[:, 3])
    center_offset = faults[:, 5]*np.cos(dip)*0.5
    centers = np.column_stack([faults[:, 0]+center_offset*np.cos(strike),
                              faults[:, 1]-center_offset*np.sin(strike),
                              faults[:, 4]+faults[:, 5]*np.sin(dip)*0.5])
    area = faults[:, 5]*faults[:, 6]
    slip = np.hypot(faults[:, 7], faults[:, 8])
    scalar_moments = case['mu_pa']*area*1e6*slip
    moment = float(scalar_moments.sum())
    center = np.average(centers, axis=0, weights=scalar_moments if moment > 0 else area)
    lon, lat = transform.transform(*(center[:2]*1000))
    rake = np.degrees(np.arctan2(area@faults[:, 8], area@faults[:, 7]))
    return dict(strike_deg=float(faults[0, 2]), dip_deg=float(faults[0, 3]),
                rake_deg=float(rake) if moment > 0 else None,
                rake_definition='area-weighted net strike/dip slip vector',
                top_depth_km=float(faults[:, 4].min()),
                bottom_depth_km=float((faults[:, 4]+faults[:, 5]*np.sin(dip)).max()),
                centroid=dict(longitude_deg=lon, latitude_deg=lat, depth_km=float(center[2]),
                              weighting='scalar patch moment' if moment > 0 else 'patch area'),
                scalar_moment_Nm=moment, mw=(math.log10(moment)-9.1)/1.5 if moment else None,
                mean_slip_m=float(np.average(slip, weights=area)), max_slip_m=float(slip.max()))


def geometry_comparison(pso, posterior):
    labels = (
        ('x(km)', 'UTM 东向 x', ' km', 3), ('y(km)', 'UTM 北向 y', ' km', 3),
        ('strike(deg)', '走向', '°', 1), ('dip(deg)', '倾角', '°', 1),
        ('depth(km)', '断层顶深', ' km', 2), ('width(km)', '沿倾向宽度', ' km', 2),
        ('length(km)', '沿走向长度', ' km', 2),
    )
    rows = ['| 参数 | PSO 点估计 | 贝叶斯 95% 后验区间（中点 ± 半长） |',
            '|---|---:|---:|']
    for i, (key, title, unit, decimals) in enumerate(labels):
        q = posterior['parameter_quantiles'][key]
        midpoint = (q['p2_5'] + q['p97_5']) / 2
        half_length = (q['p97_5'] - q['p2_5']) / 2
        rows.append(f'| {title} | {pso[0, i]:.{decimals}f}{unit} | '
                    f'({midpoint:.{decimals}f} ± {half_length:.{decimals}f}){unit} |')
    note = '各区间为第 2.5%–97.5% 分位数。贝叶斯分布滑动反演采用联合 MAP 几何。'
    if posterior.get('strike_quantile_reference_deg') is not None:
        note += '跨 0° 的走向分位数按连续角度表示。'
    if not posterior['diagnostics']['converged']:
        note += ' 本次采样未通过预设混合诊断，区间供探索。'
    return '\n'.join(rows) + '\n\n' + note


def export_comparison(root, case, models, grid_metrics, summaries, meshes, selection, posterior):
    columns = ['easting_km', 'northing_km', 'strike_deg', 'dip_deg', 'top_depth_km',
               'width_km', 'length_km', 'strike_slip_m', 'dip_slip_m', 'opening_m']
    results = {}
    for branch, mesh in meshes.items():
        unif = models[f'uniform_{branch}']
        slip = models[f'distributed_{branch}']
        uniform_summary = summaries[branch]
        slip_summary = selection['branches'][branch]
        uniform = dict(fault_parameters(unif, case), length_km=uniform_summary['length_km'],
                       width_km=uniform_summary['width_km'], sample_rms_m=uniform_summary['rms_m'],
                       top_edge_midpoint_utm_km=unif[0, :2].tolist(),
                       near_bounds=uniform_summary['near_bounds'], simp=f'uniform/{branch}/best_uniform.simp',
                       rectangle=dict(zip(columns, unif[0].tolist())))
        distributed = dict(fault_parameters(slip, case), alpha=slip_summary['alpha'],
                           length_km=mesh['length_km'], width_km=mesh['width_km'],
                           patches=len(slip), patch_km=mesh['patch_km'],
                           sample_rms_m=slip_summary['rms_m'], simp=f'distributed/{branch}/best_distributed.simp',
                           subfault_columns=columns, subfaults=slip.tolist())
        results[branch] = dict(uniform=uniform, distributed=distributed)
    from psokinv_workflow import read_json

    snapshot = root/'analysis/catalog_matches.json'
    catalogs = (read_json(snapshot) if snapshot.is_file() else {
        name: catalog_match(root, name, case, case.get('catalogs', {})) for name in ('gcmt', 'usgs')
    })
    geometry = geometry_comparison(models['uniform_pso'], posterior)
    data = dict(event=case['event'], event_utc=case.get('event_utc'), utm_zone=case['utm_zone'],
                branches=results, distributed_selection=selection, bayesian=posterior,
                geometry_comparison_markdown=geometry, full_grid_metrics=grid_metrics, catalogs=catalogs)
    table = ['| 来源 | ID / 解 | Mw | M₀ (N·m) | 震源深度 (km) | 质心深度 (km) | 断层顶深 (km) | 走向 / 倾角 / 滑动角 (°) |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    locations = ['| 来源 | 位置类型 | 经度 (°) | 纬度 (°) |', '|---|---|---:|---:|']

    def display(value, fmt='.2f'):
        return '—' if value is None else format(float(value), fmt)

    def row(source, label, mw=None, moment=None, depth=None, centroid=None, top=None, mechanism=None):
        angles = ' / '.join(display((mechanism or {}).get(f'{key}_deg')) for key in ('strike','dip','rake'))
        table.append(f'| {source} | {label} | {display(mw)} | {display(moment,".3e")} | '
                     f'{display(depth)} | {display(centroid)} | {display(top)} | {angles} |')

    def location(source, kind, lon, lat):
        locations.append(f'| {source} | {kind} | {display(lon,".5f")} | {display(lat,".5f")} |')

    for branch, label in [('pso', 'PSO'), ('bayes', '贝叶斯 MAP')]:
        for kind, kind_label in [('uniform', '均匀'), ('distributed', '分布')]:
            model = results[branch][kind]
            source = f'{label} {kind_label}'
            row(source, case['event'], model['mw'], model['scalar_moment_Nm'],
                centroid=model['centroid']['depth_km'], top=model['top_depth_km'], mechanism=model)
            location(source, '滑动质心', model['centroid']['longitude_deg'], model['centroid']['latitude_deg'])
    for catalog, result in catalogs.items():
        if result['status'] != 'matched':
            label = {'ambiguous': '匹配不唯一', 'insufficient_metadata': '缺少匹配所需的事件信息',
                     'lookup_error': '目录检索失败', 'unavailable': '未取得匹配'}
            row(catalog.upper(), label[result['status']])
            continue
        record = result['parameters']
        event_id = result['event_id']
        if catalog == 'gcmt':
            location('GCMT', '参考震源', record.get('reference_longitude_deg'), record.get('reference_latitude_deg'))
            location('GCMT', '质心', record.get('centroid_longitude_deg'), record.get('centroid_latitude_deg'))
            for i, plane in enumerate(record.get('nodal_planes') or [None], 1):
                row('GCMT', f'{event_id} NP{i}' if plane else event_id,
                    record.get('mw_gcmt_web', record.get('mw_from_ndk_moment')),
                    record.get('scalar_moment_Nm'), record.get('reference_depth_km'),
                    record.get('centroid_depth_km'), mechanism=plane)
        else:
            location('USGS', '震源', record.get('longitude_deg'), record.get('latitude_deg'))
            row('USGS 事件', f'{event_id} {record.get("magnitude_type") or ""}',
                record.get('magnitude'), depth=record.get('depth_km'))
            tensors = record.get('moment_tensors', [])
            preferred = max(tensors, key=lambda t: float(t.get('preferred_weight') or 0), default=None)
            if preferred:
                derived = preferred.get('derived_origin_quakeml') or preferred.get('derived_origin') or {}
                if derived:
                    location('USGS 机制', '质心', derived.get('longitude_deg'), derived.get('latitude_deg'))
                for i, plane in enumerate(preferred.get('nodal_planes') or [None], 1):
                    row('USGS 机制', f'{preferred.get("product_code") or event_id} NP{i}' if plane else event_id,
                        preferred.get('magnitude'), preferred.get('scalar_moment_Nm'),
                        centroid=preferred.get('derived_depth_km'), mechanism=plane)
            else:
                row('USGS 机制', '未取得机制解')
    data['comparison_table_markdown'] = '\n'.join(table+['']+locations)
    (root/'analysis/model_parameters.json').write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    text = geometry + '\n\n### 模型点估计与地震目录\n\n' + data['comparison_table_markdown']+'\n\nPSOKINV 质心按各子断层标量地震矩加权，分布滑动角按面积加权滑动矢量计算。目录的震源深度、质心深度和断层顶深分别列出。NP1 与 NP2 为目录给出的两个节面。\n'
    catalog_link = '\n[目录检索记录]({})\n'
    (root/'analysis/catalog_comparison.md').write_text(
        text + (catalog_link.format('catalog_matches.json') if snapshot.is_file() else ''), encoding='utf-8')
    if snapshot.is_file():
        text += catalog_link.format('analysis/catalog_matches.json')
    return text
