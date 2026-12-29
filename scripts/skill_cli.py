#!/usr/bin/env python3
"""Portable setup checks, case creation, smoke run and original workflow CLI."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import shutil

sys.dont_write_bytecode = True
SKILL = Path(__file__).resolve().parents[1]
WORKFLOW = SKILL/'scripts/psokinv_workflow.py'
from workflow_options import add_cut_argument, add_nodal_plane_argument, apply_crop_option


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def doctor(output=None):
    from psokinv_workflow import runtime_check
    runtime = runtime_check(SKILL/'assets/runtime')
    packages = {}
    for distribution in ('numpy','scipy','matplotlib','xarray','netCDF4','pyproj','rasterio'):
        try:
            importlib.import_module(distribution if distribution != 'matplotlib' else 'matplotlib.figure')
            packages[distribution] = importlib.metadata.version(distribution)
        except (ImportError, OSError, importlib.metadata.PackageNotFoundError) as exc:
            packages[distribution] = {'error': str(exc)}
    tools = {name: shutil.which(name) for name in ('gmt','gs','bash')}
    render = {'passed': False}
    if tools['gmt'] and tools['gs']:
        try:
            with tempfile.TemporaryDirectory(prefix='psokinv_gmt_') as tmp:
                env = dict(os.environ, GMT_SESSION_NAME=f'psokinv_doctor_{os.getpid()}')
                for args in [('begin','check','png'),('basemap','-R0/1/0/1','-JX2c','-B0'),('end',)]:
                    subprocess.run(['gmt',*args],cwd=tmp,env=env,check=True,capture_output=True,text=True,timeout=30)
                render['passed'] = (Path(tmp)/'check.png').is_file()
        except (subprocess.SubprocessError,OSError) as exc:
            render['error'] = str(exc)
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
        supported_os=sys.platform.startswith('linux'), dependencies=packages,tools=tools,
        gmt_png_render=render,pinned_original_files=sum(r['path'].startswith('original/') for r in runtime['files']),
        pinned_extension_files=sum(r['path'].startswith('extensions/') for r in runtime['files']),
        passed=sys.platform.startswith('linux') and all(isinstance(v,str) for v in packages.values())
            and all(tools.values()) and render['passed'])
    if output: save(output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 1


def init_case(args):
    target = Path(args.out).expanduser().resolve()
    if target.exists(): raise FileExistsError(target)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.event): raise ValueError('Use a safe event name')
    if args.event_mw is not None and not 0 < args.event_mw <= 10:
        raise ValueError('--event-mw must be in (0, 10]')
    if args.rake_deg is not None and not math.isfinite(args.rake_deg):
        raise ValueError('--rake-deg must be finite')
    from case_defaults import populate_defaults, resolve_geometry
    from case_metadata import infer_case_inputs

    names = args.track or []
    if len(set(names)) != len(names) or not all(re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in names):
        raise ValueError('Track names must be unique identifiers')
    data_root = Path(args.data_root).expanduser()
    root = (target.parent/data_root).resolve()
    tracks, detected, warnings, footprints = infer_case_inputs(root, names, args.event_location)
    case = json.loads((SKILL/'assets/templates/new-event.case.json').read_text(encoding='utf-8'))
    case.update(detected, event=args.event, event_utc=args.event_utc, data_root=str(data_root), tracks=tracks)
    apply_crop_option(case['preprocessing'], args.cut)
    if args.preprocessing:
        case['preprocessing']['mode'] = args.preprocessing
    if args.data_preparation:
        case['data_preparation'] = args.data_preparation
    populate_defaults(case, target.parent, SKILL/'assets/catalogs', footprints, args, warnings)
    resolve_geometry(case, footprints=footprints)
    if warnings:
        case['initialization_warnings'] = warnings
    target.parent.mkdir(parents=True, exist_ok=True)
    save(target, case)
    missing = [key for key in ('wavelength_m', 'looking_direction', 'utm_zone') if case[key] is None]
    print(f'Successfully generated configuration file {target.name}!')
    filled = [key for key in ('wavelength_m', 'looking_direction', 'utm_zone') if case[key] is not None]
    fields = ['track files', 'elastic parameters', 'magnitude range', 'processing notes', *filled]
    print('Prefilled where available and editable: ' + ', '.join(fields) + '.')
    if case['rake_reference']['mode'] == 'gcmt':
        print('The strike and rake ranges are resolved at the pre-inversion GCMT review.')
    geometry = case['uniform']['geometry']
    if 'x' in geometry and 'y' in geometry:
        print(f'Fault search center: UTM {case["utm_zone"]}, x={geometry["x"][0]:.3f} km, '
              f'y={geometry["y"][0]:.3f} km. See parameter_sources for its origin.')
    else:
        print('The x/y search center will be derived from the phase grid footprints at run time.')
    print('Dip, top depth, width and length use the standard search bounds.')
    crop = case['preprocessing'].get('crop_bounds', case['preprocessing']['cut'])
    print(f'Crop: {crop if crop != "n" else "off"}.')
    if missing:
        print('Still to fill: ' + ', '.join(missing) + '.')
    if warnings:
        print('See initialization_warnings in the configuration for input and preset checks.')


def smoke(work):
    """Run all stages on decimated reference data; results are installation diagnostics."""
    import numpy as np
    from preprocess_grids import read_grid, write_grid, write_header
    root = Path(work).expanduser().resolve()
    if re.search(r'\s',str(root)):
        raise ValueError('Original PSOKINV configuration paths cannot contain whitespace')
    root.mkdir(parents=True,exist_ok=False)
    data = root/'data'; data.mkdir()
    example = SKILL/'assets/examples/20180825'
    case = json.loads((example/'case.json').read_text(encoding='utf-8'))
    case.update(event='INSTALLATION_SMOKE_NOT_A_SCIENTIFIC_RESULT',case_purpose='installation-smoke-test',data_root='data')
    case.pop('expected_reference',None)
    case.pop('reference_experiment',None)
    for track in case['tracks']:
        track.pop('expected_samples',None)
        for key in ('phase','incidence','azimuth','coherence'):
            if not track.get(key):
                continue
            filename = track[key]
            x,y,z,registration = read_grid(example/'data'/filename)
            units = {'phase': 'radian', 'incidence': 'degree', 'azimuth': 'degree', 'coherence': '1'}
            write_grid(data/filename,x[::16],y[::16],z[::16,::16],registration,units[key])
            write_header((example/'data'/filename).with_suffix('.rsc'),(data/filename).with_suffix('.rsc'),x[::16],y[::16])
    case['data_preparation'] = 'Installation test only: every 16th native node of the raw full-frame reference grids.'
    case['preprocessing']['deformation_bounds'] = [45.82, 34.36, 46.48, 34.88]
    case['catalogs']['online'] = False
    case['bayesian'].update(nwalkers=16, nsteps=250, burnin=50,
                            max_points_per_track=30, map_starts=1, map_max_iterations=50)
    case['uniform'].update(particles=24,restarts=1,pso_iterations=4,simplex_iterations=40,seeds=[20180825],
                           warm_start_simp=str(SKILL/'assets/templates/smoke_warm_start.simp'))
    case['sampling'].update(algorithm='UNIFORM',min_block=8,max_block=8,stride_rows=8,stride_columns=8,offset_pixels=[4,4])
    for track in case['tracks']:
        track.pop('sampling_offset_pixels',None);track.pop('original_pixel_origin',None)
    case['distributed'].pop('patch_candidates_km', None)
    case['distributed'].pop('target_patch_count', None)
    case['distributed'].update(patch_km=5,extension_factor=1.2,padding_km=.1)
    save(root/'case.json',case)
    env = dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1')
    for args in [('inspect','--case',str(root/'case.json')),
                 ('prepare','--case',str(root/'case.json'),'--run-dir',str(root/'run')),
                 ('run','--run-dir',str(root/'run'))]:
        subprocess.run([sys.executable,str(WORKFLOW),*args],env=env,check=True)
    status = json.loads((root/'run/status.json').read_text())
    qa = json.loads((root/'run/analysis/qa.json').read_text())
    result = dict(purpose='installation test only; no scientific acceptance threshold',
        stages={k:v['state'] for k,v in status['stages'].items()},qa_passed=qa['passed'],report=str(root/'run/REPORT.md'))
    assert all(v=='complete' for v in result['stages'].values()) and result['qa_passed']
    save(root/'smoke_result.json',result)
    print(json.dumps(result,indent=2))


def main():
    if len(sys.argv)>1 and sys.argv[1] in ('inspect','prepare','run','stage','status','select-rake'):
        return subprocess.call([sys.executable,str(WORKFLOW),*sys.argv[1:]])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('doctor');p.add_argument('--output')
    p=sub.add_parser('smoke');p.add_argument('--work-dir',required=True)
    p=sub.add_parser('init-case');p.add_argument('--event',required=True);p.add_argument('--event-utc',required=True)
    p.add_argument('--track', action='append', help='Select a track; otherwise discover named track grids in data_root')
    p.add_argument('--data-root', default='data', help='Input directory relative to the output case, or an absolute path')
    p.add_argument('--event-location', nargs=2, type=float, metavar=('LON', 'LAT'),
                   help='Known earthquake coordinates in degrees, also used to suggest a UTM zone')
    p.add_argument('--event-mw', type=float, help='Known moment magnitude for the reference magnitude field')
    p.add_argument('--rake-deg', type=float, help='Center of the uniform-inversion rake interval in degrees')
    add_nodal_plane_argument(p)
    p.add_argument('--preprocessing', choices=['longwave', 'prepared'])
    add_cut_argument(p)
    p.add_argument('--data-preparation', help='Describe previous processing and masks')
    p.add_argument('--out', required=True)
    args=parser.parse_args()
    if args.action=='doctor':return doctor(args.output)
    if args.action=='init-case':init_case(args)
    if args.action=='smoke':smoke(args.work_dir)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);sys.exit(1)
