#!/usr/bin/env python3
"""Version-pinned PSOKINV workflow; numerical programs remain separate processes."""
from pathlib import Path
from workflow_options import rake_midpoint, strike_search_angle, strike_search_bounds
import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback

SKILL = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
STAGES = ['preprocess', 'covariance', 'preview', 'downsample', 'uniform', 'bayesian', 'distributed', 'forward', 'report', 'finalize']
BRANCHES = ('pso', 'bayes')
FIT_MODELS = tuple(f'{kind}_{branch}' for branch in BRANCHES for kind in ('uniform', 'distributed'))
GEOMETRY = ['x', 'y', 'strike', 'dip', 'top_depth', 'width', 'length']
SMOOTHING_ALPHAS = (0.1, 0.5, 1, 3, 10)
SMOOTHING_RMS_TOLERANCE = 0.002
BAYES_DEFAULT_STEPS = 6000
BAYES_DEFAULT_BURNIN = 3000


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def replace_next(text, marker, value):
    lines = text.splitlines()
    positions = [i for i, line in enumerate(lines) if line.strip() == marker.strip()]
    if len(positions) != 1:
        raise ValueError(f'Expected one configuration marker: {marker}')
    lines[positions[0] + 1] = str(value)
    return '\n'.join(lines) + '\n'


def rsc_for(path):
    for p in [Path(str(path) + '.rsc'), path.with_suffix('.rsc')]:
        if p.is_file():
            return p
    raise FileNotFoundError(f'Missing companion RSC: {path}')


def validate_case(c):
    b = c.get('bayesian', {})
    for key, default, minimum in [('max_noise_points_per_track', 1000, 50), ('variogram_bins', 24, 3)]:
        value = b.get(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f'bayesian.{key} must be an integer >= {minimum}')
    for key,default in [('nwalkers',40),('nsteps',BAYES_DEFAULT_STEPS),('burnin',BAYES_DEFAULT_BURNIN),('max_points_per_track',300),('map_starts',3),('map_max_iterations',1800)]:
        value=b.get(key,default)
        if not isinstance(value,int) or value< (0 if key=='burnin' else 1):
            raise ValueError('bayesian.'+key+' must be an integer in its valid range')
    if b.get('max_points_per_track', 300) < 30 or b.get('max_points_per_track',300)>2000:
        raise ValueError('Dense geometry covariance needs 30..2000 points per track')
    if b.get('nwalkers',40) < 16 or b.get('nwalkers',40)%2:
        raise ValueError('Use an even nwalkers >=16 for seven-parameter ensemble sampling')
    if not 0 <= b.get('burnin',BAYES_DEFAULT_BURNIN) < b.get('nsteps',BAYES_DEFAULT_STEPS):
        raise ValueError('Bayesian burnin must be less than nsteps')
    if len(b.get('seeds',[20261208,20261209]))<2:
        raise ValueError('At least two independent Bayesian ensembles are required for diagnostics')
    if len(set(b.get('seeds',[20261208,20261209])))!=len(b.get('seeds',[20261208,20261209])):
        raise ValueError('Bayesian independent ensemble seeds must differ')
    if c.get('preprocessing', {}).get('cut', 'auto') not in ('y', 'n', 'auto'):
        raise ValueError('preprocessing.cut must be auto or n')
    if c.get('schema_version') != 2 or c.get('implementation') != 'original':
        raise ValueError('Use schema_version=2 and implementation=original for this original-source skill')
    missing = [key for key in ('event','event_utc','utm_zone','looking_direction','wavelength_m','mu_pa','lambda_pa')
               if c.get(key) is None]
    if missing:
        raise ValueError('Fill required case fields: ' + ', '.join(missing))
    if c.get('phase_unit') != 'radian' or c.get('geometry_unit') != 'degree':
        raise ValueError('Explicit radian phase and degree geometry are required')
    if not c.get('data_preparation'):
        raise ValueError('Describe input crop, mask and phase reference in data_preparation')
    if not re.fullmatch(r'\d{1,2}[NS]', c['utm_zone']):
        raise ValueError('utm_zone must be a hemisphere zone such as 38N')
    if c['looking_direction'] not in ['right', 'left']:
        raise ValueError('looking_direction must be right or left')
    for key in ['wavelength_m', 'mu_pa', 'lambda_pa']:
        if not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    names = [t['name'] for t in c['tracks']]
    if not names or len(set(names)) != len(names) or not all(re.fullmatch(r'[A-Za-z0-9_-]+', n) for n in names):
        raise ValueError('Track names must be unique safe identifiers')
    for name in GEOMETRY:
        values = c['uniform']['geometry'][name]
        if len(values) != 3 or any(v is None for v in values) or not all(math.isfinite(v) for v in values):
            raise ValueError(f'Geometry {name} must be [initial,min,max] with finite ordered bounds')
        if name == 'strike' and not all(0 <= v <= 360 for v in values):
            raise ValueError('Geometry strike angles must all be in [0, 360]')
        initial, lower, upper = strike_search_bounds(values) if name == 'strike' else values
        if not lower <= initial <= upper or lower >= upper:
            raise ValueError(f'Geometry {name} initial value must lie within its search bounds')
    u, d, sampling = c['uniform'], c['distributed'], c['sampling']
    if u['rake_flag'] != 1:
        raise ValueError('This runner implements the reference original constrained rake flag=1 profile')
    if u.get('background_mode') != 'disabled':
        raise ValueError('This original-source profile requires background_mode=disabled')
    rake_bounds = u['rake_basis_deg']
    if len(rake_bounds) != 2 or not all(-180 <= angle <= 180 for angle in rake_bounds):
        raise ValueError('Two rake basis angles in [-180°, 180°] are required')
    rake_start, rake_end = rake_bounds
    full_rake = (rake_start, rake_end) == (-180, 180)
    rake_span = (rake_end - rake_start) % 360
    if not full_rake and not 0 < rake_span < 180:
        raise ValueError('Use a directed rake arc narrower than 180° or the full [-180°, 180°] interval')
    rake_initial = u.get('rake_initial_deg', rake_midpoint(rake_bounds))
    if not -180 <= rake_initial <= 180 or (
            not full_rake and (rake_initial - rake_start) % 360 > rake_span):
        raise ValueError('rake_initial_deg must be in the rake basis interval')
    if len(u.get('magnitude_range', [])) != 2 or u['magnitude_range'][0] > u['magnitude_range'][1]:
        raise ValueError('magnitude_range requires two ordered values; its constraint remains disabled')
    for key in ['particles', 'restarts', 'pso_iterations', 'simplex_iterations', 'batch']:
        if not isinstance(u[key], int) or u[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if not math.isfinite(u['particle_distance_stop']) or u['particle_distance_stop'] <= 0:
        raise ValueError('particle_distance_stop must be positive')
    if not u['seeds'] or any(not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in u['seeds']):
        raise ValueError('Provide valid integer random seeds')
    if d['background_mode'] != 'disabled':
        raise ValueError('Distributed background_mode must be disabled; no extra plane is subtracted')
    if d['alphas'] != list(SMOOTHING_ALPHAS):
        raise ValueError('Prepared run uses different smoothing weights; start a new run')
    if 'patch_km' in d:
        size = d['patch_km']
        if type(size) not in (int, float) or not math.isfinite(size) or size <= 0:
            raise ValueError('distributed.patch_km must be positive and finite')
        if 'patch_candidates_km' in d or 'target_patch_count' in d:
            raise ValueError('Choose a fixed distributed.patch_km or adaptive mesh settings')
    else:
        sizes = d.get('patch_candidates_km')
        if (not isinstance(sizes, list) or not sizes
                or any(type(size) not in (int, float) or not math.isfinite(size) or size <= 0 for size in sizes)
                or len(set(sizes)) != len(sizes)):
            raise ValueError('distributed.patch_candidates_km must contain unique positive finite sizes')
        target = d.get('target_patch_count')
        if (not isinstance(target, list) or len(target) != 2
                or any(type(count) is not int for count in target) or not 0 < target[0] <= target[1]):
            raise ValueError('distributed.target_patch_count must be [minimum, maximum] with positive integers')
    for key in ['extension_factor', 'padding_km', 'max_slip_basis_m', 'rake_half_range_deg']:
        if not math.isfinite(d[key]) or d[key] <= 0:
            raise ValueError(f'distributed.{key} must be positive')
    if d['top_depth_km'] < 0 or len(d['boundary_flags_R_L_U_B']) != 4 or any(x not in [0, 1] for x in d['boundary_flags_R_L_U_B']):
        raise ValueError('Invalid top depth or boundary flags')
    if sampling['algorithm'] not in ['QUAD', 'UNIFORM']:
        raise ValueError('sampling.algorithm must be UNIFORM or QUAD')
    if sampling['algorithm']=='UNIFORM':
        for key in ['stride_rows','stride_columns']:
            value=sampling.get(key,sampling['min_block'])
            if not isinstance(value,int) or value<1:raise ValueError('sampling.'+key+' must be a positive integer')
    if sampling['min_block'] <= 0 or sampling['max_block'] < sampling['min_block'] or not 0 < sampling['minimum_valid_fraction'] <= 1:
        raise ValueError('Invalid sampling blocks or valid fraction')


def select_mesh(uniform, config):
    """Size square patches on the extended distributed fault plane."""
    factor, padding = config['extension_factor'], config['padding_km']
    extent = [max(factor * uniform[axis], uniform[axis] + padding)
              for axis in ('length_km', 'width_km')]
    fixed = 'patch_km' in config
    sizes = [config['patch_km']] if fixed else sorted(config['patch_candidates_km'])
    target = None if fixed else config['target_patch_count']
    candidates = []
    for size in sizes:
        along_strike, along_dip = (math.ceil(dimension / size) for dimension in extent)
        count = along_strike * along_dip
        distance = None if fixed else max(target[0] - count, count - target[1], 0)
        candidates.append(dict(length_km=along_strike * size, width_km=along_dip * size,
                               patch_km=size, along_strike=along_strike, along_dip=along_dip,
                               patches=count, distance_to_target=distance))
    selected = candidates[0] if fixed else min(
        candidates, key=lambda mesh: (mesh['distance_to_target'], mesh['patch_km']))
    return dict(selected, rule='ceil_to_patch(max(factor*uniform_dimension, uniform_dimension+padding))',
                target_patch_count=target, candidates=candidates)


def select_smoothing(jobs):
    """Select the largest alpha whose RMS is within the branch tolerance."""
    minimum = min(job['rms_m'] for job in jobs)
    multiplier = 1 + SMOOTHING_RMS_TOLERANCE
    threshold = minimum * multiplier
    eligible = [job for job in jobs if job['rms_m'] <= threshold]
    selected = max(eligible, key=lambda job: job['alpha'])
    return dict(selected, minimum_rms_m=minimum, rms_cutoff_m=threshold,
                eligible_alphas=sorted(job['alpha'] for job in eligible),
                selection_rule=f'Largest alpha with sampled LOS RMS at most {multiplier:g} times the branch minimum')


def runtime_check(runtime):
    manifest = read_json(runtime / 'source_manifest.json')
    for r in manifest['files']:
        if sha(runtime / r['path']) != r['sha256']:
            raise ValueError('Runtime hash mismatch: ' + r['path'])
    actual={str(p.relative_to(runtime)).replace(chr(92),'/') for p in runtime.rglob('*') if p.is_file() and p.name!='source_manifest.json'}
    expected={r['path'] for r in manifest['files']}
    if actual != expected or any(not name.startswith(('original/','extensions/')) for name in actual):
        raise ValueError('Runtime must contain only the pinned original collection and Bayesian extensions')
    return manifest


def resolved_case(args):
    from workflow_options import apply_crop_option, geographic_box

    c = read_json(args.case)
    c['distributed']['alphas'] = list(SMOOTHING_ALPHAS)
    # Earlier cases may contain switches for what are now mandatory stages.
    c.setdefault('bayesian', {}).update(enabled=True)
    c['bayesian'].pop('selection', None)
    if getattr(args, 'data_root', None):
        c['data_root'] = str(Path(args.data_root).resolve())
        if Path(args.case).resolve() == SKILL/'assets/examples/20180825/case.json':
            c['preprocessing'] = {'mode': 'longwave'}
    option = getattr(args, 'preprocessing', None)
    config = c.setdefault('preprocessing', {})
    apply_crop_option(config, getattr(args, 'cut', None))
    if option:
        config['mode'] = option
    mode = config.setdefault('mode', 'longwave')
    if mode not in ('longwave', 'prepared'):
        raise ValueError('preprocessing.mode must be longwave or prepared')
    for name in ('deformation_bounds', 'crop_bounds', 'historical_bounds'):
        if name in config:
            config[name] = geographic_box(config[name])
    if getattr(args, 'warm_start', None):
        c['uniform']['warm_start_simp'] = str(Path(args.warm_start).resolve())
    base = Path(args.case).resolve().parent
    for name in ('gcmt_dir', 'usgs_dir'):
        path = getattr(args, name, None)
        if path:
            c.setdefault('catalogs', {})[name] = str(Path(path).resolve())
        elif c.get('catalogs', {}).get(name):
            c['catalogs'][name] = str((base / c['catalogs'][name]).resolve())
        elif (base/name.removesuffix('_dir')).is_dir():
            c.setdefault('catalogs', {})[name] = str(base/name.removesuffix('_dir'))
    for obj, key in [(c, 'data_root'), (c['uniform'], 'warm_start_simp')]:
        if obj.get(key):
            path = Path(obj[key]).expanduser()
            obj[key] = str((base / path).resolve() if not path.is_absolute() else path.resolve())
    from case_defaults import resolve_geometry

    resolve_geometry(c)
    validate_case(c)
    return c


def source_files(c):
    root = Path(c['data_root']).resolve()
    if re.search(r'\s', str(root)):
        raise ValueError('Original PSOKINV text configurations require data paths without whitespace')
    files = []
    for track in c['tracks']:
        for key, extension in [('phase', 'phs'), ('incidence', 'inc'), ('azimuth', 'azi'), ('coherence', 'cor')]:
            if key == 'coherence' and not track.get(key):
                continue
            p = (root / track[key]).resolve()
            if not p.is_relative_to(root) or not p.is_file():
                raise FileNotFoundError(f'Missing or outside data_root: {p}')
            dest = f"{track['name']}.{extension}.grd"
            files.append((p, dest))
            if key != 'coherence':
                files.append((rsc_for(p), str(Path(dest).with_suffix('.rsc'))))
            if key == 'phase':
                header = dict(line.split(None, 1) for line in rsc_for(p).read_text(encoding='utf-8').splitlines() if len(line.split(None, 1)) == 2)
                if 'WAVELENGTH' not in header or not math.isclose(float(header['WAVELENGTH']), c['wavelength_m'], rel_tol=1e-7, abs_tol=1e-10):
                    raise ValueError('Phase RSC wavelength differs from case: ' + str(p))
    warm = c['uniform'].get('warm_start_simp')
    if warm and not Path(warm).is_file():
        raise FileNotFoundError('Configured warm-start model is missing: ' + warm)
    return files


def inspect(args):
    c = resolved_case(args)
    runtime = runtime_check(SKILL / 'assets/runtime')
    files = source_files(c)
    dependencies = {name: importlib.util.find_spec(name) is not None for name in ['numpy', 'scipy', 'netCDF4', 'xarray', 'pyproj', 'matplotlib', 'rasterio']}
    info = dict(event=c['event'], tracks=[t['name'] for t in c['tracks']], input_files=len(files),
                pinned_runtime_files=len(runtime['files']), dependencies=dependencies,
                sampling_requested=c['sampling']['algorithm'], sampling_actual_cli=c['sampling']['algorithm'],
                uniform_entry='original/psokinv.py', distributed_entry='original/psmest.py',
                preprocessing=c['preprocessing']['mode'],
                preprocessing_tools={n: bool(shutil.which(n)) for n in ('gmt', 'bash')},
                fit_plot_tools={n: bool(shutil.which(n)) for n in ('gmt', 'gs')},
                background_mode='disabled', starts_computation=False)
    if all(dependencies.values()):
        from netCDF4 import Dataset
        import numpy as np
        grids = []
        for t in c['tracks']:
            arrays = []
            for key in ['phase', 'incidence', 'azimuth']:
                with Dataset(Path(c['data_root']) / t[key]) as ds:
                    v = next(v for v in ds.variables.values() if v.ndim == 2)
                    a = np.ma.asarray(v[:], dtype=float).filled(np.nan)
                    x = np.asarray(ds[v.dimensions[1]][:]); y = np.asarray(ds[v.dimensions[0]][:])
                    arrays.append((x, y, a))
            for x, y, a in arrays[1:]:
                if a.shape != arrays[0][2].shape or not np.allclose(x, arrays[0][0], rtol=0, atol=1e-10) or not np.allclose(y, arrays[0][1], rtol=0, atol=1e-10):
                    raise ValueError('Phase and geometry coordinates differ: ' + t['name'])
            valid = np.isfinite(arrays[0][2]) & np.isfinite(arrays[1][2]) & np.isfinite(arrays[2][2])
            if not valid.any():
                raise ValueError('No valid observations: ' + t['name'])
            grids.append(dict(track=t['name'], shape=list(valid.shape), valid_nodes=int(valid.sum())))
        info['grids'] = grids
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if not all(dependencies.values()):
        raise RuntimeError('Required Python dependencies are missing; use the target science environment')


def prepare(args):
    c = resolved_case(args)
    runtime_check(SKILL / 'assets/runtime')
    sources = source_files(c)
    run = Path(args.run_dir).expanduser().resolve()
    if re.search(r'\s', str(run)):
        raise ValueError('Original PSOKINV text configurations require run-dir without whitespace')
    if run.exists():
        raise FileExistsError('Use a new run directory: ' + str(run))
    run.mkdir(parents=True)
    for name in ['data', 'inp', 'configs', 'logs', 'uniform', 'distributed', 'forward', 'analysis']:
        (run / name).mkdir()
    target_dir = run/'input'
    target_dir.mkdir()
    shutil.copytree(SKILL/'assets/catalogs', run/'catalogs')
    shutil.copytree(SKILL / 'assets/runtime', run / 'runtime')
    records = []
    for source, name in sources:
        target = target_dir / name
        shutil.copy2(source, target)
        digest = sha(source)
        if sha(target) != digest:
            raise IOError('Copy hash mismatch: ' + str(source))
        records.append(dict(source=str(source), copy=str(target), sha256=digest))
    if c['uniform'].get('warm_start_simp'):
        source = Path(c['uniform']['warm_start_simp'])
        target = run / 'configs/warm_start.simp'; shutil.copy2(source, target)
        records.append(dict(source=str(source), copy=str(target), sha256=sha(source)))
    for name,source in c.get('retained_inputs',{}).items():
        source=Path(source);target=run/'inp'/source.name;shutil.copy2(source,target)
        records.append(dict(source=str(source),copy=str(target),sha256=sha(source)))
    write_json(run / 'case.json', c)
    write_json(run / 'preparation.json', dict(created=now(), case_sha256=sha(run/'case.json'), inputs=records,
        helper_hashes={p.name: sha(p) for p in (SKILL/'scripts').iterdir() if p.is_file()}))
    write_json(run / 'status.json', dict(stage='prepared', stages={}, commands=[], created=now()))
    print(json.dumps(dict(run_dir=str(run), prepared=True, computation_started=False), ensure_ascii=False, indent=2))


class Workflow:
    def __init__(self, run):
        self.root = Path(run).expanduser().resolve()
        self.case = read_json(self.root / 'case.json')
        validate_case(self.case)
        self.preparation = read_json(self.root / 'preparation.json')
        self.state = read_json(self.root / 'status.json')
        self.runtime = self.root / 'runtime'
        self.names = [t['name'] for t in self.case['tracks']]
        self.env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
            PYTHONPATH=str(self.runtime/'original'))

    def save(self):
        self.state['updated'] = now()
        write_json(self.root/'status.json', self.state)

    def check_immutable(self):
        runtime_check(self.runtime)
        if sha(self.root/'case.json') != self.preparation['case_sha256']:
            raise ValueError('Prepared case was changed; create a new experiment')
        for r in self.preparation['inputs']:
            if sha(r['copy']) != r['sha256']:
                raise ValueError('Prepared input changed: ' + r['copy'])
        for name, digest in self.state.get('preprocessed_hashes', {}).items():
            if sha(self.root/name) != digest:
                raise ValueError('Preprocessed grid changed: ' + name)
        native_digest = self.state.get('native_vcm_sha256')
        if native_digest and sha(self.root/'covariance/native_manifest.json') != native_digest:
            raise ValueError('Native-grid VCM manifest changed')
        for name, digest in self.preparation['helper_hashes'].items():
            if sha(SKILL/'scripts'/name) != digest:
                raise ValueError('Workflow helper changed since preparation: ' + name)

    @contextlib.contextmanager
    def lock(self):
        lock = self.root/'.workflow.lock'
        try:
            handle = lock.open('x', encoding='utf-8')
        except FileExistsError:
            record = read_json(lock)
            alive = True
            if record.get('host') == socket.gethostname():
                try: os.kill(record['pid'], 0)
                except ProcessLookupError: alive = False
            if alive:
                raise RuntimeError('Another workflow may be active; inspect .workflow.lock and process before retrying')
            lock.unlink(); handle = lock.open('x', encoding='utf-8')
        with handle:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname(), created=now()), handle)
        try:
            self.check_immutable()
            yield
        finally:
            lock.unlink(missing_ok=True)

    def command(self, args, log):
        command = [sys.executable, '-u', *map(str, args)]
        record = dict(command=command, log='logs/'+log, started=now())
        self.state['commands'].append(record)
        with (self.root/'logs'/log).open('w', encoding='utf-8') as stream:
            child = subprocess.Popen(command, cwd=self.root, env=self.env, stdout=stream, stderr=subprocess.STDOUT)
            record['pid'] = child.pid; self.save()
            try: record['returncode'] = child.wait()
            except BaseException:
                child.terminate(); child.wait(); raise
        record['finished'] = now(); self.save()
        if record['returncode'] != 0:
            raise RuntimeError('Program failed; see ' + record['log'])
        print('DONE', log, flush=True)

    def original(self, name): return self.runtime/'original'/name

    def write(self, name, value): write_json(self.root/name, value)

    def stage(self, name):
        if self.state['stages'].get(name, {}).get('state') == 'complete':
            print('ALREADY_COMPLETE', name, flush=True); return
        ix = STAGES.index(name)
        if ix and self.state['stages'].get(STAGES[ix-1], {}).get('state') != 'complete':
            raise RuntimeError('Complete the preceding stage first: ' + STAGES[ix-1])
        if ix > STAGES.index('preview'):
            from preinvert_review import apply_resolved_rake
            apply_resolved_rake(self.root, self.case)
        self.state.update(stage=name)
        self.state['stages'][name] = dict(state='running', started=now()); self.save()
        try:
            getattr(self, name)()
            self.state['stages'][name].update(state='complete', finished=now())
            self.state['stage'] = 'complete' if name == STAGES[-1] else name+'_complete'
            self.save()
        except BaseException:
            self.state['stages'][name].update(state='failed', error=traceback.format_exc(), finished=now())
            self.state['stage'] = 'failed'; self.save(); raise

    def preprocess(self):
        self.command([SKILL/'scripts/preprocess_grids.py', '--run-dir', self.root], 'preprocess.log')
        self.state['preprocessed_hashes'] = {
            str(p.relative_to(self.root)): sha(p)
            for directory in ('data', 'preprocessing/vcm') for p in (self.root/directory).glob('*') if p.is_file()}

    def covariance(self):
        self.command([SKILL/'scripts/bayesian_workflow.py', 'covariance', '--run-dir', self.root],
                     'covariance.log')
        self.state['native_vcm_sha256'] = sha(self.root/'covariance/native_manifest.json')

    def preview(self):
        self.command([SKILL/'scripts/preinvert_review.py', '--run-dir', self.root], 'preview.log')

    def downsample(self):
        c, s = self.case, self.case['sampling']
        configs = []
        for t in c['tracks']:
            n = t['name']; cfg = self.root/'configs'/f'dsm_{n}.cfg'
            self.command([self.original('gen_psdsmcfg.py'), self.root/'data'/f'{n}.phs.grd',
                '--inc', self.root/'data'/f'{n}.inc.grd', '--azi', self.root/'data'/f'{n}.azi.grd',
                '--alg', s['algorithm'], '--minb', s['min_block'], '--maxb', s['max_block'],
                '--minvar', s['split_variance'], '--maxvar', s['reject_variance'], '--fractor', s['minimum_valid_fraction'],
                '--zone', 'UTM'+c['utm_zone'], '--lookingdir', c['looking_direction'],
                '--outname', n, '--outdir', self.root/'inp', '-o', cfg], f'dsm_generator_{n}.log')
            text = cfg.read_text(encoding='utf-8')
            if s['algorithm']=='UNIFORM':
                sr=s.get('stride_rows',s['min_block']);sc=s.get('stride_columns',sr)
                offsets=t.get('sampling_offset_pixels',s.get('offset_pixels',[sr//2,sc//2]))
                text='# Uniform stride rows\n'+str(sr)+'\n# Uniform stride columns\n'+str(sc)+'\n# Uniform offset row\n'+str(offsets[0])+'\n# Uniform offset column\n'+str(offsets[1])+'\n'+text
                cfg.write_text(text,encoding='utf-8')
            self.command([self.original('pdsm.py'),cfg],f'downsample_{n}.log')
            configs.append(dict(track=n,config=str(cfg),sha256=sha(cfg)))
        self.write('configs/downsample_manifest.json',dict(algorithm=s['algorithm'],per_track=configs,
            reason='Tracks may have distinct native-lattice offsets; execute individual configs'))
        # Each track was sampled with its own explicit stride offset above.
        import numpy as np
        samples = []
        for t in c['tracks']:
            hits = list((self.root/'inp').glob(f"{t['name']}_*_UTM_{c['utm_zone']}.inp"))
            if len(hits) != 1: raise RuntimeError('Expected one actual sampled input for ' + t['name'])
            data = np.loadtxt(hits[0], ndmin=2)
            if not len(data) or not np.isfinite(data).all() or not np.allclose(np.linalg.norm(data[:, 3:6], axis=1), 1, atol=1e-7):
                raise ValueError('Invalid sampled data/LOS vectors: ' + t['name'])
            expected = t.get('expected_samples')
            samples.append(dict(track=t['name'], path=str(hits[0]), points=len(data),
                expected_points=expected, matches_reference=expected is None or expected == len(data)))
        self.write('analysis/sampling.json', dict(requested_algorithm=s['algorithm'], actual_cli_algorithm=s['algorithm'],total_points=sum(r['points'] for r in samples), samples=samples))

    def uniform_config(self):
        c, u = self.case, self.case['uniform']; cfg = self.root/'configs/uniform.cfg'
        samples = read_json(self.root/'analysis/sampling.json')['samples']
        self.command([self.original('gen_psokinvcfg.py'), cfg, '--inp', *[r['path'] for r in samples],
            '--zone', c['utm_zone'], '--lamda', c['lambda_pa'], '--myu', c['mu_pa'],
            '--particles', u['particles'], '--restarts', u['restarts'], '--psoiter', u['pso_iterations'],
            '--disofparts', u['particle_distance_stop'], '--simplexiter', u['simplex_iterations'],
            '--rake', *u['rake_basis_deg'], '--mw', *u['magnitude_range'],
            '--out-simp', 'Event.simp', '--out-mat', 'Event.mat'], 'uniform_generator.log')
        lines = cfg.read_text(encoding='utf-8').splitlines()
        for i, line in enumerate(lines):
            if ' f(1,' in line:
                tok = line.split(); j = int(tok[4].split(',')[1].split(')')[0])-1
                a, lo, hi = u['geometry'][GEOMETRY[j]]
                if GEOMETRY[j] == 'strike':
                    a, lo, hi = strike_search_bounds((a, lo, hi))
                lines[i] = f'{a:.12g} {lo:.12g} {hi:.12g} 1 {tok[4]} {tok[5]}'
            elif any(r['path'] in line for r in samples):
                tok = line.split(); tok[1:4] = ['0', '0', '0']; lines[i] = ' '.join(tok)
            elif 'RakeCons' in line:
                # The two boundary directions span the short arc with nonnegative slip coefficients.
                rake_start, rake_end = u['rake_basis_deg']
                rake_initial = u.get('rake_initial_deg', rake_midpoint(u['rake_basis_deg']))
                lines[i] = f'{rake_initial} {rake_start} {rake_end} 1 RakeCons Rake(degree)'
        cfg.write_text('\n'.join(lines)+'\n', encoding='utf-8')
        return cfg

    def uniform(self):
        import numpy as np

        u = self.case['uniform']
        self.uniform_config()
        adapter = SKILL/'scripts/bayesian_workflow.py'
        self.command([adapter, 'bind-vcm', '--run-dir', self.root], 'bind_vcm.log')
        cfg = self.root/'covariance/geometry.cfg'
        children=[]; streams=[]; jobs=[]
        try:
            for i, seed in enumerate(u['seeds']):
                warm = bool(u.get('warm_start_simp')) and i == len(u['seeds'])-1
                dest = self.root/'uniform_searches'/f'search_{i+1}'; dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cfg, dest/'geometry.cfg')
                initial = [u['geometry'][key][0] for key in GEOMETRY]
                if warm:
                    initial = np.loadtxt(self.root/'configs/warm_start.simp', ndmin=2)[0, :7]
                _, strike_lower, strike_upper = strike_search_bounds(u['geometry']['strike'])
                initial[2] = strike_search_angle(initial[2], strike_lower, strike_upper)
                if not strike_lower <= initial[2] <= strike_upper:
                    initial[2] = strike_search_bounds(u['geometry']['strike'])[0]
                np.savetxt(dest/'initialONE.inp', initial)
                command = [sys.executable, '-u', str(adapter), 'pso', '--run-dir', str(self.root),
                    '--search-dir', str(dest), '--seed', str(seed), '--batch', str(u['batch'])]
                stream = (self.root/'logs'/f'uniform_{i+1}.log').open('w'); streams.append(stream)
                child = subprocess.Popen(command, cwd=dest, env=self.env, stdout=stream, stderr=subprocess.STDOUT); children.append(child)
                job = dict(search=i+1, seed=seed, warm_start=warm, command=command, pid=child.pid, returncode=None,
                           folder=str(dest), log=f'logs/uniform_{i+1}.log')
                jobs.append(job); self.state['commands'].append(job)
            while True:
                for job, child in zip(jobs, children): job['returncode'] = child.poll()
                self.save()
                if all(child.returncode is not None for child in children): break
                time.sleep(5)
            if any(child.returncode != 0 for child in children): raise RuntimeError('Uniform search failed; inspect its log')
        finally:
            for child in children:
                if child.poll() is None: child.terminate(); child.wait()
            for stream in streams: stream.close()
        candidates=[]; models=[]
        points = read_json(self.root/'covariance/manifest.json')['points']
        for job in jobs:
            with np.load(Path(job['folder'])/'result/Event_summary.npz') as z:
                for i,f in enumerate(z['outfpara']):
                    chi2 = float(z['objective'][i])**2
                    if not math.isfinite(chi2):
                        raise ValueError('PSO search produced a non-finite weighted objective')
                    candidates.append(dict(search=job['search'], seed=job['seed'], restart=i+1,
                        weighted_chi2=chi2, weighted_subset_points=points, subset_rms_m=float(z['outstd'][i,0])))
                    models.append(f)
        selected = min(range(len(candidates)), key=lambda i: candidates[i]['weighted_chi2'])
        f = models[selected]
        sys.path.insert(0, str(self.runtime/'original'))
        from psmest import oksargreen
        samples = read_json(self.root/'analysis/sampling.json')['samples']
        data = np.vstack([np.loadtxt(row['path'], ndmin=2) for row in samples])
        alpha = self.case['lambda_pa'] / (self.case['lambda_pa'] + self.case['mu_pa'])
        pred = oksargreen(f, data, alpha) @ f[0, 7:9]
        rms = float(np.sqrt(np.mean((data[:, 2] - pred)**2)))
        self.write('uniform/candidates.json',candidates)
        self.save_uniform('pso', f, dict(candidates[selected], rms_m=rms, fault_only_rms_m=rms,
            model_source='VCM-weighted PSO + simplex', rake_flag=1))

    def save_uniform(self, branch, f, info):
        import numpy as np
        # Export with the original utility; no modified module enters this process.
        sys.path.insert(0,str(self.runtime/'original')); import psmest as original
        folder = self.root/'uniform'/branch
        folder.mkdir(exist_ok=True)
        original.export_simp(f, str(folder/'best_uniform.simp'), self.case['utm_zone'])
        np.save(folder/'best_uniform_full_precision.npy', f)
        row=f[0]; slip=np.hypot(row[7],row[8]); mo=float(np.sum(self.case['mu_pa']*f[:,5]*f[:,6]*1e6*np.hypot(f[:,7],f[:,8])))
        near=[]
        for i,n in enumerate(GEOMETRY):
            _, lo, hi = self.case['uniform']['geometry'][n]
            angle = row[i]
            if n == 'strike':
                _, lo, hi = strike_search_bounds((angle, lo, hi))
                angle = strike_search_angle(angle, lo, hi)
            q = (angle - lo) / (hi - lo)
            if q<.02 or q>.98:near.append(n)
        info.update(strike_deg=float(row[2]),dip_deg=float(row[3]),top_depth_km=float(row[4]),width_km=float(row[5]),length_km=float(row[6]),
            slip_m=float(slip),rake_deg=float(np.degrees(np.arctan2(row[8],row[7]))),moment_nm=mo,mw=float((np.log10(mo)-9.1)/1.5) if mo>0 else None,near_bounds=near,background_mode='disabled',background_estimated=False)
        self.write(f'uniform/{branch}/best_uniform.json', info)

    def bayesian(self):
        import numpy as np

        self.command([SKILL/'scripts/bayesian_workflow.py', 'sample', '--run-dir', self.root],
                     'bayesian.log')
        result = read_json(self.root/'bayesian/result.json')
        f = np.load(self.root/'bayesian/map_full_precision.npy')
        self.save_uniform('bayes', f, dict(rms_m=result['full_sample_rms_m'],
            fault_only_rms_m=result['full_sample_rms_m'], model_source='VCM profile-likelihood MAP',
            rake_flag=1, bayesian_converged=result['diagnostics']['converged'],
            weighted_subset_points=result['subset_points'], weighted_chi2=result['weighted_chi2']))

    def distributed(self):
        import numpy as np

        self.write('analysis/background_policy.json', dict(mode='disabled',
            additional_plane_subtracted=False, background_reestimated=False,
            observations=self.case['data_preparation']))
        template_path = self.root/'configs/slip_template.cfg'
        self.command([self.original('gen_smcfg.py'), template_path], 'slip_generator.log')
        template = template_path.read_text(encoding='utf-8')
        samples = read_json(self.root/'analysis/sampling.json')['samples']
        sampled = np.vstack([np.loadtxt(row['path'], ndmin=2) for row in samples])
        results = {branch: self.distributed_for(branch, template, sampled) for branch in BRANCHES}
        self.save_distributed_selection(results, len(sampled))

    def save_distributed_selection(self, results, observation_count):
        winner = min(BRANCHES, key=lambda branch: results[branch]['rms_m'])
        for name in ('best_distributed.simp', 'SMEST_selected.npz'):
            shutil.copy2(self.root/'distributed'/winner/name, self.root/'distributed'/name)
        self.write('distributed/best_distributed.json', results[winner])
        self.write('analysis/mesh.json', read_json(self.root/'distributed'/winner/'mesh.json'))
        self.write('distributed/selection.json', dict(selected_branch=winner, branches=results,
            observations=observation_count,
            selection_rule='Lower unweighted sampled LOS RMS of the two selected branch models; PSO on an exact tie'))
        print(f'Selected distributed geometry: {winner}, RMS={results[winner]["rms_m"]*100:.6f} cm',
              flush=True)

    def distributed_for(self, branch, template, sampled):
        import numpy as np

        c, d = self.case, self.case['distributed']
        uniform_dir = self.root/'uniform'/branch
        output = self.root/'distributed'/branch
        output.mkdir(exist_ok=True)
        u = read_json(uniform_dir/'best_uniform.json')
        mesh = select_mesh(u, d)
        patch, length, width = mesh['patch_km'], mesh['length_km'], mesh['width_km']
        write_json(output/'mesh.json', mesh)
        jobs = []
        write_json(output/'smoothing_comparison.json', jobs)
        for alpha in d['alphas']:
            cfg = output/f'slip_alpha_{alpha:g}.cfg'; text = template
            for marker,value in {
                '# Uniform Model MAT ,OKSAR or PSOKSAR':str(uniform_dir/'best_uniform.simp'),
                '# Uniform Inversion CFG':str(self.root/'configs/uniform.cfg'),
                '# Distributed Model WIDTH(km)  (full along-dip extent of the plane)':width,
                '# Distributed Model LENGTH(km)  (full along-strike extent)':length,
                '# Distributed Model PatchSize(W)':patch,'# Distributed Model PatchSize(L)':patch,
                '# Distributed Model Topdepth(km)':d['top_depth_km'],'# Smoothing Wight Parameter':f'{alpha} {alpha} 1',
                '# Sensitivity analysis for smoothing':0,'# the boundary for maxima slip over the fault plane':d['max_slip_basis_m'],
                '# Boundary zero constraints: default, R L U B; 0 Yes,1 No':' '.join(map(str,d['boundary_flags_R_L_U_B'])),
                '# If we constrain the rake angle in DSM inversion ...':f"1 {u['rake_deg']-d['rake_half_range_deg']:.6f} {u['rake_deg']+d['rake_half_range_deg']:.6f}",
                '# Eastic Property: ALP, 0.5 in default':c['lambda_pa']/(c['lambda_pa']+c['mu_pa'])}.items():text=replace_next(text,marker,value)
            cfg.write_text(text,encoding='utf-8');self.command([self.original('psmest.py'),cfg],f'slip_{branch}_alpha_{alpha:g}.log')
            folder = cfg.parent/cfg.stem
            with np.load(folder/'SMEST.npz') as z:
                f = z['disf'].copy()
                f[:, 7:10] = z['dismodel'][:, :, 0]
                pred = z['osim'][:, 0]
                if not np.array_equal(z['input'], sampled):
                    raise ValueError(f'{branch}, alpha={alpha:g}: sampled observations differ from baseline')
                if not np.isfinite(f).all() or not np.isfinite(pred).all():
                    raise ValueError(f'{branch}, alpha={alpha:g}: nonfinite distributed result')
                if len(f) != mesh['patches']:
                    raise ValueError(f"{branch}: expected {mesh['patches']} patches, got {len(f)}")
                slip = np.hypot(f[:, 7], f[:, 8])
                mo = float(np.sum(c['mu_pa']*f[:, 5]*f[:, 6]*1e6*slip))
                rms = float(np.sqrt(np.mean((sampled[:, 2]-pred)**2)))
                jobs.append(dict(alpha=alpha, result=str(folder.relative_to(self.root)),
                    rms_m=rms, roughness=float(z['smest'][0, 2]), patches=len(f),
                    max_slip_m=float(slip.max()), moment_nm=mo,
                    mw=float((np.log10(mo)-9.1)/1.5) if mo>0 else None))
            write_json(output/'smoothing_comparison.json', jobs)
        return self.save_distributed_branch(branch, jobs)

    def save_distributed_branch(self, branch, jobs):
        import numpy as np

        c = self.case
        output = self.root/'distributed'/branch
        best = dict(select_smoothing(jobs),
                    branch=branch, background_mode='disabled', additional_background_subtracted=False)
        for src,dst in [('SMEST.simp','best_distributed.simp'),('SMEST.npz','SMEST_selected.npz')]:shutil.copy2(self.root/best['result']/src,output/dst)
        sys.path.insert(0,str(self.runtime/'original'));import pokada_cupy as O
        z=np.load(output/'SMEST_selected.npz');f=z['disf'].copy();f[:,7:10]=z['dismodel'][:,:,0];data=z['input'];pred=np.zeros(len(data))
        for row in f:
            e,n,up=O.dc2dtodis(row,data[:,0],data[:,1],c['lambda_pa']/(c['lambda_pa']+c['mu_pa']));pred+=e*data[:,3]+n*data[:,4]+up*data[:,5]
        error=float(np.max(np.abs(pred-z['osim'][:,0])))
        if error>1e-7:raise AssertionError('Saved distributed predictions do not match independent patch sum')
        best['forward_verification_max_difference_m'] = error
        write_json(output/'best_distributed.json', best)
        return best

    def finalize(self):
        self.check_immutable()

    def forward(self):
        for model in FIT_MODELS:
            kind, branch = model.split('_')
            simp = self.root/kind/branch/f'best_{kind}.simp'
            dest = self.root/'forward'/model
            dest.mkdir(exist_ok=True)
            for n in self.names:
                self.command([self.original('py_insarfitting_LOSSIM.py'),self.root/'data'/f'{n}.phs.grd',simp,
                    '-lookingdir',self.case['looking_direction'],'-wavelength',self.case['wavelength_m'],
                    '-incfile',self.root/'data'/f'{n}.inc.grd','-azifile',self.root/'data'/f'{n}.azi.grd',
                    '-outsim',dest/f'{n}_SIM.grd','-alp',self.case['lambda_pa']/(self.case['lambda_pa']+self.case['mu_pa']),'-fp64'],f'forward_{model}_{n}.log')

    def report(self):
        self.command([SKILL/'scripts/render_results.py','--run-dir',self.root],'report.log')
        self.check_immutable()
        qa=read_json(self.root/'analysis/qa.json');qa['runtime_hashes_unchanged']=True;qa['prepared_inputs_unchanged']=True
        qa['source_inputs_unchanged']=all(Path(r['source']).is_file() and sha(r['source'])==r['sha256'] for r in self.preparation['inputs'])
        self.write('analysis/qa.json',qa)


def main():
    from workflow_options import add_cut_argument, add_nodal_plane_argument

    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='action',required=True)
    for action in ['inspect','prepare']:
        cmd=sub.add_parser(action);cmd.add_argument('--case',required=True);cmd.add_argument('--data-root');cmd.add_argument('--warm-start')
        cmd.add_argument('--preprocessing', choices=['longwave', 'prepared'])
        add_cut_argument(cmd)
        cmd.add_argument('--gcmt-dir')
        cmd.add_argument('--usgs-dir')
        if action=='prepare':cmd.add_argument('--run-dir',required=True)
    for action in ['run','stage','status']:
        cmd=sub.add_parser(action);cmd.add_argument('--run-dir',required=True)
        if action=='stage':cmd.add_argument('--name',choices=STAGES,required=True)
        if action=='run':cmd.add_argument('--through',choices=STAGES,default=STAGES[-1])
    choice = sub.add_parser('select-rake')
    choice.add_argument('--run-dir', required=True)
    add_nodal_plane_argument(choice, required=True)
    args=ap.parse_args()
    if args.action=='inspect':return inspect(args)
    if args.action=='prepare':return prepare(args)
    if args.action=='status':print(json.dumps(read_json(Path(args.run_dir)/'status.json'),ensure_ascii=False,indent=2));return
    flow=Workflow(args.run_dir)
    with flow.lock():
        if args.action == 'select-rake':
            from preinvert_review import choose_rake
            if flow.state['stages'].get('preview', {}).get('state') != 'complete':
                raise ValueError('Complete the preview stage before choosing a nodal plane')
            if 'downsample' in flow.state['stages']:
                raise ValueError('A nodal plane must be chosen before downsampling starts')
            return choose_rake(flow.root, args.nodal_plane)
        for name in STAGES[:STAGES.index(args.through)+1] if args.action=='run' else [args.name]:
            flow.stage(name)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);sys.exit(1)
