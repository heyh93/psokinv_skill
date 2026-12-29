#!/usr/bin/env python3
"""Run the PSOKINV workflow and show stage progress in the terminal."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'scripts'))
from psokinv_workflow import BRANCHES, FIT_MODELS, STAGES
from export_results import export_results
from preinvert_review import review_text, usable_planes
from workflow_options import add_cut_argument, add_nodal_plane_argument, nodal_plane_option

WORKFLOW = ROOT/'scripts/psokinv_workflow.py'
REVIEW = ROOT/'scripts/preinvert_review.py'
EXAMPLE = ROOT/'assets/examples/20180825/case.json'
LABELS = {
    'preprocess': 'Deformation detection and preprocessing',
    'covariance': 'Native-grid VCM estimation',
    'preview': 'Pre-inversion LOS and rake reference',
    'downsample': 'Downsampling by track',
    'uniform': 'VCM-weighted PSO uniform-slip inversion',
    'bayesian': 'Bayesian geometry inversion',
    'distributed': 'Subfault sizing and smoothing search',
    'forward': 'LOS forward modeling',
    'report': 'Grid residuals, maps, and report',
    'finalize': 'Input and result verification',
}


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return default


def stage_detail(stage, root, status, case):
    commands = status['commands']
    tracks = len(case['tracks'])
    completed = {c['log'] for c in commands if c.get('returncode') == 0}
    if stage == 'downsample':
        done = sum(log.startswith('logs/downsample_') for log in completed)
        return f'{done}/{tracks} tracks complete'
    if stage == 'uniform':
        if 'logs/bind_vcm.log' not in completed:
            return 'Binding covariance to the shared geometry samples'
        done = sum(log.startswith('logs/uniform_') and log != 'logs/uniform_generator.log'
                   for log in completed)
        return f'{done}/{len(case["uniform"]["seeds"])} PSO searches complete'
    if stage == 'bayesian':
        seeds = case['bayesian'].get('seeds', [20261208, 20261209])
        folder = root/'bayesian'
        complete = sum((folder/f'ensemble_{seed}.npz').is_file() for seed in seeds)
        if complete == len(seeds):
            return f'{complete}/{len(seeds)} ensembles complete'
        progress = read_json(folder/'progress.json')
        if progress:
            group = seeds.index(progress['seed'])+1
            return f'Ensemble {group}/{len(seeds)}, step {progress["step"]:,}/{progress["total"]:,}'
        return 'Finding an initial MAP estimate'
    if stage == 'distributed':
        total = len(case['distributed']['alphas'])
        return ', '.join(
            f'{branch.upper()} {len(read_json(root/"distributed"/branch/"smoothing_comparison.json", []))}/{total} smoothing weights'
            for branch in BRANCHES)
    if stage == 'forward':
        done = sum(log.startswith('logs/forward_') for log in completed)
        return f'{done}/{len(FIT_MODELS)*tracks} model and track combinations complete'
    return ''


def monitor(run, process, progress_message):
    case = read_json(run/'case.json')
    printed = {}
    last_detail = None
    last_update = time.monotonic()
    while True:
        code = process.poll()
        status = read_json(run/'status.json')
        for i, stage in enumerate(STAGES, 1):
            state = status['stages'].get(stage, {}).get('state')
            if not state or printed.get(stage) == state:
                continue
            label = LABELS[stage]
            if stage == 'preprocess':
                pre = case['preprocessing']
                if pre['mode'] == 'prepared':
                    label = 'Use prepared grids'
                if pre.get('cut', 'auto') != 'n':
                    label += ' and crop'
            tag = {'running': 'Running', 'complete': 'Complete', 'failed': 'Failed'}[state]
            detail = ''
            if state == 'complete':
                detail = stage_detail(stage, run, status, case)
            suffix = f' ({detail})' if detail else ''
            progress_message(f'[{i}/{len(STAGES)}] {label} - {tag}{suffix}')
            printed[stage] = state
            last_update = time.monotonic()
        current = status['stage']
        if status['stages'].get(current, {}).get('state') == 'running':
            detail = stage_detail(current, run, status, case)
            if detail and (current, detail) != last_detail:
                progress_message(f'  {detail}')
                last_detail = (current, detail)
                last_update = time.monotonic()
            elif time.monotonic()-last_update >= 30:
                progress_message(f'  {LABELS[current]} is still running')
                last_update = time.monotonic()
        if code is not None:
            return code, status
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, help='Case JSON (default: bundled 2018-08-25 example)')
    parser.add_argument('--run-dir', type=Path, help='Results directory (use the same path with --resume)')
    parser.add_argument('--resume', action='store_true', help='Resume a previously prepared experiment')
    add_cut_argument(parser)
    parser.add_argument('--preprocess-only', action='store_true', help='Stop after the LOS and GCMT review')
    add_nodal_plane_argument(parser)
    args = parser.parse_args()
    if args.resume and (args.run_dir is None or args.case is not None or args.cut is not None):
        parser.error('--resume requires --run-dir and uses the saved case and crop')
    destination = (args.run_dir or Path.home()/'psokinv_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).expanduser().resolve()
    run = destination.with_name(destination.name + '.work')
    env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    base = [sys.executable, '-u', str(WORKFLOW)]
    if args.resume:
        if destination.exists():
            provenance = read_json(destination/'analysis/reference_provenance.json', {})
            if provenance.get('run') == str(run) and (destination/'REPORT.md').is_file():
                print(f'Run already complete\nReport {destination/"REPORT.md"}', flush=True)
                return 0
            parser.error(f'Results path already exists: {destination}')
        if not (run/'preparation.json').is_file():
            parser.error(f'No prepared experiment in {run}. Use the original skill version for older runs.')
        initial_message = f'Resuming experiment\n{run}'
        print(initial_message, flush=True)
    else:
        if destination.exists() or run.exists() or any(char.isspace() for char in str(run)):
            parser.error(f'Choose a new results path without spaces: {destination}')
        case = (args.case or EXAMPLE).expanduser().resolve()
        initial_message = f'Checking inputs and preparing the run directory\n{run}'
        print(initial_message, flush=True)
        for action, extra in [('inspect', []), ('prepare', ['--run-dir', str(run)])]:
            cut = args.cut
            if isinstance(cut, list):
                west, south, east, north = cut
                cut = ','.join(map(str, (west, east, south, north)))
            cut_args = [] if cut is None else [f'--cut={cut}']
            result = subprocess.run(base+[action, '--case', str(case), *cut_args, *extra], env=env,
                                    capture_output=True, text=True, encoding='utf-8')
            if result.returncode:
                print(result.stdout+result.stderr, file=sys.stderr)
                return result.returncode
    output = run/'workflow.log'
    with output.open('a', encoding='utf-8') as log, (run/'terminal.log').open('a', encoding='utf-8') as terminal:
        print(initial_message, file=terminal, flush=True)

        def progress_message(message):
            print(message, flush=True)
            print(message, file=terminal, flush=True)

        status = read_json(run/'status.json')
        if status['stages'].get('preview', {}).get('state') != 'complete':
            with subprocess.Popen(base+['run','--run-dir',str(run),'--through','preview'], env=env,
                                  stdout=log, stderr=subprocess.STDOUT) as process:
                code, status = monitor(run, process, progress_message)
            if code:
                progress_message(f'Preprocessing stopped. See {output} and {run/"logs"}.')
                return code
        review = read_json(run/'analysis/rake_reference.json')
        progress_message(review_text(run, review))
        if sys.platform in ('win32', 'darwin') or os.environ.get('DISPLAY'):
            try:
                subprocess.Popen([sys.executable, str(REVIEW), '--run-dir', str(run), '--show-los'],
                                 env=env, stdin=subprocess.DEVNULL)
            except OSError as exc:
                progress_message(f'Could not open the LOS window ({exc}). Use the saved PNG.')
        else:
            progress_message('No graphical display in this session. Open the saved LOS PNG or use SSH X11 forwarding.')
        if args.preprocess_only:
            progress_message(f'Preview complete. Continue with --resume --run-dir {destination}.')
            return 0
        planes = usable_planes(review)
        selection = read_json(run/'analysis/rake_selection.json', {})
        plane = args.nodal_plane or selection.get('nodal_plane') or review.get('requested_plane')
        allowed = {*planes, 'none'}
        while planes and plane not in allowed:
            if not sys.stdin.isatty():
                progress_message(f'Resume with --run-dir {destination} --resume --nodal-plane NP1, NP2 or None.')
                return 0
            try:
                plane = nodal_plane_option(input('Select GCMT nodal plane（NP1/NP2/None）：').strip())
            except argparse.ArgumentTypeError as exc:
                progress_message(str(exc))
            except EOFError:
                progress_message(f'Resume with --run-dir {destination} --resume --nodal-plane NP1, NP2 or None.')
                return 0
        if review['mode'] == 'gcmt' and plane in allowed and selection.get('nodal_plane') != plane:
            check = subprocess.run(base+['select-rake','--run-dir',str(run),'--nodal-plane',str(plane)], env=env)
            if check.returncode:
                return check.returncode
        if review['mode'] == 'gcmt' and plane == 'none':
            progress_message('GCMT reference: None. Using full strike [0°, 360°] and rake [-180°, 180°] ranges.')
        with subprocess.Popen(base+['run','--run-dir',str(run)], env=env,
                              stdout=log, stderr=subprocess.STDOUT) as process:
            code, status = monitor(run, process, progress_message)
        if code:
            progress_message(f'Run stopped. See the workflow log {output} and stage logs in {run/"logs"}.')
            return code
        if status['stage'] != 'complete' or not (run/'REPORT.md').is_file():
            progress_message(f'The final report is missing. See {output}.')
            return 1
        posterior = read_json(run/'bayesian/result.json')
        if not posterior['diagnostics']['converged']:
            progress_message('Bayesian sampling did not pass the mixing diagnostics. Treat posterior intervals as exploratory.')
        result = read_json(run/'distributed/selection.json')
        winner = result['selected_branch']
        label = {'pso': 'PSO', 'bayes': 'Bayesian MAP'}[winner]
        rms = result['branches'][winner]['rms_m'] * 100
        progress_message(f'Selected slip model - {label}, sampled LOS RMS {rms:.6f} cm')
    try:
        export_results(run, destination)
    except (OSError, ValueError) as exc:
        print(f'Could not publish results: {exc}. Resume with --run-dir {destination}.', file=sys.stderr)
        return 1
    print(f'Run complete\nReport {destination/"REPORT.md"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
