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

WORKFLOW = ROOT/'scripts/psokinv_workflow.py'
EXAMPLE = ROOT/'assets/examples/20180825/case.json'
LABELS = {
    'preprocess': 'Long-wave correction',
    'covariance': 'Native-grid VCM estimation',
    'downsample': 'Downsampling by track',
    'uniform': 'PSO uniform-slip inversion',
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
        return 'Building the sample covariance matrix and finding an initial MAP estimate'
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
                if pre.get('cut') == 'y':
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
    args = parser.parse_args()
    if args.resume and (args.run_dir is None or args.case is not None):
        parser.error('--resume requires --run-dir and uses the saved case')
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
            result = subprocess.run(base+[action, '--case', str(case), *extra], env=env,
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
