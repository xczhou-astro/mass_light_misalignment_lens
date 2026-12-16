#!/usr/bin/env python3
"""Sequential TNG disk pipeline: reuse one worker briefly, then recycle it.

Upload beside tng_single_subhalo_mge.py; this file can be renamed analyze.py.
Scientific settings match the previous single-object pipeline. No parallel
particle fits, JSON files, or per-subhalo output directories are created.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback


def _batch_worker(connection, ids, kwargs, rss_limit_mb):
    """Reuse the small reader index/JIT cache within a bounded sequence of IDs."""
    os.environ['MPLBACKEND'] = 'Agg'
    # Set before importing NumPy/SciPy in this spawned interpreter.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    try:
        from tng_single_subhalo_mge import Settings, analyze_subhalo
        kwargs = dict(kwargs, settings=Settings(**kwargs['settings']), raise_on_error=False)
        for sid in ids:
            started = time.perf_counter()
            result = analyze_subhalo(sid, **kwargs)
            rss = result.get('memory_cleanup', {}).get('rss_after_mb')
            recycle = rss is not None and rss >= rss_limit_mb
            # Do not transfer full fit arrays, tracebacks or map data to parent.
            compact = {key: result.get(key) for key in (
                'subhalo_id', 'snapshot', 'status', 'stage', 'error',
                'delta_pa_raw_deg', 'delta_pa_deg', 'q_light', 'q_mass', 'selected',
                'elapsed_s', 'timings_s')}
            compact.update(skipped=False, worker_pid=os.getpid(), worker_rss_mb=rss,
                           task_wall_s=time.perf_counter()-started, recycle_worker=recycle)
            connection.send(dict(record=compact))
            del result
            if recycle:
                break
    except BaseException as error:
        connection.send(dict(error=f'{type(error).__name__}: {error}',
            traceback=traceback.format_exc(), interrupted=isinstance(error, KeyboardInterrupt)))
    finally:
        connection.close()


def completed_ids(path, snapshot):
    """Caller-owned resume: latest complete row per ID, read ONCE per pipeline.

    Ignore incomplete final lines. Different science settings require a new
    catalog/output directory, or explicit resume=False in this outer driver.
    """
    import fcntl
    try:
        handle = Path(path).open('rb')
    except FileNotFoundError:
        return set()
    latest = {}
    with handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        header = handle.readline()
        if not header:
            return set()
        if not header.endswith(b'\n'):
            raise ValueError(f'Incomplete catalog header: {path}')
        fields = next(csv.reader([header.decode('utf-8').rstrip()]))
        if not {'subhalo_id','snapshot','status'}.issubset(fields):
            raise ValueError(f'Missing resume columns in catalog: {path}')
        for line in handle:
            if not line.endswith(b'\n'):
                break
            values = next(csv.reader([line.decode('utf-8')]))
            if len(values) != len(fields):
                raise ValueError(f'Malformed complete row in catalog: {path}')
            row = dict(zip(fields, values))
            if int(row['snapshot']) == snapshot:
                latest[int(row['subhalo_id'])] = (row['status'], row.get('stage', 'complete'))
    return {sid for sid,(status,stage) in latest.items() if status in ('ok','review') and stage=='complete'}


def iter_results(subhalo_ids, *, settings, output_dir='edgeon_single_disk_snap039',
                 base='sims.TNG/TNG50-1/output', catalog_path=None, offsets_path=None,
                 tasks_per_worker=10, rss_limit_mb=6000., resume=True, verbose=False):
    """Yield compact records; recycle after N actual tasks or post-task RSS limit.

    Completed CSV measurements are skipped in the parent before workers start.
    Failed worker/process errors raise; already committed CSV rows survive.
    The RSS threshold is checked after each fit, not a hard per-fit memory cap.
    """
    if isinstance(tasks_per_worker, bool) or not isinstance(tasks_per_worker, int) or tasks_per_worker < 1:
        raise ValueError('tasks_per_worker must be a positive integer')
    if not 0 < rss_limit_mb < float('inf'):
        raise ValueError('rss_limit_mb must be finite and positive')
    settings.validate()
    common = dict(settings=settings, output_dir=str(output_dir), base=str(base),
        catalog_path=str(catalog_path) if catalog_path else None,
        offsets_path=str(offsets_path) if offsets_path else None,
        make_plot=False, verbose=verbose)
    catalog = Path(catalog_path) if catalog_path else Path(output_dir)/'catalog.csv'
    done = completed_ids(catalog, settings.snapshot) if resume else set()
    pending = []
    for sid in subhalo_ids:
        # Validate integer IDs without truncating invalid floating-point inputs.
        from numbers import Integral
        if isinstance(sid, bool) or not isinstance(sid, Integral) or sid < 0:
            raise ValueError('Subhalo IDs must be nonnegative integers')
        if int(sid) in done:
            yield dict(subhalo_id=int(sid), snapshot=settings.snapshot, status='skipped',
                skipped=True, worker_pid=None, worker_rss_mb=None, task_wall_s=0., timings_s={})
        else:
            pending.append(int(sid))
    if not pending:
        return
    kwargs = dict(common, settings=asdict(settings))
    context = mp.get_context('spawn')
    position = 0
    while position < len(pending):
        batch = pending[position:position+tasks_per_worker]
        receive, send = context.Pipe(duplex=False)
        process = context.Process(target=_batch_worker, args=(send, batch, kwargs, rss_limit_mb))
        completed = 0
        started = False
        try:
            process.start(); started = True; send.close()
            while completed < len(batch):
                if receive.poll(.2):
                    try:
                        message = receive.recv()
                    except EOFError:
                        process.join(timeout=1)
                        raise RuntimeError(f'Worker {process.pid} exited without a result (exitcode={process.exitcode}); catalog rows already committed are preserved') from None
                    if 'record' not in message:
                        if message.get('interrupted'):
                            raise KeyboardInterrupt(message['error'])
                        raise RuntimeError(message.get('error', 'Worker failed'))
                    record = message['record']
                    completed += 1
                    yield record
                    if record['recycle_worker']:
                        break
                elif not process.is_alive():
                    process.join()
                    if receive.poll(.1):
                        continue
                    raise RuntimeError(f'Worker {process.pid} exited without a result (exitcode={process.exitcode}); it may have hit the memory limit. Resume from catalog.csv.')
        finally:
            if started:
                process.join(timeout=2 if completed else 0)
                if process.is_alive():
                    process.terminate(); process.join()
                process.close()
            receive.close(); send.close()
        position += completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--morphology', type=Path, default=Path('spiral_selection_snap039/morphology.csv'))
    parser.add_argument('--base', default='sims.TNG/TNG50-1/output')
    parser.add_argument('--output', default='edgeon_single_disk_snap039')
    parser.add_argument('--catalog', default=None)
    parser.add_argument('--offsets', default=None)
    parser.add_argument('--tasks-per-worker', type=int, default=10)
    parser.add_argument('--rss-limit-mb', type=float, default=6000.)
    parser.add_argument('--limit', type=int, default=None, help='Smoke-test this many candidate IDs, including any skipped IDs')
    parser.add_argument('--verbose', action='store_true', help='Print each fitting stage')
    args = parser.parse_args()
    import pandas as pd
    from tqdm import tqdm
    from tng_single_subhalo_mge import Settings
    morph = pd.read_csv(args.morphology).drop_duplicates(['snapshot', 'subhalo_id'], keep='last')
    mask = morph['snapshot'].eq(39) & morph['spiral_candidate'].eq(False) & morph['disk_candidate'].eq(True)
    ids = morph.loc[mask, 'subhalo_id'].astype(int).tolist()
    del morph
    if args.limit is not None:
        if args.limit < 1:parser.error('--limit must be positive')
        ids = ids[:args.limit]
    settings = Settings(snapshot=39, chunk_particles=30_000)
    measured = skipped = 0
    with tqdm(total=len(ids)) as progress:
        results = iter_results(ids, settings=settings, output_dir=args.output, base=args.base,
            catalog_path=args.catalog, offsets_path=args.offsets, tasks_per_worker=args.tasks_per_worker,
            rss_limit_mb=args.rss_limit_mb, verbose=args.verbose)
        try:
            for result in results:
                progress.update()
                if result['skipped']:
                    skipped += 1
                else:
                    measured += 1
                    times = result.get('timings_s') or {}
                    rss = result['worker_rss_mb']
                    progress.set_postfix(done=measured, skip=skipped, last_s=f'{result["task_wall_s"]:.1f}',
                        rss_MB=f'{rss:.0f}' if rss is not None else '?')
                    tqdm.write(f"ID {result['subhalo_id']} [{result['status']}]: "
                        f"index/meta={times.get('metadata', 0):.2f}s, JIT={times.get('warmup', 0):.2f}s, "
                        f"orientation+projection={times.get('orientation', 0)+times.get('projection', 0):.2f}s, "
                        f"MGE={times.get('fit_light', 0)+times.get('fit_mass', 0):.2f}s")
                if result['status'] == 'failed':
                    tqdm.write(f"Subhalo {result['subhalo_id']}: {result.get('error', '')}")
                if result.get('recycle_worker'):
                    tqdm.write('Post-fit RSS threshold reached; recycling worker before next object.')
                del result
        finally:
            results.close()


if __name__ == '__main__':
    main()
