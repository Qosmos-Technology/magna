"""Compare ParallelSampler against serial and naive multiprocessing baselines.

Follows the steady-state methodology used to evaluate PR #1:
- Each worker process prepares the task and warms up before timing begins.
- Naive baseline spawns N independent processes, each calling run(..., workers=1)
  on 1/N of the total shots from distinct seeds, synchronized by a barrier.
- ParallelSampler reuses one persistent worker pool across warmup and repeats,
  reporting both one-time startup_seconds and steady-state sampling_seconds.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

try:
    import resource
except ImportError:
    resource = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'core') not in sys.path:
    sys.path.insert(0, str(ROOT / 'core'))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _set_single_thread_env():
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'


def _load_task(directory):
    from magna import compile_circuit, load_controllers
    directory = Path(directory).resolve()
    config = json.loads((directory / 'run.json').read_text())
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    controllers = load_controllers(directory / config['controllers']) if config.get('controllers') else None
    return compile_circuit(
        directory / config['circuit'],
        task=directory / config['task'],
        controllers=controllers,
        options=config.get('options', {}),
        sampling=config.get('sampling', {'method': 'physical'}),
    ), config


def _cpu_seconds():
    if resource is None:
        return 0.0
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _rss_kib():
    if resource is None:
        return None
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(val // 1024) if sys.platform == 'darwin' else int(val)


def _naive_worker(directory, shots, warmup, seed, start_barrier, queue):
    _set_single_thread_env()
    from magna import run
    t0 = perf_counter()
    compiled, _ = _load_task(directory)
    if warmup:
        run(compiled, shots=warmup, seed=seed + 1_000_000, workers=1)
    startup = perf_counter() - t0
    start_barrier.wait()
    cpu0 = _cpu_seconds()
    s0 = perf_counter()
    res = run(compiled, shots=shots, seed=seed, workers=1)
    elapsed = perf_counter() - s0
    cpu = _cpu_seconds() - cpu0
    queue.put(dict(
        completed=res['completed'],
        queries=res['resources']['queries'],
        startup_seconds=startup,
        sampling_seconds=elapsed,
        cpu_seconds=cpu,
        rss_kib=_rss_kib(),
    ))


def _run_naive(directory, workers, shots, warmup, seed):
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(workers + 1)
    queue = ctx.Queue()
    q, rem = divmod(shots, workers)
    procs = []
    for i in range(workers):
        part = q + (i < rem)
        p = ctx.Process(target=_naive_worker, args=(str(directory), part, warmup, seed + i * 997, barrier, queue))
        p.start()
        procs.append(p)
    barrier.wait()
    t0 = perf_counter()
    parts = [queue.get() for _ in range(workers)]
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f'naive baseline worker exited with code {p.exitcode}')
    wall = perf_counter() - t0
    return dict(
        sampling_seconds=wall,
        cpu_seconds=sum(p['cpu_seconds'] for p in parts),
        queries=sum(p['queries'] for p in parts),
        completed=sum(p['completed'] for p in parts),
        peak_rss_sum_kib=sum(p['rss_kib'] for p in parts if p['rss_kib'] is not None),
    )


def _run_parallel_in_subprocess(directory, workers, shots, warmup, repeats, base_seed, out_queue):
    _set_single_thread_env()
    from magna import ParallelSampler, run
    compiled, _ = _load_task(directory)
    if workers == 1:
        if warmup:
            run(compiled, shots=warmup, seed=base_seed + 1_000_000, workers=1)
        results = []
        for r in range(repeats):
            cpu0 = _cpu_seconds()
            t0 = perf_counter()
            res = run(compiled, shots=shots, seed=base_seed + r, workers=1)
            results.append(dict(
                startup_seconds=0.0,
                sampling_seconds=perf_counter() - t0,
                cpu_seconds=_cpu_seconds() - cpu0,
                queries=res['resources']['queries'],
                completed=res['completed'],
                estimates=res['estimates'],
                standard_errors=res['standard_errors'],
            ))
        out_queue.put(dict(runs=results, parent_rss_kib=_rss_kib()))
        return

    with ParallelSampler(compiled, workers=workers) as pool:
        warm = pool.run(shots=max(workers, warmup), seed=base_seed + 1_000_000)
        startup = warm['timings']['startup_seconds']
        results = []
        for r in range(repeats):
            t0 = perf_counter()
            res = pool.run(shots=shots, seed=base_seed + r)
            results.append(dict(
                startup_seconds=startup if r == 0 else 0.0,
                sampling_seconds=perf_counter() - t0,
                reported_sampling_seconds=res['timings']['sampling_seconds'],
                queries=res['resources']['queries'],
                completed=res['completed'],
                estimates=res['estimates'],
                standard_errors=res['standard_errors'],
            ))
        rss_parent = _rss_kib()
    # Child CPU time is captured via RUSAGE_CHILDREN after workers exit.
    child_cpu = 0.0
    if resource is not None:
        c = resource.getrusage(resource.RUSAGE_CHILDREN)
        child_cpu = c.ru_utime + c.ru_stime
    out_queue.put(dict(runs=results, parent_rss_kib=rss_parent, total_child_cpu_seconds=child_cpu))


def _run_parallel_group(directory, workers, shots, warmup, repeats, base_seed):
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    p = ctx.Process(target=_run_parallel_in_subprocess,
                    args=(str(directory), workers, shots, warmup, repeats, base_seed, q))
    p.start()
    data = q.get()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f'parallel benchmark process exited with code {p.exitcode}')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--shots', type=int, default=131072)
    parser.add_argument('--warmup', type=int, default=4096)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261221)
    parser.add_argument('--skip-naive', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    report = dict(
        environment=dict(python=sys.version, platform=platform.platform(),
                         machine=platform.machine(), logical_cpus=os.cpu_count()),
        shots=args.shots, warmup=args.warmup, repeats=args.repeats,
        workers=args.workers, tasks=[],
    )
    for directory in args.directories:
        directory = directory.resolve()
        print(f'\n=== {directory.name} (shots={args.shots}, repeats={args.repeats}) ===', flush=True)
        serial_data = _run_parallel_group(directory, 1, args.shots, args.warmup, args.repeats, args.seed)
        t1 = statistics.median(r['sampling_seconds'] for r in serial_data['runs'])
        cpu1 = statistics.median(r['cpu_seconds'] for r in serial_data['runs'])
        print(f'  1 worker (serial): {t1:.4f}s (CPU {cpu1:.2f}s)', flush=True)
        task_entry = dict(task=directory.name, serial_seconds=t1, serial_cpu_seconds=cpu1, rows=[])
        ref_by_seed = {}
        for w in args.workers:
            if w == 1:
                continue
            par = _run_parallel_group(directory, w, args.shots, args.warmup, args.repeats, args.seed)
            t_par = statistics.median(r['sampling_seconds'] for r in par['runs'])
            startup = par['runs'][0]['startup_seconds']
            # Verify exact cross-worker reproducibility across all tested worker counts > 1.
            for r_idx, r in enumerate(par['runs']):
                key = (r_idx, r['estimates'], r['standard_errors'])
                if r_idx not in ref_by_seed:
                    ref_by_seed[r_idx] = (r['estimates'], r['standard_errors'])
                else:
                    assert ref_by_seed[r_idx] == (r['estimates'], r['standard_errors']), (
                        f'reproducibility mismatch at workers={w}, repeat={r_idx}'
                    )
            row = dict(
                workers=w,
                parallel_seconds=t_par,
                parallel_speedup=t1 / t_par,
                startup_seconds=startup,
            )
            if not args.skip_naive:
                naive_runs = [_run_naive(directory, w, args.shots, args.warmup, args.seed + r)
                              for r in range(args.repeats)]
                t_naive = statistics.median(r['sampling_seconds'] for r in naive_runs)
                cpu_naive = statistics.median(r['cpu_seconds'] for r in naive_runs)
                row.update(
                    naive_seconds=t_naive,
                    naive_speedup=t1 / t_naive,
                    ratio_vs_naive=t_naive / t_par,
                    naive_cpu_seconds=cpu_naive,
                )
                print(f'  {w:2d} workers: ParallelSampler={t_par:.4f}s ({t1/t_par:.2f}x, startup {startup:.2f}s) '
                      f'| Naive={t_naive:.4f}s ({t1/t_naive:.2f}x) '
                      f'| parity={t_naive/t_par*100:.1f}%', flush=True)
            else:
                print(f'  {w:2d} workers: ParallelSampler={t_par:.4f}s ({t1/t_par:.2f}x, startup {startup:.2f}s)',
                      flush=True)
            task_entry['rows'].append(row)
        report['tasks'].append(task_entry)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
