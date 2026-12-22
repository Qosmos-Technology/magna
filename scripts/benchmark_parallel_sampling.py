"""Compare serial, independent processes and ParallelSampler on the same task.

Startup includes spawning, imports and task preparation. End-to-end time runs
from fresh process launch through the first full result, excluding teardown.
After that cold run, both parallel modes keep their workers, perform an equal
total warmup and time each repeat from dispatch through the last reply.

CPU seconds and post-run resident memory sum all sampling processes and the
pool coordinator (excluding this benchmark harness). Linux uses /proc and
reports proportional memory as well. Other platforms can install psutil for
CPU and RSS. Unavailable metrics are null. Snapshots are not peak measurements.
"""
import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'core') not in sys.path:
    sys.path.insert(0, str(ROOT / 'core'))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATISTICS = ('estimates', 'standard_errors', 'estimates_scientific', 'standard_errors_scientific',
              'weights', 'efficiency')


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


def _checked(result):
    if result['status'] != 'complete' or result['completed'] != result['requested']:
        raise RuntimeError(f"sampling failed after {result['completed']}/{result['requested']} draws: "
                           f"{result['failures']}")
    return result


def _receive_all(connections):
    # Each child owns a separate endpoint. An exit without a result produces EOF
    # even when the other children are still waiting for the start signal.
    pending = set(connections)
    results = []
    while pending:
        for connection in wait(pending):
            pending.remove(connection)
            try:
                reply = connection.recv()
            except (EOFError, OSError) as exc:
                raise RuntimeError('benchmark worker exited before returning its result') from exc
            if isinstance(reply, dict) and 'error' in reply:
                raise RuntimeError(f"benchmark worker failed:\n{reply['error']}")
            results.append(reply)
    return results


def _worker(directory, pool_workers, connection):
    pool = None
    try:
        from magna import ParallelSampler, run
        compiled, _ = _load_task(directory)
        if pool_workers:
            pool = ParallelSampler(compiled, workers=pool_workers)
        connection.send('ready')
        while (command := connection.recv()) is not None:
            shots, seed = command
            result = _checked(pool.run(shots=shots, seed=seed) if pool else
                              run(compiled, shots=shots, seed=seed, workers=1))
            summary = {key: result.get(key) for key in STATISTICS}
            connection.send(dict(completed=result['completed'], queries=result['resources']['queries'],
                                 startup=result['timings'].get('startup_seconds', 0.), summary=summary,
                                 children=[p.pid for p in mp.active_children()] if pool else []))
    except Exception:
        connection.send(dict(error=traceback.format_exc()))
    finally:
        if pool:
            pool.close()
        connection.close()


def _usage(pids):
    """Read cumulative CPU and resident memory while all workers are idle."""
    cpu = rss = pss = 0
    try:
        if sys.platform.startswith('linux'):
            for pid in pids:
                proc = Path('/proc') / str(pid)
                fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                cpu += int(fields[11]) + int(fields[12])
                rss += int(fields[21])
                if pss is not None:
                    try:
                        lines = (proc / 'smaps_rollup').read_text().splitlines()
                        pss += next(int(line.split()[1]) for line in lines if line.startswith('Pss:'))
                    except (OSError, StopIteration):
                        pss = None
            return cpu / os.sysconf('SC_CLK_TCK'), rss * os.sysconf('SC_PAGE_SIZE') // 1024, pss
        import psutil
        for pid in pids:
            process = psutil.Process(pid)
            times = process.cpu_times()
            cpu += times.user + times.system
            rss += process.memory_info().rss
        return cpu, rss // 1024, None
    except (ImportError, OSError):
        return None, None, None


def _measure(directory, mode, workers, args):
    ctx = mp.get_context('spawn')
    processes, connections = [], []
    count = workers if mode == 'naive' else 1
    pool_workers = workers if mode == 'parallel' else 0

    def sample(shots, seed):
        q, rem = divmod(shots, count)
        start = perf_counter()
        for i, connection in enumerate(connections):
            connection.send((q + (i < rem), seed + i * 997))
        parts = _receive_all(connections)
        elapsed = perf_counter() - start
        completed = sum(p['completed'] for p in parts)
        if completed != shots:
            raise RuntimeError(f'{mode} completed {completed} of {shots} draws')
        return parts, dict(seed=seed, sampling_seconds=elapsed, completed=completed,
                           queries=sum(p['queries'] for p in parts))

    started = perf_counter()
    try:
        for _ in range(count):
            parent, child = ctx.Pipe()
            connections.append(parent)
            process = ctx.Process(target=_worker, args=(str(directory), pool_workers, child))
            try:
                process.start()
                processes.append(process)
            finally:
                child.close()
        _receive_all(connections)
        startup = perf_counter() - started
        parts, cold = sample(args.shots, args.seed + 2_000_000)
        end_to_end = perf_counter() - started
        # ParallelSampler creates workers lazily inside the first run.
        startup += parts[0]['startup']
        pids = [p.pid for p in processes] + parts[0]['children']
        if pool_workers and len(parts[0]['children']) != pool_workers:
            raise RuntimeError('too few sampling chunks for the requested workers, increase --shots')
        if args.warmup:
            sample(args.warmup * workers, args.seed + 1_000_000)
        runs = []
        for repeat in range(args.repeats):
            before, _, _ = _usage(pids)
            parts, run = sample(args.shots, args.seed + repeat)
            after, rss, pss = _usage(pids)
            cpu = None if before is None or after is None else round(after - before, 6)
            run.update(cpu_seconds=cpu, rss_kib=rss, pss_kib=pss)
            if pool_workers:
                run.update(parts[0]['summary'])
            runs.append(run)
        for connection in connections:
            connection.send(None)
        for process in processes:
            process.join()
            if process.exitcode:
                raise RuntimeError(f'benchmark worker exited with code {process.exitcode}')
        return dict(startup_seconds=startup, end_to_end_seconds=end_to_end,
                    cold_queries=cold['queries'], runs=runs)
    finally:
        for connection in connections:
            connection.close()
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join()
            process.close()


def _median(group, key):
    values = [r[key] for r in group['runs']]
    return None if None in values else statistics.median(values)


def _print_group(name, workers, group, shots):
    seconds = _median(group, 'sampling_seconds')
    print(f"  {name:8} {workers:2d}: {seconds:.4f}s ({shots/seconds:,.0f} draws/s), "
          f"startup {group['startup_seconds']:.3f}s, cold total {group['end_to_end_seconds']:.3f}s, "
          f"CPU s {_median(group, 'cpu_seconds')}, RSS KiB {_median(group, 'rss_kib')}, "
          f"PSS KiB {_median(group, 'pss_kib')}", flush=True)
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--shots', type=int, default=131072)
    parser.add_argument('--warmup', type=int, default=4096, help='additional warmup draws per worker')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261221)
    parser.add_argument('--skip-naive', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.shots < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error('shots and repeats must be positive and warmup must be nonnegative')
    if any(w < 1 or w > args.shots for w in args.workers):
        parser.error('workers must be positive and cannot exceed shots')

    _set_single_thread_env()
    report = dict(
        environment=dict(python=sys.version, platform=platform.platform(),
                         machine=platform.machine(), logical_cpus=os.cpu_count()),
        shots=args.shots, warmup=args.warmup, repeats=args.repeats, seed=args.seed,
        workers=args.workers, tasks=[],
    )
    for directory in args.directories:
        directory = directory.resolve()
        print(f'\n=== {directory.name} (shots={args.shots}, repeats={args.repeats}) ===', flush=True)
        serial = _measure(directory, 'serial', 1, args)
        t1 = _print_group('serial', 1, serial, args.shots)
        task = dict(task=directory.name, serial=serial, serial_seconds=t1, rows=[])
        reference = None
        for w in args.workers:
            if w == 1:
                continue
            if not args.skip_naive:
                naive = _measure(directory, 'naive', w, args)
                baseline = _print_group('naive', w, naive, args.shots)
            parallel = _measure(directory, 'parallel', w, args)
            seconds = _print_group('parallel', w, parallel, args.shots)
            if reference is not None:
                for run in parallel['runs']:
                    for key in (*STATISTICS, 'queries'):
                        if reference[run['seed']][key] != run[key]:
                            raise RuntimeError(f"mismatch in {key} at workers={w}, seed={run['seed']}")
            else:
                reference = {r['seed']: r for r in parallel['runs']}
            row = dict(workers=w, parallel=parallel, parallel_seconds=seconds,
                       parallel_speedup=t1 / seconds, startup_seconds=parallel['startup_seconds'])
            if not args.skip_naive:
                row.update(naive=naive, naive_seconds=baseline, naive_speedup=t1 / baseline,
                           ratio_vs_naive=baseline / seconds)
                print(f'  speedup={t1/seconds:.2f}x, parity={baseline/seconds:.1%}', flush=True)
            task['rows'].append(row)
        report['tasks'].append(task)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
