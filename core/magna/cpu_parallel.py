"""Single-host CPU parallel sampling with persistent worker processes.

Each worker runs the single-threaded native sampler in its own process, with an
isolated heap and Python interpreter (GIL), draws faults and histories from an
indexed Philox4x32-10 stream, and returns compact C++ FileBatch statistics for
deterministic chunk-order merging in the parent.
"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import pickle
import sys
from threading import Lock
from time import monotonic, perf_counter
import traceback
import weakref

_MASK64 = (1 << 64) - 1
_THREAD_ENV_VARS = (
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
)
_RUNTIME_BUDGET_OPTIONS = ('max_queries', 'max_seconds')


def _uint64_seed(seed):
    if type(seed) is not int:
        raise ValueError(f'seed must be an integer, not {seed!r}')
    if 0 <= seed <= _MASK64:
        return seed
    digest = hashlib.sha256(f'magna-cpu-seed:{seed}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'little')


def _module_search_paths(module_name):
    """Collect directories needed to re-import a module in a spawned worker."""
    paths = []
    if not module_name:
        return ()
    top_name = module_name.split('.')[0]
    for name in (top_name, module_name):
        module = sys.modules.get(name)
        if module is None:
            continue
        mod_file = getattr(module, '__file__', None)
        if mod_file:
            resolved = Path(mod_file).resolve()
            depth = len(name.split('.')) + (1 if resolved.name == '__init__.py' else 0)
            root = resolved.parents[depth - 1] if depth - 1 < len(resolved.parents) else resolved.parent
            text = str(root)
            if text not in paths:
                paths.append(text)
        mod_paths = getattr(module, '__path__', None)
        if mod_paths:
            for entry in mod_paths:
                parent = str(Path(entry).resolve().parent)
                if parent not in paths:
                    paths.append(parent)
    return tuple(paths)


def _snapshot_controllers(circuit):
    """Serialize all controller bindings referenced by a circuit; fail fast if unpicklable."""
    from .circuit_file import _module_identity
    used = {inst.control_name for inst in circuit.analysis.external_instructions}
    if not used:
        return ()
    entries = []
    for name in sorted(used):
        binding = circuit.controllers.resolve(name)
        if binding._import_spec is not None:
            module_name = binding._import_spec.partition(':')[0]
            kind, target = 'import', binding._import_spec
        else:
            try:
                kind, target = 'pickle', pickle.dumps(binding.callback)
            except Exception as exc:
                raise ValueError(
                    f'controller binding {name!r} is not picklable for parallel worker processes; '
                    'define it at module top level or load it with load_controllers()'
                ) from exc
            module_name = getattr(binding.callback, '__module__', None)
        if _module_identity(sys.modules.get(module_name)) != binding._import_identity:
            raise ValueError(f'decoder module {module_name!r} changed since registration')
        entries.append((kind, binding.name, binding.version, binding._config_json, target,
                        _module_search_paths(module_name), binding._import_identity))
    return tuple(entries)


def _restore_controllers(entries):
    if not entries:
        return None
    from .circuit_file import ControllerRegistry, _module_identity
    registry = ControllerRegistry()
    for entry in entries:
        kind, name, version, config_json, target, search_paths, identity = entry
        # Restore the parent's actual module roots, even if the caller removed
        # them after loading. A JSON file's directory confers no import priority.
        sys.path[:] = [*search_paths, *(p for p in sys.path if p not in search_paths)]
        if kind == 'import':
            module_name, _, func_name = target.partition(':')
            callback = getattr(importlib.import_module(module_name), func_name)
        elif kind == 'pickle':
            callback = pickle.loads(target)
            module_name = getattr(callback, '__module__', None)
        else:
            raise ValueError(f'unknown controller snapshot kind: {kind!r}')
        if _module_identity(sys.modules.get(module_name)) != identity:
            raise ValueError(f'decoder module {module_name!r} differs from the parent')
        binding = registry.register(name, callback, version=version, config=json.loads(config_json))
        if kind == 'import':
            object.__setattr__(binding, '_import_spec', target)
            object.__setattr__(binding, '_import_identity', identity)
    return registry


def _circuit_snapshot(circuit):
    return dict(
        text=circuit.to_text(),
        source=circuit.source,
        max_instructions=max(1, len(circuit.instructions)),
        max_qubits=max(1, circuit.num_qubits),
        controllers=_snapshot_controllers(circuit),
    )


def _snapshot(compiled):
    """Capture source, targets, options and controller specs; never native handles."""
    task = deepcopy({k: v for k, v in compiled.task['raw'].items()
                     if k not in ('ideal_state', 'recovery')})
    target = None
    if compiled.ideal_state is not None and compiled._error_observables is None:
        ideal = compiled.ideal_state
        target = (_circuit_snapshot(ideal.circuit), ideal.outputs, dict(ideal.postselection))
    recovery = None if compiled.recovery is None else _circuit_snapshot(compiled.recovery.circuit)
    # Strip per-run time/query budgets during compilation so worker startup
    # never trips a tight sampling budget; each chunk applies remaining budgets.
    compile_options = {k: v for k, v in deepcopy(compiled.options).items()
                       if k not in _RUNTIME_BUDGET_OPTIONS}
    return dict(
        circuit=_circuit_snapshot(compiled._source_circuit),
        task=task,
        options=compile_options,
        sampling=deepcopy(compiled.noise_schedule.sampling),
        target=target,
        recovery=recovery,
    )


def _parse_snapshot_circuit(data):
    from . import parse_circuit
    controllers = _restore_controllers(data['controllers'])
    return parse_circuit(
        data['text'],
        controllers=controllers,
        source=data['source'],
        max_instructions=data['max_instructions'],
        max_qubits=data['max_qubits'],
    )


def _compile_snapshot(snapshot):
    from . import compile_circuit
    task = deepcopy(snapshot['task'])
    target = snapshot['target']
    ideal = None
    if target is not None:
        circuit_data, outputs, postselection = target
        ideal_circuit = _parse_snapshot_circuit(circuit_data)
        ideal = (ideal_circuit if outputs is None and not postselection else
                 dict(circuit=ideal_circuit, outputs=outputs, postselection=postselection))
    recovery = None if snapshot['recovery'] is None else _parse_snapshot_circuit(snapshot['recovery'])
    return compile_circuit(
        _parse_snapshot_circuit(snapshot['circuit']),
        task=task,
        options=deepcopy(snapshot['options']),
        sampling=deepcopy(snapshot['sampling']),
        ideal_state=ideal,
        recovery=recovery,
    )


def _strip_timings(value):
    if isinstance(value, dict):
        return {k: _strip_timings(v) for k, v in sorted(value.items())
                if not k.endswith('_seconds')}
    if isinstance(value, (list, tuple)):
        return [_strip_timings(item) for item in value]
    return value


def _plan_digest(compiled):
    """Deterministic digest of a compiled CPU task, independent of hash seeds and timings."""
    from .ir import fingerprint
    compile_options = {k: v for k, v in compiled.options.items()
                       if k not in _RUNTIME_BUDGET_OPTIONS}
    task_core = {k: v for k, v in compiled.task['raw'].items()
                 if k not in ('ideal_state', 'recovery')}
    used_controllers = lambda c: {
        inst.control_name: c.controllers.resolve(inst.control_name).fingerprint
        for inst in c.analysis.external_instructions
    }
    payload = dict(
        circuit=fingerprint(compiled._source_circuit.to_text()),
        task=task_core,
        outputs=list(compiled.task['outputs']),
        observables=[list(pair) for pair in compiled.task['observables']],
        sample_records=list(compiled.task['sample_records']),
        outcomes=list(compiled.task['outcomes']),
        controllers=used_controllers(compiled.circuit),
        recovery_controllers=(used_controllers(compiled.recovery.circuit)
                              if compiled.recovery is not None else None),
        options=compile_options,
        sampling=compiled.noise_schedule.to_dict(history_sampler=compiled.options['history_sampler']),
        noise_probabilities=[[str(p) for p in category] for category in compiled.noise_schedule.probabilities],
        ideal_state=(None if compiled.ideal_state is None or compiled._error_observables is not None
                     else {k: v for k, v in compiled.ideal_state.to_dict().items() if k != 'source'}),
        recovery=None if compiled.recovery is None else compiled.recovery.circuit.fingerprint,
        route=compiled.route,
        compilation=_strip_timings(compiled._compilation),
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def _chunk_size(route, shots):
    """Deterministic logical chunk size, independent of worker count and progress_every."""
    if route == 'nonlinear':
        if shots >= 32768:
            return 256
        if shots >= 1024:
            return 64
        return max(1, shots // 8)
    if shots >= 131072:
        return 8192
    if shots >= 16384:
        return 2048
    if shots >= 1024:
        return 256
    return max(1, shots // 8)


def _budget_message(option, limit):
    reason = ('quantum-query budget' if option == 'max_queries' else 'time budget between quantum queries')
    return f'run reached its {reason} ({option} = {limit})'


def _empty_counters():
    return dict(
        queries=0, compilations=0, shared_path_gates=0,
        compile_seconds=0.0, kernel_seconds=0.0, decoder_seconds=0.0,
        support_updates=0, support_geometry_updates=0, support_geometry_reuses=0,
        support_term_visits=0, support_tensor_expansions=0, support_seconds=0.0,
        completed_history_reuses=0, target_frame_reuses=0,
        reference_network_preparations=0, reference_network_resource_constructions=0,
        reference_network_coordinate_constructions=0,
        reference_network_evaluations={},
    )


def _counter_delta(before, after):
    delta = {}
    for key, value in after.items():
        if key == 'reference_network_evaluations':
            prev = before[key]
            evals = {}
            for purpose, count in value.items():
                diff = count - prev.get(purpose, 0)
                if diff:
                    evals[purpose] = diff
            delta[key] = evals
        else:
            diff = value - before[key]
            delta[key] = 0.0 if isinstance(value, float) and diff < 0 else (0 if diff < 0 else diff)
    return delta


def _accumulate_counters(total, delta):
    for key, value in delta.items():
        if key == 'reference_network_evaluations':
            target = total[key]
            for purpose, count in value.items():
                target[purpose] = target.get(purpose, 0) + count
        else:
            total[key] += value


def _serve(connection, compiled):
    from . import _native
    base_options = dict(compiled.options)
    handle = compiled._execution.handle
    connection.send(('ready', _plan_digest(compiled)))
    while True:
        command = connection.recv()
        if command is None:
            return
        kind = command[0]
        if kind != 'chunk':
            raise RuntimeError(f'unknown worker command: {kind!r}')
        _, chunk_index, seed_u64, offset, count, max_queries, deadline, first_progress, interval = command
        run_options = dict(base_options)
        if max_queries is not None:
            run_options['max_queries'] = max_queries
        if deadline is not None:
            run_options['max_seconds'] = max(0., deadline - monotonic())
        _native.configure_file_execution(handle, run_options)
        _native.begin_file_execution_run(handle)
        before = _native.file_execution_counters(handle)
        batch = _native.make_file_batch(True)
        failure = None
        try:
            done = 0
            # Keep a single accumulator for the logical chunk. Snapshots used for
            # progress omit records and do not change the arithmetic of the result.
            if interval is not None:
                for end in range(first_progress, count, interval):
                    done = _native.advance_file_batch_indexed(handle, batch, seed_u64, offset + done, end - done)
                    connection.send(('progress', chunk_index, _native.export_file_batch(batch, False)))
            _native.advance_file_batch_indexed(handle, batch, seed_u64, offset + done, count - done)
        except (RuntimeError, ValueError, ArithmeticError, MemoryError) as exc:
            failure = (
                type(exc).__name__,
                str(exc),
                getattr(exc, 'option', None),
                getattr(exc, 'limit', None),
                getattr(exc, 'needed', None),
            )
        after = _native.file_execution_counters(handle)
        encoded = _native.export_file_batch(batch)
        connection.send(('chunk_done', chunk_index, encoded, _counter_delta(before, after), failure))


def _worker_main(connection, worker_id, snapshot):
    try:
        # Prevent nested OpenMP/BLAS/Accelerate thread oversubscription across workers.
        for var in _THREAD_ENV_VARS:
            os.environ[var] = '1'
        compiled = _compile_snapshot(snapshot)
        _serve(connection, compiled)
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


@dataclass
class _Worker:
    worker_id: int
    process: object
    connection: object


def _close_selected(selected, abort=False):
    if not selected:
        return
    for worker in selected:
        if abort:
            if worker.process.is_alive():
                worker.process.terminate()
        else:
            try:
                worker.connection.send(None)
            except (OSError, EOFError):
                pass
    deadline = monotonic() + 2.0
    for worker in selected:
        worker.process.join(max(0.0, deadline - monotonic()))
    for worker in selected:
        if worker.process.is_alive():
            worker.process.kill()
    for worker in selected:
        worker.process.join()
        worker.connection.close()
        worker.process.close()


def _close_workers(workers, owner, abort=False):
    # Finalizer must not retain the sampler or act on inherited processes after fork.
    if os.getpid() != owner:
        return
    pending = list(workers.values())
    workers.clear()
    _close_selected(pending, abort=abort)


class ParallelSampler:
    """Sample a compiled task across multiple persistent CPU worker processes.

    Create it under ``if __name__ == '__main__':`` in a script and use it in a
    ``with`` block. Worker processes compile the task once and are reused across
    repeated ``run`` calls. ``timeout`` limits each run in seconds, including
    worker startup; ``None`` sets no pool timeout.
    """
    def __init__(self, compiled, *, workers, timeout=None):
        from .file_api import CompiledCircuit
        if not isinstance(compiled, CompiledCircuit):
            raise TypeError('ParallelSampler requires a CompiledCircuit from compile_circuit()')
        if compiled._compilation['status'] in ('validated', 'failed'):
            raise ValueError('this compiled circuit has not completed preparation; compile it again')
        if type(workers) is not int or workers < 1:
            raise ValueError(f'workers must be a positive integer, not {workers!r}')
        if timeout is not None:
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError(f'timeout must be finite and positive, or None, not {timeout!r}')
        self._compiled = compiled
        self._workers_count = workers
        self._timeout = timeout
        self._options = deepcopy(compiled.options)
        # Snapshot and validate all circuits and controller bindings before spawning.
        self._snapshot = _snapshot(compiled)
        self._expected_digest = _plan_digest(compiled)
        self._context = mp.get_context('spawn')
        self._workers = {}
        self._next_worker_id = 0
        self._closed = False
        self._owner = os.getpid()
        self._lock = Lock()
        self._finalizer = weakref.finalize(self, _close_workers, self._workers, self._owner, True)

    @property
    def workers(self):
        return self._workers_count

    def _check_owner(self):
        if os.getpid() != self._owner:
            raise RuntimeError('a ParallelSampler must stay in its creating process')

    def _reap_workers(self, worker_ids, abort=True):
        selected = []
        for wid in worker_ids:
            worker = self._workers.pop(wid, None)
            if worker is not None:
                selected.append(worker)
        _close_selected(selected, abort=abort)

    def _ensure_workers(self, needed, deadline):
        if len(self._workers) >= needed:
            return 0.0
        started = perf_counter()
        new_ids = []
        while len(self._workers) < needed:
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError('CPU parallel sampling exceeded timeout during worker startup')
            wid = self._next_worker_id
            self._next_worker_id += 1
            parent, child = self._context.Pipe()
            process = self._context.Process(
                target=_worker_main,
                args=(child, wid, self._snapshot),
                name=f'magna-cpu-{wid}',
                daemon=True,
            )
            try:
                process.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self._workers[wid] = _Worker(wid, process, parent)
            new_ids.append(wid)
        pending = {wid: self._workers[wid] for wid in new_ids}
        while pending:
            remaining = None if deadline is None else max(0.0, deadline - monotonic())
            if remaining == 0.0:
                raise TimeoutError('CPU parallel sampling exceeded timeout during worker startup')
            handles = [w.connection for w in pending.values()]
            handles += [w.process.sentinel for w in pending.values()]
            ready = wait(handles, timeout=remaining)
            if not ready:
                raise TimeoutError('CPU parallel sampling exceeded timeout during worker startup')
            for wid, worker in list(pending.items()):
                if worker.connection in ready:
                    try:
                        message = worker.connection.recv()
                    except (EOFError, OSError) as exc:
                        worker.process.join(0.2)
                        if worker.process.exitcode is not None:
                            raise RuntimeError(
                                f'CPU worker {wid} exited during startup (code {worker.process.exitcode})'
                            ) from exc
                        raise RuntimeError(f'CPU worker {wid} disconnected during startup') from exc
                    kind = message[0]
                    if kind == 'error':
                        raise RuntimeError(f'CPU worker {wid} failed during startup:\n{message[1]}')
                    if kind != 'ready':
                        raise RuntimeError(f'CPU worker {wid} sent unexpected startup message {kind!r}')
                    digest = message[1]
                    if digest != self._expected_digest:
                        raise RuntimeError(f'CPU worker {wid} rebuilt execution plan differs from the parent')
                    del pending[wid]
                elif worker.process.sentinel in ready:
                    worker.process.join()
                    raise RuntimeError(f'CPU worker {wid} exited during startup (code {worker.process.exitcode})')
        return perf_counter() - started

    def _sample_chunks(self, workers, batch, counters, shots, seed, offset, size, progress_every,
                       queries_left, deadline, pool_deadline):
        """Reserve queries at dispatch and merge a bounded window in draw order."""
        from . import _native
        from .file_api import _print_sampling_progress

        idle = deque(workers)
        active = {}  # chunk -> (worker, reserved queries)
        ready_chunks = {}
        checkpoints = {}
        next_dispatch = next_commit = completed = 0
        stop = (shots + size - 1) // size
        progress_seconds = 0.
        failure = None

        def report(*prefix):
            nonlocal progress_seconds
            tick = perf_counter()
            efficiency = _native.file_batch_efficiency(batch, *prefix)
            _print_sampling_progress(efficiency['completed'], shots, self._options['history_sampler'], efficiency)
            progress_seconds += perf_counter() - tick

        def limit_failure(option):
            return dict(phase='sampling', shot=completed, type='ResourceLimit',
                        message=_budget_message(option, self._options[option]))

        while next_commit < stop:
            # A straggler must not let other workers run arbitrarily far ahead.
            while idle and next_dispatch < min(stop, next_commit + len(workers)):
                if deadline is not None and monotonic() >= deadline:
                    break
                pos = next_dispatch * size
                count = min(size, shots - pos)
                grant = None
                if queries_left is not None:
                    bound = count * self._compiled._max_queries_per_draw
                    # Only the first outstanding chunk may use a partial grant.
                    # Earlier chunks can still refund skipped output queries.
                    if not queries_left or (queries_left < bound and next_dispatch != next_commit):
                        break
                    grant = min(queries_left, bound)
                    queries_left -= grant
                worker = idle.popleft()
                first = progress_every - pos % progress_every if progress_every else None
                worker.connection.send(('chunk', next_dispatch, seed, offset + pos, count, grant,
                                        deadline, first, progress_every))
                active[next_dispatch] = worker, grant
                next_dispatch += 1

            if not active:
                failure = limit_failure('max_queries' if queries_left == 0 else 'max_seconds')
                break

            # The native deadline stops new work between queries. Allow workers
            # to send their completed prefix before reaping a stuck callback.
            wait_until = None if deadline is None else deadline + 1.
            if pool_deadline is not None and (wait_until is None or pool_deadline < wait_until):
                wait_until = pool_deadline
            remaining = None if wait_until is None else max(0., wait_until - monotonic())
            handles = [h for w, _ in active.values() for h in (w.connection, w.process.sentinel)]
            ready = wait(handles, timeout=remaining) if remaining != 0. else []
            if not ready:
                if wait_until == pool_deadline:
                    raise TimeoutError('CPU parallel sampling exceeded timeout')
                failure = limit_failure('max_seconds')
                break

            for idx, (worker, grant) in list(active.items()):
                if worker.connection not in ready and worker.process.sentinel not in ready:
                    continue
                try:
                    message = worker.connection.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f'CPU worker {worker.worker_id} disconnected') from exc
                kind = message[0]
                if kind == 'error':
                    raise RuntimeError(f'CPU worker {worker.worker_id} failed:\n{message[1]}')
                if kind not in ('progress', 'chunk_done') or message[1] != idx:
                    raise RuntimeError(f'unexpected CPU worker response for chunk {idx}')
                if kind == 'progress':
                    checkpoints.setdefault(idx, []).append(message[2])
                    continue

                _, _, encoded, delta, error = message
                del active[idx]
                idle.append(worker)
                if grant is not None:
                    queries_left += grant - delta['queries']
                ready_chunks[idx] = encoded, delta, error
                if error is not None:
                    stop = min(stop, idx + 1)

            while next_commit < stop:
                for prefix in checkpoints.pop(next_commit, ()):
                    report(prefix)
                if next_commit not in ready_chunks:
                    break
                encoded, delta, error = ready_chunks.pop(next_commit)
                completed = _native.merge_file_batch(batch, encoded)
                _accumulate_counters(counters, delta)
                next_commit += 1
                if error is not None:
                    err_type, message, option, _, _ = error
                    if option in _RUNTIME_BUDGET_OPTIONS:
                        message = _budget_message(option, self._options[option])
                    failure = dict(phase='sampling', shot=completed, type=err_type, message=message)
                    break
                if progress_every and (completed % progress_every == 0 or completed == shots):
                    report()

            excess = [i for i in active if i >= stop]
            self._reap_workers([active.pop(i)[0].worker_id for i in excess])

        if active:
            self._reap_workers([w.worker_id for w, _ in active.values()])
        discarded = sum(delta['queries'] for _, delta, _ in ready_chunks.values())
        return failure, progress_seconds, discarded

    def run(self, shots=1, *, seed=0, offset=0, progress_every=None, _started=None, _preparation=None):
        """Sample ``shots`` histories across the worker processes and return a standard result dictionary."""
        from . import _native
        self._check_owner()
        return _native.call_with_file_execution(
            self._compiled._execution.handle,
            lambda: self._run(shots, seed, offset, progress_every, _started, _preparation))

    def _run(self, shots, seed, offset, progress_every, _started, _preparation):
        from . import _native
        from .file_api import _build_run_result

        if not self._lock.acquire(blocking=False):
            raise RuntimeError('ParallelSampler is already in use')
        try:
            if self._closed:
                raise RuntimeError('ParallelSampler is closed')
            if self._compiled.options != self._options:
                raise ValueError('compiled circuit options changed after creating ParallelSampler')
            if type(shots) is not int or shots < 1:
                raise ValueError(f'shots must be a positive integer, not {shots!r}')
            seed_u64 = _uint64_seed(seed)
            if type(offset) is not int or offset < 0:
                raise ValueError(f'offset must be a nonnegative integer, not {offset!r}')
            if offset + shots - 1 > _MASK64:
                raise ValueError('global draw index overflows uint64')
            if progress_every is not None and (type(progress_every) is not int or progress_every < 1):
                raise ValueError(f'progress_every must be a positive integer, not {progress_every!r}')

            total_start = monotonic() if _started is None else _started
            call_start = perf_counter()
            pool_deadline = None if self._timeout is None else monotonic() + self._timeout

            max_queries = self._options.get('max_queries')
            queries_left = max_queries
            if max_queries is not None and _preparation:
                queries_left = max(0, max_queries - _preparation['queries'])
            max_seconds = self._options.get('max_seconds')
            deadline = None if max_seconds is None else total_start + max_seconds
            size = _chunk_size(self._compiled.route, shots)
            active_count = min(self._workers_count, (shots + size - 1) // size)
            startup_seconds = sampling_seconds = 0.
            batch = _native.make_file_batch(True)
            total_counters = _empty_counters()
            discarded = 0
            budget_first = deadline is not None and (pool_deadline is None or deadline <= pool_deadline)
            try:
                previous = set(self._workers)
                try:
                    startup_seconds = self._ensure_workers(active_count, deadline if budget_first else pool_deadline)
                except TimeoutError:
                    if not budget_first:
                        raise
                    self._reap_workers(self._workers.keys() - previous)
                    startup_seconds = perf_counter() - call_start
                    failure = dict(phase='sampling', shot=0, type='ResourceLimit',
                                   message=_budget_message('max_seconds', max_seconds))
                else:
                    sampling_tick = perf_counter()
                    failure, printing, discarded = self._sample_chunks(
                        list(self._workers.values())[:active_count], batch, total_counters, shots, seed_u64,
                        offset, size, progress_every, queries_left, deadline, pool_deadline)
                    sampling_seconds = perf_counter() - sampling_tick - printing
            except BaseException:
                self._shutdown(abort=True)
                raise

            _native.include_file_execution_counters(self._compiled._execution.handle, total_counters)
            self._compiled._sync_execution()
            if _preparation:
                _accumulate_counters(total_counters, _preparation)
            summary = _native.file_batch_summary(batch)
            total_seconds = (monotonic() - total_start) if _started is not None else (perf_counter() - call_start)
            result = _build_run_result(
                self._compiled,
                summary=summary,
                shots=shots,
                seed=seed,
                workers=self._workers_count,
                offset=offset,
                failures=[failure] if failure else [],
                preparation_failed=False,
                used_counters=total_counters,
                total_seconds=total_seconds,
                sampling_seconds=sampling_seconds,
                startup_seconds=startup_seconds,
            )
            if discarded:
                result['resources']['discarded_queries'] = discarded
            return result
        finally:
            self._lock.release()

    def _shutdown(self, *, abort=False):
        self._closed = True
        _close_workers(self._workers, self._owner, abort=abort)
        self._finalizer.detach()

    def close(self):
        """Terminate and reap all worker processes; idempotent."""
        self._check_owner()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('ParallelSampler is already in use')
        try:
            self._shutdown()
        finally:
            self._lock.release()

    def __enter__(self):
        self._check_owner()
        if self._closed:
            raise RuntimeError('ParallelSampler is closed')
        return self

    def __exit__(self, *exc):
        self.close()
