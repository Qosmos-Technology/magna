"""Single-host CPU parallel sampling with persistent worker processes.

Each worker runs the single-threaded native sampler in its own process, with an
isolated heap and Python interpreter (GIL), draws faults and histories from an
indexed Philox4x32-10 stream, and returns compact C++ FileBatch statistics for
deterministic chunk-order merging in the parent.
"""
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
    used = {inst.control_name for inst in circuit.analysis.external_instructions}
    if not used:
        return ()
    entries = []
    for name in sorted(used):
        binding = circuit.controllers.resolve(name)
        if binding._import_spec is not None:
            paths = list(binding._search_paths)
            module_name = binding._import_spec.partition(':')[0]
            for extra in _module_search_paths(module_name):
                if extra not in paths:
                    paths.append(extra)
            entries.append(('import', binding.name, binding.version, binding._config_json,
                            binding._import_spec, tuple(paths)))
        else:
            try:
                payload = pickle.dumps(binding.callback)
            except Exception as exc:
                raise ValueError(
                    f'controller binding {name!r} is not picklable for parallel worker processes; '
                    'define it at module top level or load it with load_controllers()'
                ) from exc
            extra = _module_search_paths(getattr(binding.callback, '__module__', None))
            entries.append(('pickle', binding.name, binding.version, binding._config_json, payload, extra))
    return tuple(entries)


def _restore_controllers(entries):
    if not entries:
        return None
    from .circuit_file import ControllerRegistry
    registry = ControllerRegistry()
    for entry in entries:
        kind, name, version, config_json, target, search_paths = entry
        for path in reversed(search_paths):
            if path and path not in sys.path:
                sys.path.insert(0, path)
        if kind == 'import':
            module_name, _, func_name = target.partition(':')
            callback = getattr(importlib.import_module(module_name), func_name)
        elif kind == 'pickle':
            callback = pickle.loads(target)
        else:
            raise ValueError(f'unknown controller snapshot kind: {kind!r}')
        binding = registry.register(name, callback, version=version, config=json.loads(config_json))
        if kind == 'import':
            object.__setattr__(binding, '_import_spec', target)
            object.__setattr__(binding, '_search_paths', tuple(search_paths))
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


def _make_chunks(shots, offset, chunk_size):
    chunks = []
    pos = 0
    index = 0
    while pos < shots:
        count = min(chunk_size, shots - pos)
        chunks.append((index, offset + pos, count))
        pos += count
        index += 1
    return chunks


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
        _, chunk_index, seed_u64, offset, count, max_queries, max_seconds = command
        run_options = dict(base_options)
        if max_queries is not None:
            run_options['max_queries'] = max_queries
        if max_seconds is not None:
            run_options['max_seconds'] = max_seconds
        _native.configure_file_execution(handle, run_options)
        _native.begin_file_execution_run(handle)
        before = _native.file_execution_counters(handle)
        batch = _native.make_file_batch(True)
        failure = None
        try:
            _native.advance_file_batch_indexed(handle, batch, seed_u64, offset, count)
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
    in_flight: tuple | None = None  # (chunk_index, chunk_offset, chunk_count)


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

    def run(self, shots=1, *, seed=0, offset=0, progress_every=None, _started=None, _include_compilation=False):
        """Sample ``shots`` histories across the worker processes and return a standard result dictionary."""
        from . import _native
        from .file_api import _RUN_COUNTERS, _build_run_result, _print_sampling_progress

        self._check_owner()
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
            max_seconds = self._options.get('max_seconds')
            # When run() also compiled, max_seconds includes compilation (matching serial run()).
            budget_start = total_start
            budget_deadline = None if max_seconds is None else budget_start + max_seconds

            chunk_size = _chunk_size(self._compiled.route, shots)
            chunks = _make_chunks(shots, offset, chunk_size)
            active_count = min(self._workers_count, len(chunks))

            startup_seconds = 0.0
            sampling_seconds = 0.0
            batch = _native.make_file_batch(True)
            total_counters = _empty_counters()
            failures = []

            try:
                startup_seconds = self._ensure_workers(active_count, pool_deadline)

                sampling_tick = perf_counter()
                idle_workers = [w for w in list(self._workers.values())[:active_count]]
                in_flight = {}  # worker_id -> _Worker
                completed_buffer = {}  # chunk_index -> (encoded, delta, failure)
                next_dispatch = 0
                next_commit = 0
                stop_index = len(chunks)
                stop_reason = None  # ('ResourceLimit', message) when parent-level budget triggers
                next_progress = progress_every

                def dispatch_available():
                    nonlocal next_dispatch, stop_index, stop_reason
                    while idle_workers and next_dispatch < stop_index:
                        if budget_deadline is not None and monotonic() >= budget_deadline:
                            stop_index = next_commit
                            stop_reason = ('ResourceLimit', 'run reached its time budget between quantum queries')
                            return
                        if max_queries is not None and total_counters['queries'] >= max_queries:
                            stop_index = next_commit
                            stop_reason = ('ResourceLimit', 'run reached its quantum-query budget')
                            return
                        worker = idle_workers.pop(0)
                        c_idx, c_offset, c_count = chunks[next_dispatch]
                        next_dispatch += 1
                        rem_queries = None if max_queries is None else max(1, max_queries - total_counters['queries'])
                        rem_seconds = None if budget_deadline is None else max(1e-6, budget_deadline - monotonic())
                        worker.in_flight = (c_idx, c_offset, c_count)
                        worker.connection.send(('chunk', c_idx, seed_u64, c_offset, c_count, rem_queries, rem_seconds))
                        in_flight[worker.worker_id] = worker

                def commit_ready():
                    nonlocal next_commit, next_progress, stop_index, stop_reason, sampling_tick, sampling_seconds
                    while next_commit in completed_buffer:
                        if stop_reason is not None and next_commit >= stop_index:
                            return
                        encoded, delta, failure = completed_buffer.pop(next_commit)
                        _native.merge_file_batch(batch, encoded)
                        _accumulate_counters(total_counters, delta)
                        completed_count = _native.file_batch_efficiency(batch)['completed']
                        next_commit += 1
                        if progress_every is not None and next_progress is not None and (
                                completed_count >= next_progress or completed_count == shots):
                            sampling_seconds += perf_counter() - sampling_tick
                            _print_sampling_progress(
                                completed_count, shots,
                                self._compiled.options['history_sampler'],
                                _native.file_batch_efficiency(batch),
                            )
                            sampling_tick = perf_counter()
                            if completed_count >= shots:
                                next_progress = None
                            else:
                                while next_progress <= completed_count:
                                    next_progress += progress_every
                        if failure is not None:
                            err_type, err_msg, _, _, _ = failure
                            failures.append(dict(phase='sampling', shot=completed_count,
                                                 type=err_type, message=err_msg))
                            stop_index = next_commit
                            return
                        if max_queries is not None and total_counters['queries'] >= max_queries and next_commit < len(chunks):
                            stop_index = next_commit
                            stop_reason = ('ResourceLimit', 'run reached its quantum-query budget')
                            return
                        if budget_deadline is not None and monotonic() >= budget_deadline and next_commit < len(chunks):
                            stop_index = next_commit
                            stop_reason = ('ResourceLimit', 'run reached its time budget between quantum queries')
                            return

                dispatch_available()
                while next_commit < stop_index and (in_flight or next_dispatch < stop_index):
                    # Abort any workers running chunks strictly beyond the earliest failure/stop point.
                    excess = [wid for wid, w in in_flight.items() if w.in_flight[0] >= stop_index]
                    if excess:
                        for wid in excess:
                            in_flight.pop(wid, None)
                        self._reap_workers(excess, abort=True)
                    if not in_flight:
                        if stop_reason is not None or failures:
                            break
                        dispatch_available()
                        if not in_flight:
                            break

                    wait_deadline = pool_deadline
                    if budget_deadline is not None:
                        wait_deadline = budget_deadline if wait_deadline is None else min(wait_deadline, budget_deadline)
                    remaining = None if wait_deadline is None else max(0.0, wait_deadline - monotonic())
                    if remaining == 0.0:
                        if pool_deadline is not None and monotonic() >= pool_deadline:
                            raise TimeoutError('CPU parallel sampling exceeded timeout')
                        stop_index = next_commit
                        stop_reason = ('ResourceLimit', 'run reached its time budget between quantum queries')
                        break

                    handles = [w.connection for w in in_flight.values()]
                    handles += [w.process.sentinel for w in in_flight.values()]
                    ready = wait(handles, timeout=remaining)
                    if not ready:
                        if pool_deadline is not None and monotonic() >= pool_deadline:
                            raise TimeoutError('CPU parallel sampling exceeded timeout')
                        stop_index = next_commit
                        stop_reason = ('ResourceLimit', 'run reached its time budget between quantum queries')
                        break

                    for wid, worker in list(in_flight.items()):
                        if worker.connection in ready:
                            try:
                                message = worker.connection.recv()
                            except (EOFError, OSError) as exc:
                                raise RuntimeError(f'CPU worker {wid} disconnected') from exc
                            kind = message[0]
                            if kind == 'error':
                                raise RuntimeError(f'CPU worker {wid} failed:\n{message[1]}')
                            if kind != 'chunk_done':
                                raise RuntimeError(f'CPU worker {wid} sent unexpected message {kind!r}')
                            _, c_idx, encoded, delta, failure = message
                            in_flight.pop(wid)
                            worker.in_flight = None
                            idle_workers.append(worker)
                            completed_buffer[c_idx] = (encoded, delta, failure)
                            if failure is not None:
                                stop_index = min(stop_index, c_idx + 1)
                        elif worker.process.sentinel in ready:
                            worker.process.join()
                            raise RuntimeError(f'CPU worker {wid} exited unexpectedly (code {worker.process.exitcode})')

                    commit_ready()
                    if failures or stop_reason is not None:
                        break
                    dispatch_available()

                # Cleanly reap any workers still running discarded in-flight chunks after stop/failure.
                if in_flight:
                    aborted = list(in_flight.keys())
                    in_flight.clear()
                    self._reap_workers(aborted, abort=True)

                if not failures and stop_reason is not None:
                    completed_count = _native.file_batch_efficiency(batch)['completed']
                    failures.append(dict(phase='sampling', shot=completed_count,
                                         type=stop_reason[0], message=stop_reason[1]))

                sampling_seconds += perf_counter() - sampling_tick
            except BaseException:
                self._shutdown(abort=True)
                raise

            _native.include_file_execution_counters(self._compiled._execution.handle, total_counters)
            state = self._compiled._sync_execution()
            used = ({name: state[name] for name in _RUN_COUNTERS}
                    if _include_compilation else total_counters)
            summary = _native.file_batch_summary(batch)
            total_seconds = (monotonic() - total_start) if _started is not None else (perf_counter() - call_start)
            return _build_run_result(
                self._compiled,
                summary=summary,
                shots=shots,
                seed=seed,
                workers=self._workers_count,
                failures=failures,
                preparation_failed=False,
                used_counters=used,
                total_seconds=total_seconds,
                sampling_seconds=sampling_seconds,
                startup_seconds=startup_seconds,
            )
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
