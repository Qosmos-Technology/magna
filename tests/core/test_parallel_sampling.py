"""Tests for persistent multi-process CPU parallel sampling and C++ batch merging."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from functools import lru_cache
import gc
import importlib
from io import StringIO
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from random import Random
import re
import subprocess
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch
import weakref

from magna import (
    ControllerRegistry,
    ParallelSampler,
    _native,
    compile_circuit,
    load_circuit,
    load_controllers,
    parse_circuit,
    run,
)
from magna.file_api import main as cli_main

ROOT = Path(__file__).resolve().parents[2]


# Top-level picklable decoders used across spawn workers.
def xor_decoder(bits, config):
    parity = int(config.get('offset', 0))
    for bit in bits:
        parity ^= int(bit)
    return (parity,)


@lru_cache(maxsize=16)
def _cached_lookup(bits):
    return (int(bits[0]) ^ int(bits[-1]),)


def cached_decoder(bits, config):
    return _cached_lookup(tuple(bits))


def failing_decoder(bits, config):
    # Fails deterministically on a specific input syndrome pattern.
    target = tuple(config['fail_on'])
    if tuple(bits) == target:
        raise ValueError(f'injected decoder failure on {target}')
    return (int(bits[0]),)


def slow_decoder(bits, config):
    time.sleep(float(config.get('sleep', 0.05)))
    return (int(bits[0]),)


def counted_decoder(bits, config):
    if mp.current_process().name == 'magna-cpu-0':
        time.sleep(.002)
    with open(config['log'], 'a') as log:
        log.write('1\n')
    return (0,)


def _crash_worker(connection, worker_id, snapshot):
    os._exit(99)


def _hang_worker(connection, worker_id, snapshot):
    time.sleep(60)


def _mismatched_worker(connection, worker_id, snapshot):
    connection.send(('ready', '0' * 64))
    try:
        connection.recv()
    except EOFError:
        pass
    finally:
        connection.close()


def _assert_results_identical(test, first, second):
    for key in (
        'status', 'requested', 'completed', 'failed', 'not_attempted', 'seed', 'route',
        'estimates', 'standard_errors', 'estimates_scientific', 'standard_errors_scientific',
        'numerics', 'weights', 'efficiency', 'sampled_records', 'failures',
    ):
        test.assertEqual(first.get(key), second.get(key), f'mismatch in {key}')
    if 'partial_statistics' in first or 'partial_statistics' in second:
        test.assertEqual(first.get('partial_statistics'), second.get('partial_statistics'))
    test.assertEqual(first['resources']['queries'], second['resources']['queries'])


class ParallelSamplingTests(unittest.TestCase):
    def test_registered_decoder_rejects_source_edit_between_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            name = 'magna_registered_decoder'
            module = Path(folder) / (name + '.py')
            module.write_text('def decode(bits, config): return (0,)\n')
            self.addCleanup(sys.modules.pop, name, None)
            with patch.object(sys, 'path', [folder, *sys.path]):
                callback = importlib.import_module(name).decode
            registry = ControllerRegistry()
            registry.register('d', callback, version='1')
            circuit = parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[d] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                    controllers=registry)
            compiled = compile_circuit(circuit, task={'outputs': [1]}, ideal_state=parse_circuit('I 0'))
            first = run(compiled, shots=8, seed=7, workers=2)
            self.assertEqual(first['estimates']['error'], 0)
            before = compiled.queries
            module.write_text('def decode(bits, config): return (1,)  # changed\n')
            with self.assertRaisesRegex(ValueError, 'decoder module .*changed'):
                run(compiled, shots=8, seed=7, workers=2)
            self.assertEqual(compiled.queries, before)
            self.assertEqual(run(compiled, shots=8, seed=7)['estimates']['error'], 0)
            # A later registry snapshot must keep the identity from registration.
            copied = parse_circuit(circuit.to_text(), controllers=registry)
            with self.assertRaisesRegex(ValueError, 'decoder module .*changed'):
                ParallelSampler(compile_circuit(copied, task={'outputs': [1]}), workers=2)

    def test_parallel_run_excludes_other_threads_until_counters_are_merged(self):
        from magna import cpu_parallel
        compiled = self._native_task()
        original_wait = cpu_parallel.wait
        entered, release = Event(), Event()

        def paused_wait(*args, **kwargs):
            entered.set()
            if not release.wait(15):
                raise TimeoutError('concurrent call did not return')
            return original_wait(*args, **kwargs)

        with ParallelSampler(compiled, workers=2) as pool, ThreadPoolExecutor(max_workers=1) as executor:
            pool.run(8)  # Warm pool waits only after dispatching work.
            for reuse in (False, True):
                with self.subTest(reuse=reuse), patch.object(cpu_parallel, 'wait', paused_wait):
                    entered.clear()
                    release.clear()
                    before = compiled.queries
                    if reuse:
                        first = executor.submit(pool.run, 64, seed=7)
                    else:
                        first = executor.submit(run, compiled, shots=64, seed=7, workers=2)
                    try:
                        self.assertTrue(entered.wait(15))
                        with self.assertRaisesRegex(RuntimeError, 'in use by another thread'):
                            run(compiled, shots=1)
                        with self.assertRaisesRegex(RuntimeError, 'in use by another thread'):
                            compiled.sample(Random(1))
                    finally:
                        release.set()
                    result = first.result(timeout=30)
                    self.assertEqual((result['status'], result['completed']), ('complete', 64))
                    self.assertEqual(compiled.queries, before + result['resources']['queries'])
                    self.assertEqual(run(compiled, shots=1)['status'], 'complete')

    def test_import_uses_original_module_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            installed = root / 'installed'
            installed.mkdir()
            name = 'magna_test_dec'
            self.addCleanup(sys.modules.pop, name, None)
            module = installed / (name + '.py')
            module.write_text('def decode(bits, config): return (0,)\n')
            (root / module.name).write_text('def decode(bits, config): return (1,)\n')
            spec = root / 'controllers.json'
            spec.write_text(json.dumps({'bindings': {'d': {'version': '1', 'import': name + ':decode'}}}))
            with patch.object(sys, 'path', [str(installed), *sys.path]):
                registry = load_controllers(spec)
            circuit = parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[d] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                    controllers=registry)
            compiled = compile_circuit(circuit, task={'outputs': [1]}, ideal_state=parse_circuit('I 0'))
            with self.subTest('shadowed'):
                self.assertEqual(run(compiled, shots=4, workers=2)['estimates']['error'], 0)
            module.write_text('def decode(bits, config): return (1,)  # edited\n')
            with self.assertRaisesRegex((RuntimeError, ValueError), 'decoder module'):
                run(compiled, shots=4, workers=2)

    def test_query_budget_limits_actual_work_and_retains_prefix(self):
        for limit in (5, 15, 16):
            with self.subTest(limit=limit):
                result = run(parse_circuit('I 0'), shots=16, workers=4, options={'max_queries': limit})
                self.assertEqual(result['completed'], limit)
                self.assertEqual(result['resources']['queries'], limit)
                self.assertEqual(result['status'], 'complete' if limit == 16 else 'failed')
                if limit < 16:
                    self.assertIn(f'max_queries = {limit}', result['failures'][0]['message'])
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'calls'
            registry = ControllerRegistry()
            registry.register('d', counted_decoder, version='1', config={'log': str(log)})
            circuit = parse_circuit('H 0\nM 0\nDETECTOR rec[-1]\nCONTROL[d] det[0] -> ctrl[0]\nCX ctrl[0] 1',
                                    controllers=registry)
            result = run(circuit, shots=1024, workers=2, options={'max_queries': 128})
            self.assertEqual(result['completed'], 64)
            self.assertEqual(result['resources']['queries'], 128)
            self.assertEqual(len(log.read_text().splitlines()), 64)

    def test_query_reservation_releases_unused_output_queries(self):
        circuit = parse_circuit('X 0\nM 0\nDETECTOR rec[-1]\nPOSTSELECT det[0]')
        result = run(circuit, shots=80, workers=3, ideal_state=parse_circuit('I 0'),
                     task={'observables': [[0, 1]]}, options={'max_queries': 80})
        self.assertEqual((result['status'], result['resources']['queries']), ('complete', 80))

    def test_time_budget_covers_startup_and_preserves_partial_chunk(self):
        compiled = compile_circuit(parse_circuit('I 0'), options={'max_seconds': .1})
        before = {p.pid for p in mp.active_children()}
        with self.subTest('startup'), patch('magna.cpu_parallel._worker_main', _hang_worker):
            with ParallelSampler(compiled, workers=2, timeout=2) as pool:
                r = pool.run(16)
                self.assertEqual(r['failures'][0]['type'], 'ResourceLimit')
                self.assertEqual(r['completed'], 0)
                self.assertFalse(pool._closed)
                self.assertEqual(before, {p.pid for p in mp.active_children()})
        compiled = compile_circuit(self._decoder_task(slow_decoder, config={'sleep': .04})._source_circuit,
                                   task={'outputs': [0], 'sample_records': [0]}, options={'max_seconds': .6})
        with ParallelSampler(compiled, workers=2, timeout=8) as pool:
            pool.run(2)
            r = pool.run(1024)
            self.assertEqual(r['status'], 'failed')
            self.assertGreater(r['completed'], 0)
            self.assertLess(r['completed'], 64)
            self.assertEqual(len(r['sampled_records']), r['completed'])
            self.assertEqual(r['failures'][0]['shot'], r['completed'])
            self.assertIsNotNone(r['partial_statistics']['estimates'])

    def test_reconfigured_preparation_failure_is_reported(self):
        compiled = compile_circuit(parse_circuit('H 0\nT 0\nH 0\nM 0'))
        compiled.options['max_path_bits'] = 0
        r = run(compiled, shots=8, workers=2)
        self.assertEqual((r['status'], r['completed'], r['failed'], r['not_attempted']), ('failed', 0, 0, 8))
        self.assertEqual(r['failures'][0]['phase'], 'preparation')
        self.assertEqual(r['failures'][0]['type'], 'ResourceLimit')
        serial = run(compiled, shots=8)
        for field in ('status', 'completed', 'failed', 'not_attempted', 'failures'):
            self.assertEqual(serial[field], r[field])
        del compiled.options['max_path_bits']
        self.assertEqual(run(compiled, workers=2)['status'], 'complete')

    def test_progress_exact_prefix_and_offset(self):
        compiled = self._native_task(importance=True, observables=True, sample_records=True)
        with ParallelSampler(compiled, workers=2, timeout=20) as p:
            ref = p.run(shots=80, offset=11, seed=42)
            with redirect_stderr(StringIO()) as stream:
                r = p.run(shots=80, offset=11, seed=42, progress_every=3)
            _assert_results_identical(self, ref, r)
            counts = [int(n) for n in re.findall(r'\[(\d+)/80\]', stream.getvalue())]
            with self.subTest('progress'):
                self.assertEqual(counts, [*range(3, 80, 3), 80])
            self.assertEqual(r['offset'], 11)
            prefix = p.run(3, seed=42, offset=11)
            if prefix['efficiency']['kappa'] is not None:
                self.assertIn(f"kappa={prefix['efficiency']['kappa']:.6g}", stream.getvalue().splitlines()[0])
            first = p.run(24, seed=42, offset=11)
            rest = p.run(56, seed=42, offset=35)
            self.assertEqual(r['sampled_records'], first['sampled_records'] + rest['sampled_records'])

    def test_benchmark_rejects_partial_results_and_empty_partitions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'c.magna').write_text('I 0')
            (root / 'task.json').write_text('{}')
            for shots, options, message in ((16, {'max_queries': 1}, 'failed'), (1, {}, 'workers'),
                                            (16, {'invalid': 1}, 'invalid')):
                with self.subTest(shots=shots, options=options):
                    (root / 'run.json').write_text(json.dumps(dict(circuit='c.magna', task='task.json',
                                                                   options=options)))
                    proc = subprocess.run([sys.executable, str(ROOT / 'scripts/benchmark_parallel_sampling.py'),
                                           str(root), '--workers', '2', '--shots', str(shots),
                                           '--warmup', '1', '--repeats', '1'],
                                          capture_output=True, text=True, timeout=8)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(message, proc.stderr)
                    self.assertNotIn('parity=', proc.stdout)

    def test_benchmark_reports_cold_and_steady_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'report.json'
            subprocess.run([sys.executable, str(ROOT / 'scripts/benchmark_parallel_sampling.py'),
                            str(ROOT / 'examples/bh2-T'), '--workers', '2', '--shots', '35',
                            '--warmup', '3', '--repeats', '2', '--output', str(output)],
                           check=True, timeout=60, capture_output=True, text=True)
            task = json.loads(output.read_text())['tasks'][0]
            row, = task['rows']
            for group in (task['serial'], row['parallel'], row['naive']):
                self.assertGreater(group['startup_seconds'], 0)
                self.assertGreater(group['end_to_end_seconds'], group['startup_seconds'])
                self.assertEqual(len(group['runs']), 2)
                for result in group['runs']:
                    self.assertEqual(result['completed'], 35)
                    self.assertGreater(result['queries'], 0)
                    self.assertIn('cpu_seconds', result)
                    self.assertIn('rss_kib', result)
            self.assertEqual(row['ratio_vs_naive'], row['naive_seconds'] / row['parallel_seconds'])

    def test_indexed_draws_match_with_and_without_frame_reuse(self):
        from tests.support import native_testing
        testing = native_testing.load()
        for importance in (False, True):
            results = []
            for budget in (0, 16 << 20):
                compiled = self._native_task(importance=importance, observables=True)
                compiled._configure_execution()
                handle = compiled._execution.handle
                testing.frame_table(handle, budget)
                batch = _native.make_file_batch(True)
                _native.advance_file_batch_indexed(handle, batch, 42, 0, 256)
                self.assertEqual(testing.frame_table(handle, None)[1] > 0, bool(budget))
                results.append((_native.file_batch_summary(batch), _native.file_execution_counters(handle)['queries']))
            self.assertEqual(results[0], results[1])

    def _native_task(self, *, importance=False, observables=False, sample_records=False):
        text = (
            'H 0\nT 0\nH 1\nCX 0 1\n'
            'X_ERROR(1/8) 0\nZ_ERROR(1/10) 1\n'
            'M 1\nDETECTOR rec[-1]\n'
        )
        task = {'outputs': [0]}
        if observables:
            task['observables'] = [[1, 0], [0, 1]]
        if sample_records:
            task['sample_records'] = [0]
        return compile_circuit(
            parse_circuit(text),
            task=task,
            ideal_state=parse_circuit('H 0\nT 0'),
            sampling={'method': 'importance', 'proposal_scale': '2'} if importance else None,
        )

    def _decoder_task(self, callback=xor_decoder, *, config=None, history_sampler='affine_support', importance=False):
        registry = ControllerRegistry()
        registry.register('dec', callback, version='1.0', config=config or {})
        circuit = parse_circuit(
            'H 0\nT 0\nCX 0 1\nX_ERROR(1/5) 0\nZ_ERROR(1/6) 1\n'
            'M 1\nDETECTOR rec[-1]\n'
            'CONTROL[dec] det[0] -> ctrl[0]\n'
            'CX ctrl[0] 0',
            controllers=registry,
        )
        return compile_circuit(
            circuit,
            task={'outputs': [0]},
            ideal_state=parse_circuit('H 0\nT 0'),
            options={'history_sampler': history_sampler},
            sampling={'method': 'importance', 'proposal_scale': '2'} if importance else None,
        )

    def test_native_indexed_batch_and_merge_match_single_pass(self):
        for importance in (False, True):
            with self.subTest(importance=importance):
                compiled = self._native_task(importance=importance, observables=True, sample_records=True)
                handle = compiled._execution.handle
                full = _native.make_file_batch(True)
                _native.advance_file_batch_indexed(handle, full, 12345, 7, 53)

                left = _native.make_file_batch(True)
                right = _native.make_file_batch(True)
                _native.advance_file_batch_indexed(handle, left, 12345, 7, 19)
                _native.advance_file_batch_indexed(handle, right, 12345, 7 + 19, 34)
                merged = _native.make_file_batch(True)
                _native.merge_file_batch(merged, _native.export_file_batch(left))
                _native.merge_file_batch(merged, _native.export_file_batch(right))

                a = _native.file_batch_summary(full)
                b = _native.file_batch_summary(merged)
                self.assertEqual(a['completed'], b['completed'])
                self.assertEqual(a['sampled_records'], b['sampled_records'])
                for sec in ('estimates', 'standard_errors'):
                    for field in ('acceptance', 'error', 'conditional_error'):
                        self.assertAlmostEqual(a[sec][field], b[sec][field], places=13)
                    for x, y in zip(a[sec]['moments'], b[sec]['moments']):
                        self.assertAlmostEqual(x, y, places=13)
                self.assertAlmostEqual(a['weights']['ess'], b['weights']['ess'], places=11)

    def test_reproducibility_across_worker_counts_and_progress_every(self):
        for importance in (False, True):
            compiled = self._native_task(importance=importance, observables=True, sample_records=True)
            with self.subTest(importance=importance):
                with ParallelSampler(compiled, workers=1, timeout=60) as p1:
                    r1 = p1.run(shots=64, seed=20261221)
                with ParallelSampler(compiled, workers=2, timeout=60) as p2:
                    r2 = p2.run(shots=64, seed=20261221)
                with ParallelSampler(compiled, workers=4, timeout=60) as p4:
                    buf = StringIO()
                    with redirect_stderr(buf):
                        r4 = p4.run(shots=64, seed=20261221, progress_every=16)
                r_run = run(compiled, shots=64, seed=20261221, workers=3)
                _assert_results_identical(self, r1, r2)
                _assert_results_identical(self, r1, r4)
                _assert_results_identical(self, r1, r_run)
                self.assertEqual(r4['workers'], 4)
                self.assertEqual(r_run['workers'], 3)
                self.assertGreaterEqual(buf.getvalue().count('kappa='), 4)
                self.assertIn('startup_seconds', r4['timings'])

    def test_negative_and_wide_seeds_and_offset_reuse(self):
        compiled = self._native_task()
        with ParallelSampler(compiled, workers=2, timeout=60) as pool:
            first = pool.run(shots=32, seed=-42, offset=0)
            pids = {w.process.pid for w in pool._workers.values()}
            second = pool.run(shots=32, seed=-42, offset=0)
            self.assertEqual(pids, {w.process.pid for w in pool._workers.values()})
            self.assertEqual(second['timings']['startup_seconds'], 0.0)
            _assert_results_identical(self, first, second)

            shifted = pool.run(shots=32, seed=-42, offset=100)
            wide = pool.run(shots=32, seed=1 << 100, offset=0)
            self.assertEqual(shifted['completed'], 32)
            self.assertEqual(wide['completed'], 32)
            self.assertNotEqual(first['estimates'], shifted['estimates'])

    def test_python_decoders_top_level_cached_and_controllers_json(self):
        for history_sampler in ('affine_support', 'exact_marginal'):
            compiled = self._decoder_task(cached_decoder, history_sampler=history_sampler, importance=True)
            with self.subTest(history_sampler=history_sampler):
                with ParallelSampler(compiled, workers=1, timeout=60) as p1, \
                     ParallelSampler(compiled, workers=3, timeout=60) as p3:
                    a = p1.run(shots=48, seed=7)
                    b = p3.run(shots=48, seed=7)
                _assert_results_identical(self, a, b)
                self.assertEqual(a['status'], 'complete')
                self.assertEqual(a['completed'], 48)
                self.assertGreater(b['timings']['decoder_seconds'], 0.0)

        # Packaged task with controllers.json and local decoder module (examples/dk).
        dk = ROOT / 'examples/dk'
        sys.path.insert(0, str(dk))
        try:
            controllers = load_controllers(dk / 'controllers.json')
            compiled_dk = compile_circuit(dk / 'physical.magna', task=dk / 'task.json', controllers=controllers)
        finally:
            if sys.path and sys.path[0] == str(dk):
                sys.path.pop(0)
        # Even after removing dk from sys.path, spawned workers must still find decoder.decoder:decode.
        with ParallelSampler(compiled_dk, workers=2, timeout=60) as p2, \
             ParallelSampler(compiled_dk, workers=4, timeout=60) as p4:
            a = p2.run(shots=64, seed=11)
            b = p4.run(shots=64, seed=11)
        _assert_results_identical(self, a, b)
        self.assertEqual(a['status'], 'complete')
        self.assertEqual(a['completed'], 64)

    def test_unpicklable_local_decoder_fails_fast_before_spawn(self):
        registry = ControllerRegistry()
        registry.register('local', lambda bits, config: (0,), version='1.0')
        compiled = compile_circuit(
            parse_circuit('M 0\nDETECTOR rec[-1]\nCONTROL[local] det[0] -> ctrl[0]\nCX ctrl[0] 0',
                          controllers=registry),
            task={'outputs': [0]},
        )
        before = {p.pid for p in mp.active_children()}
        with self.assertRaisesRegex(ValueError, 'not picklable'):
            ParallelSampler(compiled, workers=2)
        with self.assertRaisesRegex(ValueError, 'not picklable'):
            run(compiled, shots=8, workers=2)
        self.assertEqual(before, {p.pid for p in mp.active_children()})

    def test_conditional_noise_terminal_recovery_and_error_observables(self):
        # Conditional guarded noise
        guarded = compile_circuit(
            parse_circuit('H 0\nM 0\nX_ERROR(1/3) rec[-1] 1\nM 1\nX_ERROR(1/2) rec[-1] 2'),
            task={'outputs': [2]},
            ideal_state=parse_circuit('I 0'),
        )
        _assert_results_identical(self, run(guarded, shots=48, seed=5, workers=2),
                                  run(guarded, shots=48, seed=5, workers=4))

        # Classical error_observables
        classical = compile_circuit(
            parse_circuit('X_ERROR(1/5) 0\nM(1/7) 0\nOBSERVABLE_INCLUDE(0) rec[-1]'),
            task={'outputs': [], 'error_observables': [0]},
        )
        _assert_results_identical(self, run(classical, shots=48, seed=9, workers=2),
                                  run(classical, shots=48, seed=9, workers=4))

        # Terminal recovery + ideal_state with postselection
        auxiliary = dict(
            circuit=parse_circuit('H 0 1 2 3 4\nCCZ 0 3 4\nCCZ 1 2 4\nH 4'),
            outputs=[0, 1, 2, 3],
            postselection={4: 0},
        )
        projected = compile_circuit(parse_circuit('X_ERROR(1/10) 0\nI 1 2 3'), ideal_state=auxiliary)
        _assert_results_identical(self, run(projected, shots=32, seed=13, workers=2),
                                  run(projected, shots=32, seed=13, workers=4))

    def test_deterministic_decoder_failure_preserves_exact_prefix(self):
        compiled = self._decoder_task(failing_decoder, config={'fail_on': [1]})
        r2 = run(compiled, shots=64, seed=7, workers=2)
        r4 = run(compiled, shots=64, seed=7, workers=4)
        self.assertEqual(r2['status'], 'failed')
        self.assertEqual(r4['status'], 'failed')
        self.assertIsNone(r2['estimates'])
        self.assertIn('partial_statistics', r2)
        self.assertEqual(r2['failures'][0]['type'], 'ValueError')
        self.assertIn('injected decoder failure', r2['failures'][0]['message'])
        _assert_results_identical(self, r2, r4)

    def test_max_queries_and_max_seconds_budgets(self):
        # max_queries
        compiled_q = compile_circuit(
            parse_circuit('H 0\nT 0\nX_ERROR(1/8) 0'),
            ideal_state=parse_circuit('H 0\nT 0'),
            options={'max_queries': 6},
        )
        res_q = run(compiled_q, shots=200, seed=3, workers=2)
        self.assertEqual(res_q['status'], 'failed')
        self.assertEqual(res_q['failures'][0]['type'], 'ResourceLimit')
        self.assertLess(res_q['completed'], 200)
        self.assertIn('partial_statistics', res_q)

        # max_seconds with slow decoder
        compiled_t = compile_circuit(
            self._decoder_task(slow_decoder, config={'sleep': 0.08})._source_circuit,
            task={'outputs': [0]},
            ideal_state=parse_circuit('H 0\nT 0'),
            options={'max_seconds': 0.15},
        )
        res_t = run(compiled_t, shots=64, seed=3, workers=2)
        self.assertEqual(res_t['status'], 'failed')
        self.assertEqual(res_t['failures'][0]['type'], 'ResourceLimit')
        self.assertLess(res_t['completed'], 64)
        self.assertIn('partial_statistics', res_t)

    def test_worker_crash_timeout_interrupt_mismatch_and_gc_reap_children(self):
        compiled = self._native_task()
        before = {p.pid for p in mp.active_children()}

        with patch('magna.cpu_parallel._worker_main', _mismatched_worker):
            pool = ParallelSampler(compiled, workers=2, timeout=20)
            with self.assertRaisesRegex(RuntimeError, 'rebuilt execution plan differs'):
                pool.run(shots=8)
            self.assertTrue(pool._closed)
            self.assertEqual(before, {p.pid for p in mp.active_children()})

        with patch('magna.cpu_parallel._worker_main', _crash_worker):
            pool = ParallelSampler(compiled, workers=2, timeout=20)
            with self.assertRaisesRegex(RuntimeError, 'exited during startup'):
                pool.run(shots=8)
            self.assertTrue(pool._closed)
            self.assertEqual(before, {p.pid for p in mp.active_children()})

        with patch('magna.cpu_parallel._worker_main', _hang_worker):
            pool = ParallelSampler(compiled, workers=2, timeout=1.5)
            with self.assertRaises(TimeoutError):
                pool.run(shots=8)
            self.assertTrue(pool._closed)
            self.assertEqual(before, {p.pid for p in mp.active_children()})

        # KeyboardInterrupt reaps started workers
        pool = ParallelSampler(compiled, workers=2, timeout=30)
        pool.run(shots=8)
        pids = {w.process.pid for w in pool._workers.values()}
        with patch('magna.cpu_parallel.wait', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                pool.run(shots=64)
        with ThreadPoolExecutor(max_workers=1) as executor:
            self.assertEqual(executor.submit(run, compiled, shots=1).result(timeout=10)['status'], 'complete')
        self.assertTrue(pool._closed)
        self.assertFalse(pids & {p.pid for p in mp.active_children()})

        # GC finalizer reaps unclosed pool
        unclosed = ParallelSampler(compiled, workers=2, timeout=30)
        unclosed.run(shots=8)
        pids = {w.process.pid for w in unclosed._workers.values()}
        ref = weakref.ref(unclosed)
        finalizer = unclosed._finalizer
        del unclosed
        gc.collect()
        self.assertIsNone(ref())
        self.assertFalse(finalizer.alive)
        self.assertFalse(pids & {p.pid for p in mp.active_children()})

    def test_validation_option_edits_concurrency_and_compiled_counters(self):
        compiled = self._native_task()
        for bad in (0, -1, True, 1.5, '2'):
            with self.subTest(workers=bad):
                with self.assertRaises(ValueError):
                    ParallelSampler(compiled, workers=bad)
                with self.assertRaises(ValueError):
                    run(compiled, shots=4, workers=bad)
        for bad_timeout in (0, -1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                ParallelSampler(compiled, workers=2, timeout=bad_timeout)

        before_queries = compiled.queries
        with ParallelSampler(compiled, workers=2, timeout=30) as pool:
            res = pool.run(shots=16, seed=1)
            self.assertGreater(res['resources']['queries'], 0)
            self.assertEqual(compiled.queries, before_queries + res['resources']['queries'])
            with self.assertRaises(ValueError):
                pool.run(shots=2, offset=(1 << 64) - 1)
            with pool._lock:
                with self.assertRaisesRegex(RuntimeError, 'already in use'):
                    pool.run(shots=4)
            compiled.options['max_terms'] = 17
            with self.assertRaisesRegex(ValueError, 'options changed'):
                pool.run(shots=4)
        pool.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            pool.run(shots=4)

    def test_cli_and_task_runner_workers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out1 = root / 'cli.json'
            code = cli_main([
                'run', str(ROOT / 'tests/fixtures/basic/t_interference.magna'),
                '--task', str(ROOT / 'tests/fixtures/basic/t_interference.task.json'),
                '--shots', '16', '--seed', '7', '--workers', '2', '--output', str(out1),
            ])
            self.assertEqual(code, 0)
            data = json.loads(out1.read_text())
            self.assertEqual(data['status'], 'complete')
            self.assertEqual(data['workers'], 2)
            self.assertAlmostEqual(data['estimates']['acceptance'], (2 + math.sqrt(2)) / 4, places=12)

            out2 = root / 'dk.json'
            env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / 'core'), str(ROOT))))
            proc = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/run_task.py'), str(ROOT / 'examples/dk'),
                 '--shots', '32', '--seed', '7', '--workers', '2', '--output', str(out2)],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            dk_res = json.loads(out2.read_text())
            self.assertEqual(dk_res['status'], 'complete')
            self.assertEqual(dk_res['workers'], 2)
            self.assertEqual(dk_res['completed'], 32)


if __name__ == '__main__':
    unittest.main()
