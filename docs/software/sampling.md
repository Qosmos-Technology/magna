# Sampling methods

A run draws random faults, and for tasks with external decoders also draws the
measurement bits those decoders read. Two independent choices control these draws:
the *noise proposal* (physical or importance) and the *history sampler*
(`affine_support` or `exact_marginal`). Everything else in a draw is exact.

To use several CPU cores, see [parallel sampling](#parallel-sampling).
The experimental [CUDA sampler](cuda.md) runs physical and importance sampling of supported tasks on an NVIDIA GPU.

## Physical sampling

By default faults are drawn from the error model declared in the circuit.
No configuration is needed:

```python
from magna import run

result = run("physical.magna", ideal_state="ideal.magna", shots=1000, seed=7)
```

Each draw contributes its exact accepted mass and error mass; estimates are plain means.
Physical sampling is the right choice when failures are frequent enough to appear
in the available shots.

## Importance sampling

When logical failures come from rare combinations of faults, most physical draws contain
no fault and contribute nothing to the error estimate.
Importance sampling multiplies every eligible error probability by a common `proposal_scale`
and corrects each draw by its exact likelihood ratio, so the estimates stay unbiased.

```python
from magna import run

result = run(
    "physical.magna",
    ideal_state="ideal.magna",
    sampling={"method": "importance", "proposal_scale": "10"},
    shots=1000,
    seed=7,
)
```

On the command line, save the same object as `sampling.json`:

```sh
magna run physical.magna --ideal-state ideal.magna --sampling sampling.json --shots 1000 --seed 7
```

`sampling` is run configuration: it changes neither the circuit's error model nor the task.
`{"method": "physical"}` is the explicit default.

### What the scale changes

For every eligible noise category with physical total error probability `p`,
the proposal uses `q = proposal_scale * p`. Relative rates between channels and the
proportions of alternatives within a channel are preserved.

| Category | Under the proposal |
|---|---|
| Unguarded Pauli channel or correlated chain with `0 < p < 1` | Total probability scaled |
| Measurement report flip with `0 < p < 1` | Scaled |
| Probability exactly 0 or 1 | Unchanged |
| Channel guarded by a `rec` or `ctrl` bit ([conditional error channel](noise.md#conditional-error-channels)) | Unchanged |
| Decoder-input bits, ideal target, recovery | Unchanged |

`proposal_scale` is an exact rational, given as a decimal or fraction string.
Every scaled probability must stay below one; otherwise the configuration is rejected.
The result's `sampling` section reports how many categories were scaled and how many were left unchanged.

### Weights

A category with physical probability `p` and proposal probability `q` contributes
a factor `p/q` when its error occurs and `(1-p)/(1-q)` when it does not.
The product over categories is the draw's noise weight `w`.
Estimates are `mean(w * acceptance)` and `mean(w * error)`, and the conditional error is their ratio.
Weighted acceptance is not clipped: finite-sample estimates can exceed one even for an always-accepted task.
`weights.ess` reports `(sum w)^2 / sum(w^2)`.

### Choosing the scale

A good scale makes the typical draw contain about as many faults as a typical failure needs.
Too small a scale wastes draws on fault-free runs; too large a scale produces heavy-tailed
weights and expensive multi-fault draws.
Compare the standard error of your target quantity at equal computation time,
and state the scale with every importance-sampled result.

`tests/fixtures/importance-sampling` has an exact error of 0.001 and a supplied scale of 100.

## History samplers

For tasks with external decoders, guarded error channels or `sample_records`, some measurement bits
must be sampled. Two methods are available; both are unbiased and both use the same task.

| Method | How it draws | Weight |
|---|---|---|
| `affine_support` (default) | Proposes a history uniformly from a linear family known to contain every possible history, then evaluates that history exactly | Physical history probability divided by proposal probability |
| `exact_marginal` | Draws each needed bit from its exact conditional probability | None |

The affine-support method avoids a conditional marginal query for every sampled bit, at the price
of a reweighting that adds variance; which one wins depends on the task, and kappa and the pilot
below measure it. Select with `--history-sampler exact_marginal` or `options={"history_sampler": "exact_marginal"}`.
The runner never switches methods on its own.
Tasks whose feedback is all affine and that request no records sample only faults,
and this setting has no effect; `compilation.sampled_history` in the inspect report says which applies.

With `affine_support`, the complete weight of a draw is the noise weight times the history weight;
`weights.ess` includes both factors. A history whose proposal lands on an interference zero
contributes zero weight and stays in the averages.

### Kappa and progress

```sh
magna run physical.magna --task task.json --shots 10000 --progress-every 1000
```

Each progress line reports *kappa*: the estimated variance of the current conditional error
under `affine_support` relative to `exact_marginal` with the same noise proposal.
Kappa 3 means roughly three times as many draws are needed for the same precision;
per-draw time is a separate factor.
The final result carries `efficiency.kappa` with its components and a `status`.
Kappa is `null` when fewer than two draws completed, acceptance is zero, or the diagnostic cannot be formed.
It is a running point estimate, not a confidence bound.

### Pilot comparison

To decide between the two history samplers before a long run:

```sh
magna compare-samplers physical.magna --task task.json --pilot-shots 256 --seed 7 --output pilot.json
```

```python
from magna import compare_samplers

pilot = compare_samplers("physical.magna", task="task.json", pilot_shots=256, seed=7)
print(pilot["gamma"], pilot["recommended_sampler"])
```

The pilot runs the requested number of draws with each method, using seeds `seed` and `seed + 1`.
Gamma is kappa times the affine-support time per draw divided by the exact-marginal time per draw;
above one it favours `exact_marginal`.
The recommendation is advice only. The next production run uses whatever you configure.
Both pilot results, including their preparation cost and resource summaries, are kept under `pilots`.
A failed pilot reports `status: "failed"`; an inconclusive one `status: "inconclusive"`.

## Parallel sampling

`run` uses one CPU core by default. Set `workers` to divide its draws among several worker processes:

```sh
magna run physical.magna --task task.json --shots 1000000 --seed 7 --workers 4
```

```python
from magna import run

if __name__ == "__main__":
    result = run("physical.magna", task="task.json", shots=1_000_000, seed=7, workers=4)
```

In a Python script, keep the call under `if __name__ == "__main__":` as shown.
Each worker imports your script when it starts, and without this line the run fails with a `RuntimeError`.

`workers` applies to `run`. `compare_samplers` and `enumerate_errors` use one core.

### When to use it

Sampling speeds up almost in proportion to the number of workers, but each run first has to start them,
and every worker prepares the task again. Use workers when sampling takes much longer than that startup;
a short run is faster with one worker.

On a 16-core Ryzen 9 9950X3D2, four example tasks took the following times with physical sampling
(sampling: median of five runs; startup: one run):

| Task | Draws | Sampling, 1 worker (s) | Sampling, 8 workers (s) | Speed-up | Startup, 8 workers (s) |
|---|---:|---:|---:|---:|---:|
| `bh2-T` | 1,048,576 | 1.77 | 0.210 | 8.4x | 0.57 |
| `color3` | 1,048,576 | 1.88 | 0.237 | 7.9x | 0.63 |
| `bh20-T` | 1,048,576 | 1.93 | 0.249 | 7.8x | 0.63 |
| `logical-distillation` | 2,048 | 2.28 | 0.327 | 7.0x | 5.70 |

Use at most one worker per CPU core. Each worker keeps its own copy of the prepared task and the decoder,
so memory grows with the number of workers: `logical-distillation` used 101 MiB with one worker and 719 MiB with eight.

### Repeated runs

`ParallelSampler` starts the workers once and keeps them for further runs of the same compiled circuit:

```python
from magna import ParallelSampler, compile_circuit

if __name__ == "__main__":
    compiled = compile_circuit("physical.magna", task="task.json")
    with ParallelSampler(compiled, workers=4) as sampler:
        first = sampler.run(shots=1_000_000, seed=7)
        second = sampler.run(shots=1_000_000, seed=7, offset=1_000_000)
```

Draws are numbered from `offset`, so the second run continues the first with the next million draws.
Each result covers only the draws of its own run.
Leaving the `with` block, or calling `close()`, stops the workers.
After changing the circuit, task, sampling or options, compile again and create a new sampler.

### Decoders in parallel runs

Each worker imports your decoder and calls its own copy, so the decoder does not have to support concurrent calls.
It must follow the usual [rules](controllers.md#write-a-decoder): its output depends only on its inputs and
configuration, never on earlier draws. The workers must also be able to import it:

- Define the function at the top level of a module or of your script, or load it with `load_controllers`.
  A lambda or a function defined inside another function raises `ValueError`.
- In a notebook or an interactive session, put the decoder in a `.py` file and import it.
  Workers cannot import a function defined in the session itself.
- After editing a decoder file, restart Python before the next run, so that every process uses the new version.

### Limits and failures

The [run limits](options.md) `max_queries` and `max_seconds` apply to the run as a whole, not to each worker.
When a limit is reached or a draw fails, the result has `status: "failed"`, and `partial_statistics` covers
the draws before that point, as with one worker.
To continue after a limit, run a `ParallelSampler` with the same seed and set `offset` to the previous offset plus `completed`.

If a worker process crashes, `run` raises `RuntimeError` and returns no result.
`ParallelSampler(compiled, workers=4, timeout=600)` also stops any run that takes longer than 600 seconds, including startup,
and raises `TimeoutError`; set `max_seconds` instead to keep the completed draws.
After either error, or after you interrupt a run, the sampler is closed; create a new one to try again.

## Seeds and reproducibility

The same package version and seed reproduce faults, histories and decoder calls exactly.
Changing the version can change the seeded stream even when the physical distribution is unchanged,
so compare versions through estimates and uncertainties, not individual draws.

Parallel runs with the same seed give identical estimates and standard errors for any number of workers from two up.
`run` with one worker draws a different random sequence, so its estimates agree with those of a parallel run
only within their statistical uncertainty. `ParallelSampler` always uses the parallel sequence, even with `workers=1`.

Parallel runs and the [CUDA sampler](cuda.md#random-numbers) draw the same faults for the same seed and draw number.
Use different seeds when you combine CPU and GPU results.
