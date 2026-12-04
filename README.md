# CS422 Assignment 5

Currently implements **Ring AllGather** using PyTorch's CPU Gloo backend with
`isend`, `irecv`, and `wait`. Includes a basic communication check and correctness
tests across 1, 2, 3, 4, and 8 ranks, covering empty inputs through 8 MiB per rank,
multiple data types, buffer reuse, and invalid buffers.
Recursive doubling, Swing, binary-tree Broadcast, and binomial-tree Broadcast
remain to be implemented by the group.

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Install dependencies:

```bash
uv sync
```

An **argparse CLI** explains the available checks and options:

```bash
uv run python main.py --help
```

Run a basic neighbor exchange or Ring AllGather with local processes:

```bash
# Basic communication check with two ranks
uv run torchrun --standalone --nproc-per-node=2 main.py --check gloo

# Ring AllGather trace and correctness checks with four ranks
uv run torchrun --standalone --nproc-per-node=4 main.py --check ring
```

Checks print a compact transfer trace and a test summary. Add `--no-trace` to
show only the summary. Run all tested rank configurations with:

```bash
uv run python -m unittest discover -s tests -v
```

Benchmark Ring AllGather with configurable input sizes per rank:

```bash
uv run torchrun --standalone --nproc-per-node=4 main.py --benchmark ring --experiment message_size --sizes 1KiB 1MiB
```

Defaults: 5 warmups and 20 measured trials per size. Each run creates:

```text
results/<algorithm>/<experiment>/<UTC timestamp>/
  measurements.csv
  measurements.metadata.json
  <collective>_<experiment>.pdf
  <collective>_<experiment>.metadata.json
```

Use `--experiment benchmark`, `message_size`, or `rank_count` to label the run.
Metadata records settings, UTC start/finish times, and the environment, including
the OS, logical CPU count, and RAM in GiB. Older
imported CSVs explicitly label timestamps inferred from file modification times.
Use `--output path/to/measurements.csv` to append configurations to one experiment;
each invocation adds a metadata record. `--warmups` and `--trials` override defaults.

CSV rows record algorithm, ranks, input bytes per rank, trial, and maximum rank
time in seconds. Correctness checks, synchronization, allocation, tracing, and
file writes are outside timing. Trial numbers restart per configuration.

Implement algorithms in separate modules under `algorithms/` and register an
`Algorithm` in `algorithms/__init__.py`. The CLI, checks, and benchmarks use this
registry. Set `power_of_two_only=True` when required; checks skip unsupported
rank counts and the CLI rejects them.

The interface is `run(local_input, output, *, trace=None)`, with separate,
contiguous CPU buffers. AllGather outputs have shape `(ranks, input_elements)`.
Broadcast outputs have shape `(input_elements,)` and receive rank zero's input.
Preserve inputs and complete every communication request before returning.
Use `algorithms.validation.validate_buffers` for the common input checks; Ring
provides the working example. No benchmark, plotting, or test-runner edits are
needed when registering another algorithm.
The same interface supports the future Broadcast algorithms; none are implemented yet.

Completed experiments (5 warmups and 20 trials per configuration):

- [Message-size data](results/ring_allgather/message_size/2026-12-04_22-39-23_790934_UTC/measurements.csv):
  8 ranks, inputs from 1 KiB to 8 MiB, 160 measurements.
- [Rank-count data](results/ring_allgather/rank_count/2026-12-04_22-49-53_765023_UTC/measurements.csv):
  1 MiB per rank, 2/4/8/16 ranks, 80 measurements.

Both used Ubuntu 26.04.1 LTS (WSL2), with 20 logical CPUs and 15.3 GiB RAM. For another
rank-count experiment, use `--experiment rank_count --sizes 1MiB` and vary
`--nproc-per-node`; reuse an explicit `--output` path to group the runs.

Generate both AllGather plots directly, without `torchrun`:

```bash
uv run python main.py --plot all
```

Plots use median trial times in milliseconds and the latest experiment per
algorithm. A single-experiment PDF and its provenance stay beside the source
measurements. Comparisons use `results/plots/<collective>/<UTC timestamp>/`.
Use `--plot message_size` or `--plot rank_count` for one plot, `--inputs CSV [CSV ...]`
to compare selected files, and `--plot-dir` to choose the output folder.
Use `--collective broadcast` for future Broadcast results; AllGather is the default.
For Broadcast, the size column denotes the root message size.

- [Message-size plot](results/ring_allgather/message_size/2026-12-04_22-39-23_790934_UTC/allgather_message_size.pdf)
- [Rank-count plot](results/ring_allgather/rank_count/2026-12-04_22-49-53_765023_UTC/allgather_rank_count.pdf)

All algorithms use the same concise transfer format and rank-zero
`PASS: <algorithm>; <rank count> ranks; <details>` summary. Traces show initial
inputs, each round's transfers, and one verified final result.

Keep this README current when functionality, commands, setup, or conventions change.
