# Project instructions

- For every communication algorithm, include robust correctness checks across
  supported rank counts, edge cases, multiple message sizes and data types, and
  repeated calls with reused buffers. Check all output elements and input preservation.
- Keep educational output brief: initial values, one line per rank per round
  showing sends/receives and collected block IDs, one verified final result,
  and a short pass/fail summary. Order logs by round/rank and limit large payload
  previews. Avoid repeated buffer dumps and per-case success messages.
- Keep tracing disabled during benchmarks. Collect diagnostic logs and validate
  correctness outside the algorithm's communication path and timed regions.
- Use argparse with concise --help descriptions, runnable examples, and clear
  launch instructions for each available command.
- Update README.md whenever functionality, setup, CLI commands, or development
  conventions change; keep it concise and describe only implemented features.
- Use tracing.py's shared format_transfer, TraceRecorder, and print_summary for
  consistent transfer messages, ordered traces, and rank-zero pass summaries.
  Report correctness failures with a FAIL prefix and the failing rank/element.
- Follow the user's global code-style configuration. Use snake_case functions
  and variables, PascalCase classes, and type annotations on function signatures.
- Store experiments under results/<algorithm>/<experiment type>/<UTC timestamp>/
  with measurements and settings/timestamps in a metadata sidecar. Preserve
  existing data and label inferred historical timestamps explicitly.
  Include a simple OS, logical CPU count, and RAM summary in each run's environment.
- Plot saved CSV medians with one curve per algorithm, explicit units, and a
  fixed comparison parameter. Preserve input-file provenance and generation time.
  Export plots as PDF.
- Keep implementations in separate algorithms/ modules and register their
  collective family and rank restrictions in algorithms/__init__.py. Reuse the
  shared checks, benchmark runner, result schema, and plotting code.
- Save single-experiment PDFs beside their measurements; reserve shared plot
  folders for comparisons across experiments or algorithms.
- Keep this assignment straightforward: adding an algorithm should require one
  implementation and one registry entry. Prefer focused correctness, benchmark,
  and plot tests; avoid duplicate rank sweeps and tests tied to archived outputs.
