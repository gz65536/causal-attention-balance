# Causal attention on Cartesian grids — research artifact

This archive accompanies *When Can Causal Attention Be Exactly Balanced Without Moving Its Input?* It contains the scientific code for the parity, movement, locality, MPI and topology studies, along with the reported measurements. The synthetic inputs and weights come from fixed seeds.

## Offline use

Run `python -B run.py --verify` after extraction to check the supplied SHA-256 manifest. A complete replay uses `python -B run.py` and creates a new directory. To choose a fresh output path, pass `--out DIRECTORY`. The driver preserves the supplied result files. The replay uses four and eight MPI processes, one numerical thread per process, and an existing local MPI installation.

The tested environment used Python 3.14.10, NumPy 2.4.6, SciPy 1.18.0, NetworkX 3.6.1, Matplotlib 3.11.0, mpi4py 4.0.3 and Microsoft MPI 10.1.12498.16. On Windows, psutil 7.2.2 was used for CPU affinity. The code and included results require no network or weights download. Reading JSON and CSV files requires no MPI.

## Finding an observation

- `data/proof_checks.json` records exact small-grid enumeration, the independent assignment oracle, the four maximal-excess examples and a packed-mask counterexample. `data/locality.json` and `certificates/` give concrete physical groups for checking the mesh bounds.
- `data/mpi_*r_L*.json` contains primary runs. `replay/` and `acceptance/` contain the second and third runs. Each set contains 108 numerical comparisons and 252 timed forwards. The 128-token primary files use the dense kernel throughout. `mpi_paired.json` preserves within-round differences.
- `data/trace_candidates.csv.gz` and `data/trace_best.csv` give original candidate totals and selected minima. `baseline/config.json` defines the simulated device. `data/fixed_layouts.csv` and `data/replicated_controls.csv` give restricted baselines. Simulated microseconds and measured CPU milliseconds use separate workloads and timing conventions.
- `data/legacy-operator/` contains the numerical outputs of the earlier operator-only calculation and its reproduction receipt. The public replay regenerates the new study and reads the earlier figures as historical comparisons.
- For the 256-token, eight-rank, 16-token tile study, each head evaluates 136 nonfuture tile pairs, or 34,816 positions. Inspect the ownership-specific peak and the full two-block timings separately.

The public preprint contains the bibliography, mathematical assumptions, design and limitations. The same-host replays have a common research provenance. The original code, documentation and results in this edition are distributed under the [MIT License](LICENSE). Third-party works and packages retain their own terms.
