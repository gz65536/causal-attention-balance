# When Can Causal Attention Be Exactly Balanced Without Moving Its Input?

*Parity, redistribution and locality on Cartesian process grids*

**Zhen Gao** · Independent research preprint · Version 1.0 · 8 December 2026

A token near the end of a sentence can attend to nearly every earlier token. Give each process a consecutive chunk and some processes inherit much more work than others. Can we balance that work while every input token stays on its original process?

[Open the interactive explorer](https://gz65536.github.io/causal-attention-balance/) · [Read the paper (PDF)](manuscript.pdf) · [Read on GitHub](manuscript.md) · [Bibliography](references.bib)

[![Eight incoming chunks stay on their original processes. Grouping them A A B B C C D D gives cell loads of 6,656, 2,560, 14,848 and 10,752 executed positions per head. Grouping them A B C D D C B A gives each cell 8,704. Both totals are 34,816.](figures/layout-comparison.png)](https://gz65536.github.io/causal-attention-balance/?case=balance#experiment)

Each letter is one cell in a grid of two query groups by two key groups. The little squares show which cell computes each tile of the causal mask. The example above uses eight processes, 256 tokens and 16-token tiles. Changing which processes work together cuts the **busiest cell’s work by 41.4%**. Both layouts move **zero input rows** and execute **34,816 positions per attention head**.

## Try three experiments

| Open a starting point | What to try | What to look for |
|---|---|---|
| [Balance with zero moves](https://gz65536.github.io/causal-attention-balance/?case=balance#experiment) | Select cell C, then switch between **Folded** and **Contiguous**. | Its load changes between 8,704 and 14,848. White ticks keep the contiguous baseline visible. |
| [Find the four-rank limit](https://gz65536.github.io/causal-attention-balance/?case=obstruction#experiment) | Swap neighboring cells to build your own placement. The three swap controls can reach every possible order. | The average is 2,064. The best of all 24 whole-chunk assignments still peaks at 2,576. |
| [Pay for symmetry](https://gz65536.github.io/causal-attention-balance/?case=repair#experiment) | Keep the process groups fixed with **Mirror repair**. Inspect the underlined tiles, then switch back to **Folded**. | The two layouts reach the same peak. Repair moves 128 rows on entry and 128 back on exit. Folding changes the groups and keeps all rows in place. |

Click the mask or use its arrow keys to select a tile. Move the query and key sliders to inspect an individual pair. Select **Trace the mirror pair** to see why folding works. Reversing both token positions exchanges the two sides of the mask inside each cell’s rectangle. Pairs on the diagonal stay on it. A 16 × 16 diagonal tile has 136 valid pairs, yet the tile-skipping kernel evaluates all 256 positions. [Follow a reflected pair](https://gz65536.github.io/causal-attention-balance/?case=balance&mirror=1#trace)

An offline copy of the explorer runs in a browser as a single HTML file. [Download the standalone explorer](https://github.com/gz65536/causal-attention-balance/raw/refs/heads/main/causal-attention-explorer.html)

## Did the balanced layout run faster?

Across three runs on the same CPU host the faster layout changed. Each entry is the median of seven two-block forward calls with eight MPI processes, 256 tokens, the tile-skipping kernel and the same output policy. Each call is timed at its slowest rank.

| Median forward time | Contiguous | Folded |
|---|---:|---:|
| [Run 1](research/data/mpi_8r_L256_tile16.json) | **10.08 ms** | 11.29 ms |
| [Run 2](research/replay/mpi_8r_L256_tile16.json) | 15.24 ms | **15.07 ms** |
| [Run 3](research/acceptance/mpi_8r_L256_tile16.json) | **12.33 ms** | 12.66 ms |

The proof concerns a single causal sequence, an even process count, equal contiguous input chunks, and a fixed rule for seeding queries and keys inside each cell. Under those assumptions a static layout can balance valid pairs at zero input relocation exactly when the number of head lanes per cell is even. For an even sequence and even cell capacities, the minimum movement needed to enforce mirror symmetry equals the number of initially split mirror pairs. The paper also gives a packed-document counterexample and a separate **simulation** of a 64-rank mesh. [Proofs, counterexamples and limits](manuscript.md)

## Reproduce and cite

The [research directory](research/) contains the code, configurations, raw timings and placement certificates. The [research artifact ZIP](research-artifact.zip) contains the same files. To verify the included files, run the following from the repository root with Python 3.11 or later.

```sh
python -B research/run.py --verify
```

For a complete local replay, use the [tested scientific Python and MPI environment](research/README.md) and run `python -B research/run.py`. It creates a fresh output directory. To regenerate the explorer’s cases, the README figure and the offline HTML from the archived measurements, run `python -B docs/build_cases.py` with NumPy and Matplotlib installed.

> Gao, Zhen. *When Can Causal Attention Be Exactly Balanced Without Moving Its Input? Parity, Redistribution and Locality on Cartesian Process Grids*. Independent research preprint, version 1.0, 2026.

GitHub’s **Cite this repository** reads the [citation metadata](CITATION.cff). The manuscript includes 12 references and describes the role of AI assistance. [Manuscript references](references.bib)

The original manuscript, figures, explorer, research code and documentation in this personal edition are released under the [MIT License](LICENSE). Cited work and third-party dependencies retain their own terms. The [earlier AnimaFoundry edition](https://github.com/AnimaFoundry/starheart-house-papers/tree/9974ea59883d5a3016e5dbe5b5805560f5b2db87/papers/causal-attention-balance) was released under CC0 1.0.
