# When Can Causal Attention Be Exactly Balanced Without Moving Its Input?

*Parity, redistribution and locality on Cartesian process grids*

Zhen Gao · Independent researcher · 8 December 2026

Copyright © 2026 Zhen Gao. [MIT License](https://github.com/gz65536/causal-attention-balance/blob/main/LICENSE).

## Abstract

A causal attention layer can balance its triangular interaction matrix by pairing early and late tokens. Whether a distributed block can obtain that balance for free depends on where its input already lives. Consider a query-by-key grid with $h$ head lanes per cell. Each of an even number of ranks initially owns one equal, contiguous token chunk. When each chunk supplies its own cell, we prove that some static placement attains exact valid-pair balance without moving input rows if and only if $h$ is even. For an even-length input with a fixed placement and even cell capacities, the minimum number of rows that must move to enforce reversal symmetry is exactly the number of reversal pairs initially split across cells. An Euler orientation attains the bound while preserving every rank's capacity. Requiring this symmetry can itself cost half the sequence when the original layout is already balanced. On a 64-rank cube, bounding a four-rank cell's diameter at three hops forces 43.75% of rows to move for symmetry. We check the results by enumeration, independent assignment optimization and two complete Transformer blocks on real CPU MPI ranks. An eight-rank implementation reduced the busiest cell's executed pair positions by 41.4% with zero boundary traffic. Three same-host runs disagreed on which layout was faster. The resulting guarantee concerns work and data placement under an explicit interface.

## 1. The interface determines the question

Consider a runtime that hands a Transformer block one contiguous segment of a sequence on each process. The previous stage already owns the activations. Any proposed reordering therefore has an identifiable sender and a receiving rank. After two blocks, the caller expects the same row ownership. A dataloader free to generate a preferred distribution faces a different optimization problem.

Two-dimensional attention and causal balancing have substantial precedent. Attention2D distributes queries and keys along separate grid axes and returns row shards with a reduce-scatter. WallFacer modifies a zigzag dataloader for its multidimensional ring. These systems motivate a narrower question. Can the same static assignment simultaneously preserve a given contiguous interface, seed query and key slices within each cell, and exactly equalize causal work? [[1]](https://arxiv.org/abs/2503.15758v2) · [[2]](https://arxiv.org/abs/2407.00611v1)

We separate three observables. The first counts valid query-key pairs per cell and head. The second counts full-width activation rows that leave their original rank at an interface. The third measures elapsed time for the full forward call. The first two admit exact bounds. Elapsed time also depends on tile execution, route length, collective choice and the downstream output projection. Our experiment records all three.

## 2. Exact balance and a parity obstruction

**Execution contract.** A single sequence has positions 0 through $L-1$ and includes the diagonal of its causal mask. There are $G=qk$ cells and $P=qkh$ physical ranks. Each cell has $h$ processes holding disjoint, equal-sized subsets of attention heads. Each external rank owns $s=L/P$ contiguous full-width rows. A placement is a bijection from logical ranks to physical ranks. To seed an attention block, a cell may exchange head slices internally. Query seeds are gathered over its key coordinate and key/value seeds over its query coordinate. The row reduction returns output slices to the originating cell. We call this the **same-cell seeding condition**. Replicating full rows into other cells to seed them relaxes the condition.

Let $Q_i$ contain the positions in query row $i$ and $K_j$ the positions in key column $j$. Write $W_{ij}$ for the number of pairs $(t,u)$ in $Q_i$ × $K_j$ with $u≤t$. Equal cell capacities give $|Q_i|=L/q$, $|K_j|=L/k$ and $|Q_i∩K_j|=L/G$. The target is $W_{ij}=L(L+1)/(2G)$ for every cell. Each of its head lanes has the same count per local head.

**Lemma 1 (reversal).** Let $ρ(t)=L-1-t$. If both position labels are unchanged by $ρ$, sending $(t,u)$ to $(ρ(t),ρ(u))$ exchanges the strict lower and upper triangles inside every rectangle $Q_i$ × $K_j$. The diagonal contains $|Q_i∩K_j|$ pairs. Hence $W_{ij}=(|Q_i||K_j|+|Q_i∩K_j|)/2$. With equal cell capacities the desired equality follows. This argument also applies to aligned tiles. Equal diagonal tile counts and equal strictly lower tile counts imply equal executed tile area for a kernel that skips wholly future tiles and evaluates each diagonal tile densely.

**Theorem 1 (whole chunks).** Suppose $P$ is even and the rank placement is free. Under same-cell seeding, an exactly balanced placement with zero external relocation exists if and only if $h$ is even. If $h$ is odd, the peak exceeds the mean by at least $s²/2$ valid pairs per head.

**Proof.** Label chronological input chunk $r$ by its cell $(i_r,j_r)$. Every cell occurs $h$ times. Let $T_{ij}$ count ordered chunk pairs $r>v$ with $i_r=i$ and $j_v=j$. Each contributes $s²$ valid pairs. Each of the $h$ chunks in cell $(i,j)$ contributes $s(s+1)/2$ internal pairs. Thus $W_{ij}=s²T_{ij}+h s(s+1)/2$. Setting this equal to the target forces $T_{ij}=h(P-1)/2$. For odd $h$ this is a half-integer. At least one integer count lies above its mean by at least one half. For even $h$, give each cell $h/2$ external chunk pairs $(r,P-1-r)$. Every position retains its rank, its cell label is preserved by reversal, and Lemma 1 gives equality. □

For example, a 2 × 2 grid with one lane and four chunks of 32 tokens averages 2,064 valid pairs per cell. The least attainable peak over all 24 zero-move placements is 2,576. Row-major placement peaks at 3,600. With two lanes, assign eight successive chunks of 16 tokens to cells A, B, C, D, D, C, B, A in row-major cell notation. The same mean of 2,064 is now attained everywhere.

![Figure 1. Valid query-key pairs per cell and head for the same 128-token sequence. All three assignments preserve every input rank. The left and middle panels use four processes and the right uses eight. This illustrates existence under different lane counts. Section 5 compares ownerships at a fixed eight processes.](figures/parity.png)

## 3. Minimum movement to enforce reversal

**Theorem 2 (fixed starting ownership).** Take an even number of positions with an arbitrary initial rank owner for each. Each rank must retain its original number of rows and each cell has even total capacity. Let $M$ be the number of position pairs $\{t,ρ(t)\}$ whose initial owners belong to different cells. The exact minimum number of full-width rows that must change physical rank to make cell labels reversal-invariant is $M$. Unchanged internal pairs may remain on different ranks of the same cell.

**Proof.** A split pair requires at least one of its two rows to cross a cell boundary. Distinct pairs give disjoint lower-bound witnesses. Construct a multigraph with cells as vertices and split pairs as edges. Each vertex degree equals its initial capacity minus twice its number of internal pairs and is therefore even. Orient each connected component along an Euler tour. For an edge oriented from A to B, keep the position already in B and move its partner from A to B. At every cell arrivals equal departures. Each moved row leaves one vacant slot at a particular physical rank. Assign incoming rows directly to those slots. Every rank capacity is restored and exactly one row per split pair has changed rank. □

The implementation cancels parallel edges in opposite directions before orienting the residual graph. Pair enumeration, orientation and placement can use linear work and storage with queues. Our implementation sorts vacancies for a reproducible physical assignment. The same construction works in whole tiles when original capacities and reversal align with the tile units. The objective counts distinct communicated activation rows. Replicated tensors, compressed encodings and link-hop volume use different cost models.

**Worked example.** Six successive rows initially belong to A, B, C, A, C, B. Their three reversal pairs connect A to B, B to C and C to A. Sending the first row of each pair around this cycle produces B, C, A, A, C, B. Each cell still owns two rows. Exactly three rows moved, one for each initially split pair, and no receiving rank needs an intermediate copy at a third cell.

**Corollary 2.1 (best placement within the mirror family).** Assume an even rank count $P$ and contiguous equal chunks. Every reversed rank pair split between cells contributes exactly $s$ split position pairs. If $h$ is odd, each of the $G$ cells must expose at least one rank to an external reversal partner. At least $G/2$ reversed rank pairs split. Put $(h-1)/2$ rank pairs inside each cell and pair up the remaining slots across cells. The lower bound is achieved. Provided $s$ is even, the minimum moved fraction is $1/(2h)$ per interface. For even $h$ the minimum is zero. An odd cell capacity cannot be covered by a fixed-point-free involution. The even-rank hypothesis matters. With three one-lane cells, two consecutive rows per rank and initial labels A, A, B, B, C, C, the middle rank is its own reversal partner. Only two of six rows must move to enforce symmetry.

**Corollary 2.2 (a sharp cost of insisting on symmetry).** For equal cell capacities where Theorem 2 applies, the additional rows moved by imposing mirror symmetry over the cheapest exactly balanced assignment can reach $L/2$. It can never exceed that many, since there are only $L/2$ position pairs. For equality, take a 2 × 2 grid with two lanes. Give eight consecutive equal chunks the cell labels A, D, B, C, D, A, C, B. Direct counting yields $T_{ij}=7$ and $W_{ij}=8s²+s$ in every cell. Its existing layout is exactly balanced, and all four reversal pairs of chunks are split. Enforcing symmetry costs $4s=L/2$. The example holds for every positive integer $s$. A runtime can check its current counts before requesting a transformation.

## 4. Physical locality and independent checks

Number the ranks of a non-wrapping mesh in row-major order. Suppose the maximum Manhattan distance between any two head lanes of a cell is at most $D$. A rank $r$ whose reversed partner $P-1-r$ is farther away than $D$ must belong to a split pair. Count each such pair once. Multiplying this count by $s$ gives a lower bound on one-interface mirror relocation. Matching short distances alone need not partition a mesh into cells of the required size, so a placement certificate is necessary to establish attainability.

![Figure 2. Exact minimum one-interface relocation under a head-cell diameter limit. Points have matching lower bounds and explicit four-rank group assignments.](figures/locality.png)

For two lanes, maximum-cardinality matching on diameter-feasible edges, with a primary reward for reflected edges, gives an optimal partition if a perfect matching exists. For four lanes we search pairs of pairs and use a small exact-cover witness for the 8 × 8 plane at $D=2$. Every reported finite minimum admits an independent check by listing its groups and comparing its split count with the distance lower bound. Across the two meshes, both lane counts and all integer limits, 44 feasible cases attain their bound. The other two cases request four mutually adjacent vertices at $D=1$, which a bipartite grid cannot supply.

A 4 × 4 × 4 cube has 4, 12, 12 and 4 reversed rank pairs at distances 3, 5, 7 and 9 respectively. At $D=3$, 28 of 32 pairs must split, and a four-lane witness realizes exactly that many. Each split pair moves one rank chunk worth of rows. The fraction of all rows moved is 28/64, or 43.75%. Zero relocation first becomes feasible at diameter 9 on this cube and 14 on the plane. These are diameter-constrained mirror results and charge only the external interface.

**Independent checks.** We materialized the causal triangle for 43,700 distinct whole-chunk placements across eight small grids. At two lanes on a 2 × 2 grid, 40 of 2,520 placements balanced exactly. Every tested odd-lane grid failed exact zero-move balance. For 176 separate initial ownerships we minimized a different objective formulation with linear assignment. Each reversal pair is assigned a cell slot of capacity two, at cost 0, 1 or 2 for endpoints originally outside the selected cell. Its optimum always equaled the measured rows moved by the graph construction. The cases include shuffled ownership, odd per-rank capacities, unequal cell totals and empty physical ranks. Another 28 larger construction cases compare a prefix counter with explicit causal pairs and test aligned tiles. These checks supplement the proofs.

## 5. Two complete blocks on real MPI processes

We implemented pre-norm causal prefill with eight ordinary heads, width 256, two separate layers and fourfold ReLU expansion. The 1,572,864 matrix parameters and the synthetic input are generated locally from fixed seeds. There are two residual connections per block. Layer normalization has unit gain and zero bias. A CPU rank computes QKV for its unique rows, exchanges head slices inside its cell, gathers Q along its row and KV along its column, and merges local softmax numerators and denominators with a row maximum reduction and a sum reduce-scatter. The cyclic control first transposes KV seeds across cells. Three output paths perform a row-sharded projection with a head sum reduce-scatter, the same sum followed by a gather, or an inverse head-to-token all-to-all followed by a full local projection. The local residual, normalization, MLP, second block and return to the original contiguous owners are included. The implementation uses the same full weight arrays for all correctness tests.

Four and eight real processes shared one Intel Core Ultra 5 225U Windows host. We used four logical CPUs and one numerical thread per process. Dense references cover one FP64 and two FP32 input/weight seeds. At 128 tokens we compare five ownerships and each distinct output collective. At 256 tokens we compare dense masking with a kernel that sorts global tiles and calls matrix multiplication only on key prefixes visible to each 16-token query tile. The latter executes full diagonal tiles. Each treatment has one warm-up and seven shuffled rounds with a common per-round order seed. We measured the slowest rank from entry redistribution to canonical exit. Plans, group construction, weights and reference evaluation are outside the timer.

| Eight ranks and 128 tokens | Valid pairs per cell and head | External rows sent, both ends | FP32 payload |
|---|---:|---:|---:|
| Contiguous, row-major cells | 528 to 3,600 | 0 | 0 KiB |
| Cyclic with KV transpose | 2,016 to 2,080 | 224 | 224 KiB |
| Per-rank mirror | 2,064 throughout | 128 | 128 KiB |
| Mirror repair, fixed cells | 2,064 throughout | 128 | 128 KiB |
| Folded two-lane cells | 2,064 throughout | 0 | 0 KiB |

*Table 1.* Each FP32 row is 1 KiB. Bytes come from non-self application send-buffer lengths at the two external interfaces and exclude MPI control traffic. The cyclic control also sent 256 KiB of internal KV transpose payload over two blocks. At four ranks, the one-lane folded plan required 128 external row sends to balance the same sequence.

Across 108 distributed/reference checks per run, worst absolute errors were 5.11 × 10⁻¹⁵ in FP64 and 2.98 × 10⁻⁶ in FP32. At eight ranks and 256 tokens, all dense cells executed 16,384 pair positions per head. With real tile skipping the contiguous peak was 14,848, while all folded cells executed 8,704. Across all four cells both eight-process layouts executed 34,816 pair positions per head. Contiguous cells executed 6,656, 2,560, 14,848 and 10,752 respectively. Folding redistributed the same work, reducing the peak by 41.4% with zero external sends for both layouts. Median two-block times in ms (contiguous, folded) were (10.08, 11.29), (15.24, 15.07) and (12.33, 12.66) in three runs. The within-round median folded-minus-contiguous differences were +1.70, −0.27 and +0.05 ms. The third run selected four available logical CPUs afresh. The archive retains all 756 timings. End-to-end speed did not have a stable ordering.

## 6. A counterexample to a mesh-speed interpretation

We also reanalyzed a motivating 64-rank simulation. Its original single-operator archive reproduced 144 rows and 324 candidate mappings byte for byte. At 2,048 tokens and equal bandwidth per directed link, plane and cube took 257.93 and 219.47 modeled μs, a ratio of 1.175. The cube's output reduction accounted for 59.2% of communication. With equal nominal per-node budgets the ratio was 0.801, and with equal sums of link capacities it was 0.927. These figures describe the original dense operator terminating at a reduction root.

The two-block audit uses eight heads, width 512, batch one, 2,048 tokens and 6,291,456 parameters. The hypothetical device rates are 100 TFLOP/s and 2 TB/s. Every physical rank has exactly 100 GB/s of incident link capacity in each direction. Symmetric edge scaling sets the cube's realized third-axis bandwidth share. Routes are deterministic, non-wrapping and dimension ordered. The model serializes stages and charges the longest path at 1 μs per hop plus the larger of link serialization and endpoint serialization. BF16-sized activations and FP32-sized reduction states are charged explicitly. Both meshes may use all 12 logical shapes, both MLP consumers and the same reorderings. As a hand check, contiguous query and key blocks on a 4 × 4 × 4 layout leave 24 of 64 ranks without valid pairs and peak at 262,144 pairs per head. Interleaving both axes peaks at 131,328. These are workload counts.

| At 45.5% realized third-axis share | Plane, μs | Cube, μs | Faster mesh |
|---|---:|---:|---|
| Original schedules, replicate output | 247.01 | 252.37 | Plane |
| Original schedules, direct shard | 232.48 | 223.41 | Cube |
| Choose collective per stage, replicate | 247.01 | 243.52 | Cube |
| Choose collective per stage, direct shard | 232.48 | 215.11 | Cube |
| Expanded ownership, replicate | 211.29 | 214.03 | Plane |
| Expanded ownership, direct shard | 192.96 | 187.91 | Cube |
| Expanded ownership, all output paths | 125.37 | 99.80 | Cube |

*Table 2.* Each cell is the best enumerated two-block schedule within its stated family. The per-stage rows keep the earlier placements and input orders. Replication and direct sharding first change the ranking, lose the distinction under per-stage selection, and regain it under expanded ownership. Allowing head-to-token transpose makes a third output path best on both meshes.

![Figure 3. Cube minus plane latency as a percentage of the plane's own optimized latency. Negative values favor the cube. The right panel enlarges the region around Table 2. Markers are simulated samples.](figures/crossover.png)

## 7. Interpretation and scope

The strongest simulated candidate on both meshes at the Table 2 bandwidth split had a 4 × 2 × 8 logical grid, native input, a local MLP and an inverse head transpose before the output projection. Its modeled peak resident-plus-workspace allocation was 13,365,248 bytes per rank on either geometry. With $n$ cell rows and model width $d$, each head lane sends $nd(h-1)/h²$ activation scalars in that transpose. Reducing a full-width partial projection into token shards moves $nd(h-1)/h$ accumulator scalars per lane in an ideal bandwidth-optimal reduce-scatter. Pre-transpose requires a resident full output matrix on each lane and has a different startup and routing pattern. Ulysses already implements the inverse sequence/head transpose. This contrast explains why a small model can prefer that conventional baseline. [[3]](https://arxiv.org/abs/2309.14509v2)

The 12,504 candidate records yield 220 reported minima across geometries, resource splits and output families. With all choices available, the plane wins at realized third-axis shares of 11.1% and 65.2%, while the cube wins at 20.9% and 56.7%. The finite scan brackets two crossings. The best plans at 45.5% leave causal work unequal in order to avoid redistributing the external rows and to use shorter internal routes. At that split a fixed 4 × 4 × 4 logical grid gives 146.07/149.12 μs on plane/cube, a fixed 8 × 8 × 1 grid gives 301.60/266.33 μs, and query-only 64 × 1 × 1 gives 801.90/849.73 μs. A full model on one rank takes 383.07 μs of device work plus canonical I/O for totals of 537.17/503.33 μs. Data parallelism with one sequence activates one replica. At batch 64 its corresponding full-batch totals are 808.67/747.27 μs. Batch-one latency and batch-64 throughput answer different questions.

**Prior art.** Striped Attention interleaves token positions to mitigate causal imbalance. Attention2D's cyclic dataloader, KV transpose, row/column all-gathers and row reduce-scatter are especially close to our cyclic control. Its kernels and ZeRO-style weight management differ from this CPU forward. WallFacer's zigzag dataloader and the Ulysses/ring combination in USP establish precedents for folding and hybrid grids. CoMet used a block-circulant subset of symmetric all-pairs comparisons in earlier HPC work. The direction of a causal attention interaction matters, whereas symmetric comparisons permit a swap of its endpoints. [[4]](https://arxiv.org/abs/2311.09431) · [[1]](https://arxiv.org/abs/2503.15758v2) · [[2]](https://arxiv.org/abs/2407.00611v1) · [[5]](https://arxiv.org/abs/2405.07719v5) · [[6]](https://www.olcf.ornl.gov/wp-content/uploads/2017/11/2018UM-Day1-Joubert.pdf)

DCP allows dynamic block-to-rank mappings on query, key and head dimensions. FCP schedules token blocks across varying sequences. LiquidCP decouples attention tasks from communication and kernel boundaries. Lightning Context Parallel fuses parts of the attention exchange on fast interconnects. Pope et al. analyze three-dimensional inference layouts and the direction of a projection reduction; Megatron sequence parallelism shards tokenwise residual and normalization work. These methods change the assignment freedom, the downstream layout, or the overlap assumptions. The contribution here is the parity criterion, its sharp relocation cost and an attainable locality frontier under the stated fixed interface. A literature comparison supports that scope and cannot establish universal priority. [[7]](https://doi.org/10.1145/3731569.3764849) · [[8]](https://proceedings.mlsys.org/paper_files/paper/2026/hash/e01c431bbb83153632c0dcfaf8ccda0a-Abstract-Conference.html) · [[9]](https://arxiv.org/abs/2611.04401) · [[10]](https://arxiv.org/abs/2612.04363) · [[11]](https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html) · [[12]](https://arxiv.org/abs/2205.05198)

**Limitations and reproducibility.** A packed example with documents of lengths 9 and 23 gives folded valid-pair counts 92, 100, 57 and 72. A single global reversal no longer preserves the mask. Odd process counts, grouped-query attention, decoding, backward passes and heterogeneous head costs fall outside Theorem 1. An upstream producer can provide a balanced layout directly or amortize its cost over many layers. Our routed model has no calibrated accelerator kernel, adaptive routing, communication overlap, GPU memory measurement or ASTRA-sim run. The archive includes the proofs' checkers, explicit placements, reference errors, all timing samples, schedule costs, configuration and a one-command offline replay. The exact conclusions can be tested without a cluster.

**Research assistance.** An AI assistant contributed to the derivations, literature search, code, local experiment execution and manuscript. The mask checker and assignment oracle use separate formulations within the same workflow. Two fresh local runs test reproduction on the same host. External replication remains open.

**Data and code availability.** The public artifact contains the new study’s programs, configurations, allocation certificates, measured MPI outputs from all three runs, and the routed cost tables. The original operator-only calculation is included as tabular reproduction evidence. [Research artifact and replay instructions](https://github.com/gz65536/causal-attention-balance)

## References

**[1]** Venmugil Elango. 2025. *ATTENTION2D: Communication Efficient Distributed Self-Attention Mechanism*. arXiv:2503.15758v2. [arXiv record](https://arxiv.org/abs/2503.15758v2)

**[2]** Ziming Liu, Shaoyu Wang, Shenggan Cheng, Zhongkai Zhao, Yang Bai, Xuanlei Zhao, James Demmel, Yang You. 2024. *WallFacer: Guiding Transformer Model Training Out of the Long-Context Dark Forest with N-body Problem*. arXiv:2407.00611v1, §4.5. [arXiv record](https://arxiv.org/abs/2407.00611v1)

**[3]** Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. 2023. *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*. arXiv:2309.14509v2. [arXiv record](https://arxiv.org/abs/2309.14509v2)

**[4]** William Brandon, Aniruddha Nrusimha, Kevin Qian, Zachary Ankner, Tian Jin, Zhiye Song, Jonathan Ragan-Kelley. 2023. *Striped Attention: Faster Ring Attention for Causal Transformers*. arXiv:2311.09431. [arXiv record](https://arxiv.org/abs/2311.09431)

**[5]** Jiarui Fang, Shangchun Zhao. 2024. *USP: A Unified Sequence Parallelism Approach for Long Context Generative AI*. arXiv:2405.07719v5. [arXiv record](https://arxiv.org/abs/2405.07719v5)

**[6]** Wayne Joubert. 2018. *CoMet: An HPC Application for Comparative Genomics Calculations*. Oak Ridge Leadership Computing Facility User Meeting, slides 15–17. [Source](https://www.olcf.ornl.gov/wp-content/uploads/2017/11/2018UM-Day1-Joubert.pdf)

**[7]** Chenyu Jiang, Zhenkun Cai, Ye Tian, Zhen Jia, Yida Wang, Chuan Wu. 2025. *DCP: Addressing Input Dynamism In Long-Context Training via Dynamic Context Parallelism*. Proceedings of the 31st ACM Symposium on Operating Systems Principles (SOSP). DOI 10.1145/3731569.3764849. [Source](https://doi.org/10.1145/3731569.3764849)

**[8]** Yilong Zhao, Xiaonan Nie, Kan Zhu, Shuang Ma, Zhichao Lai, Hongxiang Hao, Yang Zhou, Baris Kasikci, Ion Stoica. 2026. *Unleashing Scalable Context Parallelism for Foundation Models Pre-Training via FCP*. Proceedings of Machine Learning and Systems 8. [Source](https://proceedings.mlsys.org/paper_files/paper/2026/hash/e01c431bbb83153632c0dcfaf8ccda0a-Abstract-Conference.html)

**[9]** Hongyu Chen, Yikang Ruan, Yuhai Long, Ziyu Huang, Yiyu Luo, Liukun Yu, Yangjie Zhou, Zihan Liu, Weihao Cui, Zijun Li, Anbang Wu, Yu Feng, Jing Yang, Jingwen Leng, Bingsheng He, Minyi Guo, Shixuan Sun. 2026. *LiquidCP: Decoupling Attention Tasks from Communication and Kernel Boundaries in Context Parallelism*. arXiv:2611.04401. [arXiv record](https://arxiv.org/abs/2611.04401)

**[10]** Aryan V S, Guande He, Tianpei Gu, Nan Liu, Chris Rockwell, Yanke Song, Xun Huang. 2026. *Lightning Context Parallel*. arXiv:2612.04363. [arXiv record](https://arxiv.org/abs/2612.04363)

**[11]** Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Anselm Levskaya, Jonathan Heek, Kefan Xiao, Shivani Agrawal, Jeff Dean. 2023. *Efficiently Scaling Transformer Inference*. Proceedings of Machine Learning and Systems 5. [Source](https://proceedings.mlsys.org/paper_files/paper/2023/hash/c4be71ab8d24cdfb45e3d06dbfca2780-Abstract-mlsys2023.html)

**[12]** Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, Bryan Catanzaro. 2022. *Reducing Activation Recomputation in Large Transformer Models*. arXiv:2205.05198. [arXiv record](https://arxiv.org/abs/2205.05198)
