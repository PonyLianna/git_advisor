# Cross-file reuse retrieval benchmark

The task is to find the existing Python helper that a maintainer used in a new cross-file call. The replay tests the retrieval stage of the Reuse Planner. The reference is a witnessed adoption in Git, so equivalent helpers may be useful even if they receive no credit here. [Benchmark runner](../../fixtures/benchmark_reuse_retrieval.py) · [Production planner](../../jepa_git/reuse.py)

## How the cases are constructed

The runner inspects 1,000 first-parent transitions through a pinned tip per project in Flask, HTTPX, and pytest. It looks for a new statically resolvable call in an existing source or test file. The same enclosing caller must lack that syntactic call target in the parent. The callee must be a top-level synchronous function in another file. The function's syntax tree and the resolved import target must agree between parent and child. The label resolver handles direct imports, qualified module calls, and unambiguous chains of top-level re-exports. It conservatively discards ambiguous or shadowed bindings. The sampler uses a fixed hash order with at most one case per outcome commit and per helper in each repository.

The masked query combines the caller's filename, any unambiguously matched parent function name and opening docstring, and identifiers from the real call arguments. It removes the callee's spelled name and any alias used at the call site. The request includes the observed positional count and keyword names as a hypothetical call contract. Return shape is unconstrained in every case. These are retrospective code-context requests. They use details already decided in the realized implementation, so the results apply to helper retrieval under that supplied contract. A prospective issue or user plan may offer less specific evidence. [RepoBench-R](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d191ba4c8923ed8fd8935b7c98658b5f-Abstract-Conference.html)

Every method searches the same eligible production function definitions at the pinned parent SHA, excluding the anchor file for this cross-file task. The graph includes that anchor even when it is a test. Each ranker receives the frozen plan and evidence available at its parent SHA. The grader joins the saved rankings to the independently frozen outcome labels. The freeze, replay, and grade commands bind their outputs to the same request hash. The replay records syntactic compatibility for scoring. [Call binding](../../jepa_git/reuse_contract.py)

## Closest instruments

| Instrument | What the original instrument computes | What we can compare on this cohort |
| --- | --- | --- |
| Aider repository map | Uses symbol references, weighted PageRank, and a token budget to choose relevant repository signatures for the LLM. | The local PageRank analogue diffuses mass from the anchor over directed call and import edges. Each candidate inherits its file's rank. Aider uses its own symbol weights and selection policy. [Aider map](https://aider.chat/docs/repomap.html) · [Aider implementation](https://github.com/Aider-AI/aider/blob/main/aider/repomap.py) |
| RepoCoder and RepoBench-R | RepoCoder retrieves similar code snippets and updates its query using generated completions. RepoBench-R measures cross-file context retrieval. | The local Jaccard control uses the published sparse similarity for one retrieval pass on the shared function catalog. BM25 provides an additional lexical control. [RepoCoder paper](https://aclanthology.org/2023.emnlp-main.151/) · [BM25](https://doi.org/10.1561/1500000019) |
| GraphCoder | Retrieves snippets using graphs of statement-level control flow and dependencies, then generates completions. | Its graph helps compare code contexts. Our graph links definitions, modules, and callers across files. Its full retrieval and generation pipeline is an architectural reference here. [GraphCoder paper](https://arxiv.org/abs/2406.07003) |
| LocAgent | Gives an LLM traversal and search tools over a directed heterogeneous code graph to locate files and symbols relevant to an issue. | Closest comparison for interactive graph reasoning. The Reuse Planner returns a fixed shortlist with invocation checks and caller evidence. LocAgent's interactive agent is an architectural reference here. [LocAgent paper](https://aclanthology.org/2025.acl-long.426/) |
| ROSE | Mines historical co-change associations to recommend related locations after an initial change. | The file-level analogue ranks helpers using co-change with the anchor in the last 100 scoped first-parent commits through the forecast base. It tests whether historical coupling helps retrieve a helper whose implementation can stay unchanged. [ROSE paper](https://www.st.cs.uni-saarland.de/publications/details/zimmermann-tse-2005/) |
| Agentless and SWE-bench | Agentless localizes, repairs, and validates. SWE-bench scores submitted patches using tests in the pinned repository environment. | They inform the next evaluation of downstream patch success and regression cost under the same agent budget. [Agentless paper](https://conf.researchr.org/details/fse-2025/fse-2025-research-papers/85/Demystifying-LLM-based-Software-Engineering-Agents) · [SWE-bench protocol](https://www.swebench.com/original) |

The controlled arms also include BM25 and PageRank with signature binding, reciprocal rank fusion of BM25 and PageRank over compatible candidates, and the same production planner with its graph absent. In the PageRank and co-change controls, BM25 breaks location-rank ties. Rank fusion sums $1/(60+r)$ using only the ranks where a candidate appears. The graph ablation isolates the production ranker's graph contribution while preserving its lexical scoring and call filter. [Reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114)

## Results on 51 adopted helpers

The three windows yielded 14 eligible calls in Flask, 65 in HTTPX, and 84 in pytest before sampling. The frozen sample keeps 8, 18, and 25 respectively. The eligible candidate catalog ranged from 23 to 599 functions, with a median of 71. A hit counts whether the observed helper appears in the indicated number of results. MRR@8 averages the inverse of that helper's rank, with a contribution of zero when it falls outside the first eight.

| Ranking method | Top 1 | Top 5 | Top 8 | MRR@8 |
| --- | ---: | ---: | ---: | ---: |
| Jaccard lexical retrieval | 12 | 17 | 18 | 0.272 |
| BM25 | 11 | 16 | 18 | 0.267 |
| BM25 with signature binding | **18** | 18 | 21 | 0.362 |
| Anchor-personalized PageRank | 5 | 12 | 14 | 0.156 |
| PageRank with signature binding | 15 | 26 | 27 | 0.384 |
| Historical file co-change | 4 | 13 | 16 | 0.156 |
| BM25 and PageRank rank fusion with signature binding | 17 | **35** | **36** | **0.464** |
| Reuse Planner without graph | 16 | 18 | 21 | 0.342 |
| Reuse Planner | 16 | 18 | 21 | 0.342 |

Signature binding retained all 51 reference helpers. Applied to the same BM25 ranks, it gained seven top-one hits with zero losses. The current planner's graph bonus changed four displayed rankings and left all scored reference ranks unchanged. Its text-match condition admits only 24 of the 51 references to ranking. Rank fusion retrieved 13 of the 27 references with zero lexical overlap within five results. Relative to the production planner, fusion gained 17 top-five hits with zero losses on the same cases. The gain appears in Flask (3 to 4), HTTPX (8 to 14), and pytest (7 to 17).

For example, the HTTPX case at `12dd157` supplies `httpx/client.py` as the anchor and a call with zero arguments. The masked query contains only `client`. The child at `c842c8f` calls `get_environment_proxies()` on line 233. The original planner skips the helper for zero lexical overlap. The fused ranker puts it third by combining candidates retrieved through the parent graph with the shared signature check.

The evidence favors graph retrieval as a parallel source of candidates for a short review list. The top-one results remain close, with BM25 plus binding ahead of fusion by one case. A new frozen cohort can test whether this helps an agent choose the appropriate helper. That cohort needs independently authored plans, cases that call for a new helper, and runtime checks for plausible alternatives. This replay uses deterministic ranking and signature checks to measure exact historical adoption. The separate mixed-repository benchmark measures future graph edits and the groups they affect. [Mixed-repository forecast benchmark](../project-space/mixed-benchmark.md)

## Reproduce

The runner uses the archived local bare repositories in `.pilot/python-only-transfer/repos`. Its commands take a new output directory and refuse to overwrite existing evidence.

```powershell
python -B -m fixtures.benchmark_reuse_retrieval freeze --output .pilot/reuse-retrieval-fresh
python -B -m fixtures.benchmark_reuse_retrieval replay --output .pilot/reuse-retrieval-fresh
python -B -m fixtures.benchmark_reuse_retrieval grade --output .pilot/reuse-retrieval-fresh
```

`requests.json` holds the frozen plans and sampling windows, `labels.json` holds the adopted symbols and line locations, and `predictions.json` holds all method rankings. `report.json` records counts, reciprocal rank, and paired per-case results.

The 51-case comparison is saved under `.pilot/python-only-transfer/reuse-retrieval-v3/paired-controls`. The additional PageRank-with-binding control uses the same request and label bytes as the first replay.
