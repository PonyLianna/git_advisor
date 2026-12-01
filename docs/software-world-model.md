# Architecture audit and roadmap toward a software world model

## Decision

Use Git, the typed graph, and exact graph facts as the evidence layer. Lead the next evaluation with historical retrieval and the deterministic placement baseline. Give each candidate forecast an explicit prediction for whether the graph will move, which locations will be affected, how much will change, and how uncertain those estimates are. Collect timestamped plans and isolated candidate outcomes before investing in another learned encoder.

The current runtime **does predict in an embedding space**. It uses ridge regression to predict displacement in a fixed 256-dimensional structural representation. A separate experiment jointly learned an encoder and a predictor with an EMA target encoder. On the mixed benchmark, that learned representation gave no measurable advantage over fixed motifs. Text retrieval was the strongest tested method for leading-group hits and total size error, and Jimpa gave the best group-share error. Both used retrospective change descriptions. The next decision depends on which signals persist with information available before implementation. [Runtime predictor](../jepa_git/jepa.py#L140) · [Learned encoder replay](07-jepa-predictor/encoder-benchmark.md) · [Mixed benchmark](project-space/mixed-benchmark.md)

## Current architecture

```mermaid
flowchart LR
    Git["Local or remote Git repository"] --> Read["First-parent trees and file changes"]
    Read --> Extract["Typed static extractors"]
    Extract --> Store[("SQLite snapshots and lineage")]
    Read --> Docs["Revision-scoped document cache"]
    Docs --> Space
    Store --> Motifs["Fixed typed motifs"]
    Store --> Facts["Exact node and edge coordinates"]
    Store --> Space["Module and document vectors"]
    Motifs --> Ridge["Action residual and attachment ridge"]
    Facts --> Sparse["Historical coordinate retrieval"]
    Facts --> Groups["Group occupancy and edit targets"]
    Space --> Map["E-means reference map"]
    Map --> Groups
    Map --> Motion["Member trajectories and turnover"]
    Groups --> Impact["Group-share and size ridge"]
    Motion --> Replay["Group-motion benchmark ablations"]
    Groups --> Replay
    Store --> Placement["Symbolic placement and precedents"]
    Ridge --> Viewer["Viewer and review JSON"]
    Sparse --> Viewer
    Impact --> Viewer
    Placement --> Viewer
    Motion --> Viewer
    Facts --> Score["Observed successor and scoring"]
    Ridge --> Score
    Sparse --> Score
    Replay --> Score
```

| Component | Implementation and responsibilities |
| --- | --- |
| Git acquisition and history | `open_source` uses a local repository or a temporary remote clone. `Repository.history` enumerates the first-parent chain, so a merge enters the timeline as the change from its first parent. `Repository.changes` records file changes and rename information. Pin the tip and scope to reproduce the states. [Source acquisition](../jepa_git/source.py#L45) · [Git reader](../jepa_git/git.py#L62) |
| Graph extraction | `Extractor.build` supplies files and containment and resolves syntax with language adapters. `PythonGraph` extracts declaration and call evidence, FastAPI endpoints, and ORM links. TypeScript extraction resolves symbols, imports, and static HTTP requests, then matches supported request paths to endpoints. `NativeGraph` uses optional C/C++ parsers and resolves a subset of direct calls. Languages without a syntax adapter still contribute file and directory structure. A missing edge can reflect extraction coverage or ambiguity. [Extractor](../jepa_git/extract.py#L87) · [Python adapter](../jepa_git/python_graph.py#L45) · [TypeScript link pass](../jepa_git/extract.py#L44) · [C/C++ adapter](../jepa_git/native_graph.py#L99) |
| Persistence | `write_index` stores complete graph records, file changes, lineages, and motif vectors in SQLite under a write transaction. It reuses an indexed prefix when the source settings and history agree. File lineage carries across detected renames. The initial index captures documents at the tip, with older captures available on demand. The mixed pilot has a separate compact index that reuses graph records for unchanged scoped trees. [Runtime index](../jepa_git/index.py#L36) · [Lineage](../jepa_git/extract.py#L18) · [Document cache](../jepa_git/documents.py#L30) · [Compact pilot](../.pilot/mixed-1000/dataset.py#L191) |
| Direction and placement | `direction.history` tracks file footprints and graph changes for temporal comparison. `anomaly.replay` looks for departures and subsequent reversals. `placement.evaluate` resolves candidate anchors and declared dependencies, checks rules and contracts, and compares a hypothetical typed change with local precedents. The score combines path overlap, action, motif alignment, and topic overlap. These are deterministic analyses and heuristics with inspectable evidence. [Direction](../jepa_git/direction.py#L102) · [Anomaly replay](../jepa_git/anomaly.py#L79) · [Placement scoring](../jepa_git/placement.py#L237) |
| Model and viewer boundaries | The CLI and loopback HTTP viewer expose graph snapshots, three-dimensional views, forecast replays, proposal review, and JSON export. The viewer reads SQLite in a read-only transaction and runs one indexing, training, or document-capture job at a time. POST requests check Host, Origin, and content type. JSON review packets already provide a handoff to an LLM. Candidate execution, approval, and validation environments belong to the proposed architecture below. [Viewer](../jepa_git/viewer.py#L26) · [Request handling](../jepa_git/viewer.py#L180) · [Review JSON](../jepa_git/structure_forecast.py#L167) |

### Structural coordinates and time

For the graph $G_t$ at a Git revision, `coordinates` returns a set of named facts. A node coordinate carries its ID, kind, name, and path. An edge coordinate carries its source, relation, and target. Line numbers remain useful as evidence and are omitted from coordinate identity. Define $x_t(f)=\mathbf 1[f\in G_t]$ and $d_t=x_t-x_{t-1}$. Every changed fact has sign $+1$ or $-1$. Thus $\lVert d_t\rVert_2=\sqrt{|\operatorname{supp}(d_t)|}$. Orientation uses the cosine of two nonzero sparse displacements. A file rename can preserve its ID and still change coordinate facts because the path is part of the node fact. [Exact coordinates](../jepa_git/structure_embedding.py#L14)

`graph.embed` counts node kinds, typed edges, and typed two-hop paths. It excludes containment from two-hop paths. Each motif type $\tau$ has a fixed signed BLAKE2b bucket, giving $z_{t,j}=\sum_{\tau:h(\tau)=j}s(\tau)c_\tau(G_t)$ in 256 dimensions. The shared basis makes the vectors directly comparable across commits with the same extractor and schema. Motif changes measure structural patterns. Named edits can leave counts unchanged, and hash collisions can also conceal differences. Exact facts identify where the changes occurred. [Motif encoder](../jepa_git/graph.py#L102) · [Examples of exact movement at zero motif distance](05-embeddings/structure-benchmark.md)

PCA centers a matrix of observations and uses the leading right singular vectors as PC1, PC2, and PC3. PC1 captures the most variance in the fitted sample, PC2 captures the most remaining variance orthogonal to PC1, and PC3 follows the same rule. Commit position or timestamp animates the three-dimensional view. Forecast metrics use their original coordinates. The exact-coordinate view fits its axes through the forecast base and can hide movements in newly appearing coordinates. The descriptive motif replay can fit its axes using the entire displayed history, including dates after a forecast. A saved projection therefore needs its fit interval as well as its center, axes, and explained variance. [PCA and motif replay](../jepa_git/embedding_space.py#L16) · [Exact forecast projection](../jepa_git/structure_forecast.py#L111)

### Exact-coordinate forecast and action residual

`structure_forecast.predict` searches earlier transitions for up to eight weighted neighbors. For age $i$ in commits it uses $w_i=(J_i+0.25\,\mathbf 1_{\text{matching action}})2^{-i/50}$, where $J_i$ is Jaccard overlap of intent terms. Each neighbor's additions must be absent from the parent and its removals present. The estimate is $\hat d=\sum_i w_i d_i^{\mathrm{applicable}}/(1+\sum_i w_i)$, with the extra unit of weight assigned to zero change. The outputs are signed expected coordinates. A new identity absent from the historical coordinate vocabulary requires a separate candidate generator. [Historical coordinate retrieval](../jepa_git/structure_forecast.py#L27) · [Half-life](../jepa_git/direction.py#L20)

`jepa.features` concatenates an intercept, signed log-scaled normalized motif counts, and hashed action tag, intent text, and structured hints. The block widths are 1, 256, 32, 96, and 96. Structured hints can describe an anchor, declared dependencies, and contracts. With feature matrix $X$ and outcome matrix $Y$, `fit` solves $\min_W\lVert XW-Y\rVert_F^2+\lambda\lVert W\rVert_F^2$. The implementation uses the smaller of the primal and dual systems. The first 256 outputs regress $z_{t+1}-z_t$, giving $\hat z_{t+1}=z_t+[\phi(z_t,a)W]_{1:256}$. Remaining outputs regress binary attachment labels at relation-and-kind and relation-and-node resolution. `rank_links` combines these scores with lexical evidence and returns candidate links to existing nodes. These scores are uncalibrated. [Features, ridge, and link scoring](../jepa_git/jepa.py#L38)

`transitions` uses declared plans when supplied and otherwise builds actions from commit labels and subjects. It infers attachment labels from relations between new and existing nodes, removes declared attachments, and limits the label vocabulary to training. The live model validates the index identity and training cutoff before prediction. Its motif encoder is fixed. I-JEPA's distinct learning mechanism predicts a target embedding while learning the context representation and updating its target encoder through a moving average. [Training records](../jepa_git/jepa_data.py#L113) · [Model validation and controls](../jepa_git/jepa.py#L140) · [I-JEPA](https://arxiv.org/abs/2301.08243)

### Module and document embeddings, e-means, and impact

`project_space.build_snapshot` groups source files by directory depth and adds document entities. It uses token counts from paths, symbols, and available documents, plus edges derived from graph relations and references. For term $w$, $\mathrm{idf}(w)=1+\log((1+N)/(1+\mathrm{df}(w)))$. Its unit-length vector concatenates three weighted blocks with weights $0.76$, $0.50$, and $0.28$. They represent the entity's own log-TF–IDF, relation-weighted neighbor TF–IDF, and 64 hashed topology coordinates. With vocabulary size $v\le768$, the full vector has $2v+64$ coordinates. Cosine retrieval locates intent near entities. Matching and clustering use the full vectors. [Project representation](../jepa_git/project_space.py#L195) · [Intent location](../jepa_git/project_space.py#L239)

`project_clusters.emeans` assigns points to nearest centers by squared Euclidean distance. It updates moving assignment counts $n_k$ and vector sums $s_k$ on batches using $n_k\leftarrow (1-\alpha)n_k+\alpha\,n_k^{\text{batch}}$ and the analogous update for $s_k$. A center is $s_k/n_k$. The implementation schedules $\alpha$, revives low-count centers by splitting populated ones, and performs a final mean update using last-epoch assignments. E-means optimizes clustering distortion. The cutoff map provides project-specific regions that can be evaluated as impact targets. [E-means implementation](../jepa_git/project_clusters.py#L40) · [E-means paper](https://arxiv.org/abs/2611.09501)

`BubbleMap` maps facts to regions by their paths. An intergroup edge contributes half a fact to each endpoint's group. New paths can inherit a mapped ancestor or land in outside-map group 0. For edit counts $c^+_g,c^-_g$ and total $N_\Delta$, the training target is $y=[c^+/N_\Delta,c^-/N_\Delta,\log(1+N_\Delta)]$ on moving transitions. Frequency predicts the historical mean, and ridge predicts a residual from motifs plus action features, optionally augmented with parent occupancy. Inference clips negative share estimates, normalizes positive mass, and applies `expm1` to the nonnegative size estimate in log space. This back-transformed estimate targets log size. Jensen's inequality explains why it can be below the conditional mean in fact units, especially when large edits make size highly variable. The leading group has the highest combined addition and removal share. The size and allocation estimates are conditional on observed graph movement during training. [Group map](../jepa_git/bubble_forecast.py#L26) · [Targets and fit](../jepa_git/bubble_forecast.py#L164)

`group_motion.timeline` freezes the vocabulary, IDF, cluster map, and projection for the replay. The benchmark uses the training cutoff as reference and a path-only document representation throughout. It matches modules by grouped directory path and documents by file lineage. For a group with retained members $R_g$, it measures $|R_g|^{-1}\sum_{i\in R_g}(e_{i,t}-e_{i,t-1})$ as well as the mean individual norm, entry and exit rates, and transfers. The ridge ablation sees three projected retained-member displacement coordinates, its full-space norm, mean individual movement, and two turnover rates, smoothed with an eight-commit half-life through the forecast parent. The entire-group centroid also moves when membership changes and is displayed as a diagnostic. The current replay uses persistent reference groups, so matching members across commits preserves group identity without fitting new groups at each commit. [Motion and fitting](../jepa_git/group_motion.py#L57) · [Group-motion analysis](project-space/group-motion.md)

### Offline learned encoder experiment

The mixed pilot trains an online MLP $f_\theta$ and target MLP $f_\xi$ with 16 latent coordinates. It masks 20% of parent coordinates and predicts a future embedding via a residual MLP conditioned on optional action features. The loss is predictive MSE to a stop-gradient target, a variance floor penalty on the online features, and an off-diagonal covariance penalty. The target weights update as $\xi\leftarrow0.99\xi+0.01\theta$. The regularized variant adds training-only PCA whitening to 32 dimensions and penalizes correlation. Its equal-architecture static control uses the parent as the target. After pretraining, the downstream ridge uses the frozen parent embedding with the same occupancy and action inputs as the controls. Consequently the experiment compares both the utility of the learned representation for impact and, in a separate pretraining metric, the ability to forecast the future latent state. [Pretraining and readout](../.pilot/mixed-1000/benchmark_jepa_encoder.py#L61) · [Feature preparation](../.pilot/mixed-1000/jepa_features.py#L19)

## Benchmark evidence and failure modes

The mixed replay sampled 200 later scope-touching cases from each of Linux, Cataclysm: Bright Nights, Cataclysm: Dark Days Ahead, FOnline, and KIAUH. The preceding 160 scope-touching cases per repository define its training window. Intervening first-parent snapshots maintain the commit order. All 1,000 cases have saved predictions. There are 465 exact graph movers and 535 cases with no change in extracted facts. The table scores the 465 movers. Share error is half the L1 distance between predicted and observed group allocation. Size MAE is the absolute error in total changed facts. The published methods are local ports scored on the same group targets. They return ranked locations and share the ridge size head, so the table omits an independent size score for those ports. The seeded ROSE input is retrieved from the pre-cutoff corpus using the request. [Dataset manifest](../.pilot/mixed-1000/dataset-manifest.json) · [Case predictions](../.pilot/mixed-1000/cases.jsonl) · [Published adaptations](project-space/published-impact-replay.md)

| Predictor | Leading-group hits | Share error | Size MAE, facts |
| --- | ---: | ---: | ---: |
| Historical frequency | 316 / 465 | 0.36375 | 130.27 |
| Fixed motifs and action ridge | 340 / 465 | 0.30684 | 130.21 |
| Occupancy ridge | 340 / 465 | 0.30683 | 130.20 |
| Occupancy and group-motion ridge | 340 / 465 | 0.30816 | 129.79 |
| Text nearest neighbors | 354 / 465 | 0.25078 | 127.28 |
| Graph-feature nearest neighbors | 347 / 465 | 0.25935 | 130.69 |
| Random forest | 328 / 465 | 0.35532 | 129.86 |
| ImpactMiner retrieval and history | 323 / 465 | 0.33130 | — |
| Seeded ROSE | 329 / 465 | 0.30118 | — |
| Jimpa file retrieval | 353 / 465 | 0.24330 | — |

Occupancy and group motion were correct on the **same 340 commits** and missed the same 125. Text retrieval gained 14 net hits, including 13 in Linux. Mean repository accuracy rose from 70.25% to 72.56%. Removing the three largest movements per repository leaves 346 of 450 leading-group hits for text retrieval and 345 for Jimpa. On that subset, size MAE is 67.92 for text retrieval and 69.68 for occupancy. Large changes carry substantial weight in the size metric. [Mixed results and sensitivity](../.pilot/mixed-1000/summary.json)

The learned encoder initially reached 339 of 465 hits with text, versus 340 for fixed motifs. Regularized temporal JEPA averaged 337.3 hits across three seeds, with 0.3320 share error and 137.88 facts of size MAE. Its static learned control matched its hit count on every seed. With text and tags removed, fixed motifs scored 316 hits and regularized temporal JEPA averaged 284.3. On the 458 movers whose parent motif was absent from training, that comparison was 309 versus 278.3. Effective rank improved from about one to roughly 8–10 in four repositories, with KIAUH near 2.2. On motif movers, latent MSE exceeded same-encoder persistence in every reported seed and text regime. Improving rank addressed representational collapse while downstream performance continued to favor the fixed features. Under squared error, a point prediction estimates the mean of plausible directions. If alternative changes move the representation in different directions, that mean can lie near the parent or far from every likely outcome. This motivates testing conditional scenarios and movement gating. [Encoder results](07-jepa-predictor/encoder-benchmark.md) · [Regularized scores](../.pilot/mixed-1000/jepa-encoder/regularized/summary.json)

Other targets reveal different limits. On the 500-case Bright Nights replay, exact-coordinate retrieval had aggregate RMS L2 error 3.406 versus 3.390 for no change, with 481 ties and 19 losses. The graph recorded 3,922 newly seen facts out of 5,746 changed facts. On the FastAPI motif replay, the SDK migration accounted for 99.7% of the persistence baseline's squared error. Excluding it from the nonzero evaluation left RMSE 1.857 for the action ridge and 0.610 for persistence across 18 cases. In a separate anomaly replay, excluding that migration from later training folds reduced one stationary formatting case's forecast RMSE from 4.573 to 0.112. These are observed sensitivities to novelty, change magnitude, and high-leverage training points. [Bright Nights exact results](../.pilot/cataclysm-500/results.json) · [FastAPI predictor replay](07-jepa-predictor/README.md) · [Anomaly replay](05-embeddings/anomaly-replay.md)

| Failure mode | What to preserve or change |
| --- | --- |
| Outcome information in action descriptions | Commit subjects and tags may mention the selected implementation. The encoder replay loads held-out successor arrays after predicting and includes a no-text arm. Preserve these checks. Add field-level availability times for issue revisions, plan edits, file lists, review labels, and CI. Treat the retrospective arm as a distinct measurement. [Split and scoring](../.pilot/mixed-1000/benchmark_jepa_encoder.py#L227) |
| Selection, duplication, and chronological leakage | Earlier test commits may legitimately supply already-observed parent history in a rolling replay. Freeze fitted artifacts per fold and enforce that boundary for vocabulary, normalizers, thresholds, embeddings, and retrieval indexes. Group cherry-picks, issue series, and near-identical patches as one evaluation unit. Exact novelty of motif vectors only tests equality in a coarse representation. |
| Map and coordinate drift | Export the basis, reference revision, extractor version, coverage, fit window, and document mode along with each embedding. Measure retained-member movement and turnover independently. New map versions should preserve stable path anchors where available and record split or merge correspondences, plus an unmatched region. Use full-space error for model comparison. |
| Imbalance and outside-map areas | Under the cutoff maps, the same group led all 81 DDA movers. In FOnline it led 92 of 98. KIAUH's outside group led 54 of 73 movers and occupancy picked it zero times in those cases. Preserve outside-group labels and track their recall. Add a graph-movement gate and per-repository, per-group, and discovery metrics before using top-group accuracy to choose a model. [Mixed repository breakdown](project-space/mixed-benchmark.md) |
| Parser coverage and identity drift | The live Bash graph has file and containment evidence, while the published retrieval adapters can index Bash function bodies. C++ trailing-return refactors generated large fact churn. Record adapter capability and extraction diagnostics, audit representative deltas, and version identity rules before comparing targets across languages or versions. A stationary graph may still contain meaningful behavioral changes. [Native and Bash coverage](project-space/mixed-benchmark.md) · [C++ churn examples](project-space/group-motion.md) |
| Generalization | The published mixed score fits separately per repository. The result supports comparison on those histories. Transfer to a new project requires repository-held-out evaluation and transferable targets such as typed relations, path roles, or ranked local candidates. Group IDs are local to one map. |

## Target architecture

The primary prediction object should be a set of possible changes anchored to a specific commit. Its evidence layer should retain Git provenance, typed relations, exact facts, graph coverage, and the model and map versions used for the forecast. This lets the viewer draw trajectories and lets the agent trace a prediction to code and precedents. Motifs, retrieval, and optional learned embeddings can all supply the same forecast interface. A change in the model then becomes a benchmark comparison with a stable output and target.

```mermaid
flowchart TD
    Sources["Git snapshots, timestamped issue versions, CI results"] --> Evidence[("Versioned graph and event store")]
    Evidence --> Context["Point-in-time graph and retrieval context"]
    Intake["Task and acceptance criteria"] --> Agent["LLM planning agent"]
    Context --> Agent
    Agent --> Actions["Candidate plans or exact patches"]
    Actions --> Forecast["Forecast API"]
    Context --> Forecast
    Forecast --> Base["Retrieval, symbolic checks, statistical baseline"]
    Forecast --> Model["Optional learned residual"]
    Base --> Uncertainty["Calibration and abstention"]
    Model --> Uncertainty
    Uncertainty --> Review["Risk, constraints, cost, and evidence"]
    Review --> Agent
    Review --> Viewer["Graph viewer and structured report"]
    Review --> Approval["Policy and approval gate"]
    Approval --> Isolate["Isolated workspace at the pinned base"]
    Actions --> Isolate
    Isolate --> Verify["Re-extract graph, check build and tests"]
    Verify --> Outcomes[("Observed candidate outcomes")]
    Outcomes --> Eval["Paired evaluation and later training"]
    Eval --> Forecast
```

At request time, model artifacts are immutable. Cache keys include repository identity, base SHA, scope, extractor and map versions, and normalized action hash. A forecast response should distinguish known graph locations and an outside or unresolved region, report optional entity-level edges and affected test candidates, and include the sample sizes underlying uncertainty estimates. Attach local graph evidence and prior commits to each consequential recommendation. Observed outcomes enter the log after validation and become eligible training data in a later chronological fold.

## Six development stages

### 1. Temporal JEPA

Start with persistence, the recent mean or last observed displacement, retrieval, and a regularized autoregression. For history length $p$, fit $\hat z_{t+1}=z_t+b(a_t)+\sum_{i=0}^{p-1}A_i\Delta z_{t-i}$. Compare $p=1$ with a small higher-order variant. A low-rank $A_i$ or scalar decay reduces variance where moving cases are scarce. Evaluate both commit-index gaps and elapsed time, and both direct horizon heads and recursive rollouts at 1, 5, and 20 first-parent steps. Recursive rollouts reveal compounding error. Require a history-shuffle control and equivalent action inputs to isolate the contribution of time. Keep stable coordinates within each window.

**Feasibility.** The baselines can run on existing mixed data. One more compact JEPA experiment is defensible after prospective data collection. Predict residuals against a fixed or EMA target and compare with frozen PCA, a random encoder, and a same-state encoder of equal width. Monitor singular spectra, effective rank $\exp(-\sum_i p_i\log p_i)$ with variance shares $p_i=\sigma_i^2/\sum_j\sigma_j^2$, and calibration on both movers and stationary cases. Promote a temporal encoder only if it improves a forecast outcome beyond simpler history features and same-encoder persistence on fresh folds. [Learned encoder precedent](07-jepa-predictor/encoder-benchmark.md) · [VICReg](https://arxiv.org/abs/2105.04906)

### 2. Graph JEPA

First record typed additions, removals, source evidence, and stable entity identities as events. Compare typed neighborhood counts, one- and two-hop dependency propagation, and co-change retrieval on the same candidate set. A Graph JEPA experiment can mask a typed neighborhood and use a relation-aware encoder $h_v'=\sigma(W_0h_v+\sum_r\sum_{u\in N_r(v)}W_r h_u/c_{v,r})$ to predict its future representation from the current graph and action. Use edge and node readouts to score typed additions and removals. Sample plausible nonedges from the parent graph, preserve edge direction, constrain removals to existing facts, and measure how often the candidate generator includes the actual target. Represent new nodes as typed slots attached to known locations or an outside region before assigning a new ID.

The first placement experiment links Stage 02 to Stage 05. It ranks Python modules outside the plan's anchors using distance, typed paths, direction, and intent. A matched JEPA loss tests whether predicting local latent movement adds anything to that ranking. The forecast carries source-backed paths for review. [Directed dependency path experiment](07-jepa-predictor/cross-repository-study.md#directed-dependency-paths-for-impact-ranking)

**Feasibility.** Begin with small changed neighborhoods and a relation-aware message-passing baseline. TGN-style memory becomes a research option after event identity, timing, and per-edge coverage are reproducible. Use chronological memory updates, including held-out inference updates only when those events have become observable. Report new-node recall and typed-edge AUPRC on held-out repositories, alongside the extra time and memory. [R-GCN](https://arxiv.org/abs/1703.06103) · [Temporal Graph Networks](https://arxiv.org/abs/2006.10637)

### 3. Hierarchical JEPA

Use repository, subsystem, module, file, class, and function or method by their stable containment and ownership relations. Retain individual structural relationships as targets, including cross-level links. Start with a deterministic hierarchy and parent-conditioned retrieval. Predict counts at the finest observable level and aggregate using $\hat c_{\text{parent}}=\sum_{i\in\text{children}}\hat c_i$, with a documented assignment rule for cross-boundary edges. Train coarse and fine heads with explicit resolution weights and a consistency penalty if the independent heads disagree. Cross-subsystem links use a separate channel so parent pooling preserves the signal from boundary changes. E-means can provide a navigable view alongside the hierarchy, with versioned group and lineage mappings.

**Feasibility.** Deterministic aggregation is practical with current graphs. Learned subsystem pooling depends on better symbol coverage, especially across languages. Evaluate file and symbol precision, group-share error, rare subsystem recall, and consistency. Compare learned pooling with the identical deterministic hierarchy to test whether the learning step retains more local information.

### 4. Probabilistic JEPA

Start with a hurdle forecast for the exact target $D$. Let $\pi=P(D\ne0\mid s,a,H)$ and use $(1-\pi)\delta_0+\pi P_+(D\mid s,a,H)$. Predict movement with a calibrated classifier, size conditional on movement with empirical or quantile regression, and location shares conditional on movement and scale. This addresses the 535 stationary cases directly. To represent several plausible futures, serve weighted historical scenarios or quantiles before introducing a mixture decoder or latent ensemble. Check drift with nearest-neighbor distances, outside-map rate, feature coverage, and ensemble disagreement. Provide abstention or a wider review range when the calibration cohort is too sparse or the case is outside its observed support.

**Feasibility.** The hurdle model and empirical scenario baseline fit the current data. Use ordered calibration windows, Brier score and reliability diagrams for movement, and interval coverage and width for size. Begin with block-aware empirical calibration. If introducing conformal or online calibration, state its assumptions and report coverage by window, repository, and shift type. A confidence region for a forecast has operational meaning when its coverage and usefulness are measured on future cases. [Adaptive online conformal inference](https://jmlr.org/papers/v25/22-1218.html)

### 5. Action-conditioned JEPA

Use $\hat S_{t+h}=F(S_t,a,H_{\le t})$ with explicit action provenance. Represent adding a feature, refactoring, dependency changes, boundary changes, removal, test updates, and debt work as typed operations with an intent, exact base, known anchors, declared touched paths, and constraints. Keep intent-only requests, structured plans, and exact patches as separate inputs with separate accuracy reports. For a patch, applying it in an isolated workspace and re-extracting the graph can establish its immediate static delta. Reserve prediction for indirect impact, likely validation failures, and outcomes that require additional implementation or expensive checks.

The Click rename trial now exercises admission, capture, and scoring on an externally authored request. It forecasts deterministic effects of the requested symbol change and subtracts verified matches before measuring residual effects. The review report can use both the expected caller updates and the residual-movement signal. [Scored external request](07-jepa-predictor/cross-repository-study.md#first-scored-external-request)

**Feasibility.** The existing placement and ridge paths can accept structured intent. Commit replay estimates outcomes conditional on actions people chose and recorded. It cannot establish what would have happened with an untried action. For one task and base, apply multiple plausible candidates with identical budgets, run the same validations, and score the pre-execution ranking against all observed outcomes. Randomize candidate order where useful, record rejected or failed candidates, and retain the issue versions and plan timestamps. This supports comparison of the tested alternatives and supplies intervention data for later action-conditioned learning. [Current supplied-plan interface](../jepa_git/jepa_data.py#L93) · [Intervention and comparison foundations](https://miguelhernan.org/whatifbook) · [Action-conditioned V-JEPA 2 precedent](https://arxiv.org/abs/2506.09985)

### 6. Software world model

Compose typed state, evidence retrieval, action forecasts, objective checks, and isolated validation. The attainable early system locates affected areas, estimates graph-edit mass with uncertainty, explains risky boundaries, and collects evidence to compare candidate changes. Regression risk and reliable test selection require build results, test inventory and timings, coverage or traces, and labels that distinguish failures introduced by a candidate from pre-existing failures and flakes. Long-horizon optimization and behavioral prediction also need repeated interventions, execution evidence, and validated outcomes across repositories. Evaluate the integrated system on verified task success, constraints, tests, cost, and observed regret against tested alternatives. Treat multi-step planning in a learned latent model as a research hypothesis until it adds value over the same agent with retrieval, deterministic graph analysis, and tests.

## LLM planning and execution interface

| Workflow step | Proposed interface and outcome |
| --- | --- |
| 1. Receive the task | `register_task(repo, base_sha, issue_version, constraints, acceptance)` creates a stable task ID and pins the observed starting state. |
| 2. Retrieve context | `get_context(task_id, query, budget)` returns typed graph neighborhoods, code and document spans, past examples, adapter coverage, and provenance. The tool treats repository content as evidence. |
| 3. Propose candidates | `submit_candidates(task_id, candidates)` records each structured plan or patch with its pre-execution timestamp, content hash, declared scope, and expected objective changes. |
| 4. Forecast consequences | `forecast(task_id, action_id, horizon)` returns movement probability, projected impact and size, support for each claim, and the model, calibration, and map versions. |
| 5. Evaluate objectives | `compare_candidates(task_id, forecast_ids, policy_id)` returns hard-gate findings, a Pareto comparison, uncertain outcomes, and high-value checks. |
| 6. Select or clarify | The agent records the choice and its evidence. Low support or unresolved hard constraints can trigger focused retrieval, a smaller candidate, or human review. |
| 7. Implement in isolation | An execution service checks authorization for the base and candidate and opens a dedicated worktree or sandbox. It applies one bounded change under the granted policy. |
| 8. Validate | `validate_candidate(run_id, checks)` re-extracts the graph, evaluates rules, and runs permitted build and test commands with time, disk, and network limits. Run a common acceptance suite for paired evaluations. |
| 9. Compare | `record_outcome(run_id)` saves actual graph edits, validation outcomes, extractor coverage, time, and per-head errors for comparison with the original immutable forecast. |
| 10. Learn | A later evaluation job aggregates independently recorded outcomes and labels. Promotion is versioned and uses a fresh chronological holdout. |

A minimal response can carry machine-readable risk, evidence, and missing information. The following values illustrate the proposed contract.

```json
{
  "schema": "change-forecast-v1",
  "task_id": "task-42",
  "base_sha": "<pinned Git SHA>",
  "action_id": "candidate-b",
  "mode": "structured_plan",
  "horizon": {"value": 1, "unit": "implementation"},
  "model_version": "retrieval-1",
  "map_version": "subsystems-3",
  "calibration_version": "rolling-window-4",
  "movement_probability": 0.72,
  "size_if_moving": {"unit": "exact_graph_facts", "median": 18, "interval_90": [4, 55]},
  "impact_share_if_moving": [{"region": "backend/api", "share": 0.8}, {"region": "outside_map", "share": 0.2}],
  "evidence": [{"path": "backend/api/routes.py", "line": 31, "revision": "<evidence SHA>", "relation": "HANDLED_BY"}],
  "checks": [{"id": "api-boundaries", "status": "pending_validation"}],
  "missing_evidence": ["test coverage for the new connector"],
  "decision": "review"
}
```

Keep the predictor read-only and enforce permissions at the executor. Use immutable candidate hashes, pinned base revisions, path and command policies, and isolated credentials. Require authorization at the policy boundary for writes outside the workspace, network or deployment actions, and publishing or merging. Recheck the base revision before any accepted integration. Preserve logs and the patch for review. Roll back by abandoning the isolated candidate or restoring its recorded pre-candidate state. A local worktree isolates branches and files. Executing untrusted builds also needs process and secret isolation.

## Optimization objectives

Use constraints and measurable task outcomes as the decision layer. Let $m_j(S)$ be a measured quantity, $b_j>0$ a reference scale, and $d_j$ a sign that makes increases undesirable. For each candidate compute $c_j(a)=d_j[m_j(S_a)-m_j(S_0)]/b_j$. Enforce hard constraints first. Show the feasible Pareto frontier when there are real tradeoffs. For tasks with agreed weights, rank by $J(a)=\sum_j w_j\mathbb E[c_j(a)] + \lambda\,\operatorname{CVaR}_{0.9}(L(a))+\rho\,\mathrm{Cost}(a)$, where $L$ is a defined failure loss and the CVaR term measures expected loss in its worst 10%. Evaluate expected losses with calibrated predictions or use measured results when available. Publish weights, uncertainty, and missing dimensions with the report. A learned quality scorer should earn its place by predicting validated outcomes better than this transparent method.

| Objective | Measurement and interpretation |
| --- | --- |
| Coupling and cohesion | Sum of policy-weighted dependencies crossing module boundaries, normalized by eligible edges. Within modules measure internal edge density or the share of related endpoints that stay together. Use fixed boundaries or report when the candidate changes them. |
| Dependency complexity and cycles | Track fan-in and fan-out quantiles, newly reachable pairs, and the size and membership of strongly connected components on defined relation types. Treat a prohibited newly introduced cycle as a hard constraint. |
| Structural stability and change locality | Record exact added and removed facts, affected paths, and share within the declared neighborhood. A large intentional refactor can justify movement. Compare impact with the task's scope and expected changes. |
| Maintainability and debt | Use explicit violations, repeated or duplicate code findings, deprecated dependency inventory, and testability indicators with detector versions. Link each metric to the policy it represents. |
| Regression risk and tests | Track introduced failures against the same checks at the base. Measure changed-line or changed-branch coverage when instrumentation exists, failing-test recall under a test budget, flake rate, and validation runtime. |
| Computational efficiency and cost | Measure build and execution latency, peak memory, CPU, I/O, model tokens, and expected developer review time where available. Lock the environment when comparing candidates. |
| Prediction uncertainty | Record calibrated risk, interval width, abstention, and out-of-distribution indicators. Trigger extra validation when risk or missing evidence makes a choice sensitive to the forecast. |

An embedding distance can serve as a novelty or retrieval feature. To establish a link to software quality, test whether it predicts independently measured regressions, boundary violations, review outcomes, or other defined objectives conditional on size and extractor coverage. Report its added value over those controls and retain the objective measurements for decisions.

## Experimental protocol

### Reproducibility and forecast-time information

1. **Lock the existing replay.** Keep the 1,000-case manifest, original parent and successor SHAs, scopes, and saved forecasts as a regression fixture. Reproduce published controls per case before changing representations. Capture extractor and parser versions, map ID, dependencies, seeds, and evaluator version. Compare outputs across repeats and label extraction failures explicitly.
2. **Create independent chronological folds.** Use early training, later validation and calibration, and a locked future test window per repository. Use several rolling origins, including a release or migration boundary. Leave enough space at fold boundaries for the forecast horizon and group related commits by issue, patch family, or equivalent change. Fit all transforms on eligible training history. Record which earlier observations were available at each inference origin. Use a final unused future window for decisions after model selection. The existing mixed holdout has already informed model design.
3. **Audit information availability.** Store `available_at` and original source ID for each action field. Score state-only, pre-implementation issue or structured plan, retrospective subject, and exact patch arms using their respective information sets. Test that replacing a held-out successor or shuffling inputs the model should never read leaves exported predictions identical. Store predictions before loading the scoring targets. Verify the forecast base against the actual first parent in historical replay.
4. **Test transfer.** Hold out one repository at a time, including related project families such as the two Cataclysm forks in the same outer fold. Compare zero-shot transfer with a small chronological adaptation budget. Use held-out parent structure and adapter capabilities under a declared protocol. Aggregate macro and pooled metrics. Expand to additional repositories and languages and reserve at least one independent future cohort for cross-language claims. Treat exact motif novelty and patch-family novelty as separate measures.
5. **Collect prospective outcomes.** Start with shadow forecasts from timestamped issues and draft plans. Before work begins, pin the time and base SHA and save candidates and forecasts. Later match them to the final implementation and record timing, follow-up changes, and selection bias. Run a second experiment that applies multiple plausible alternatives to the same base and observes their outcomes under identical checks. These paired cases test decisions, including when the agent abstains or chooses a more expensive validation.

### Controls and ablations

| Question | Same-information comparison |
| --- | --- |
| Does the system detect movement at all? | Compare always-stationary, historical and rolling prevalence, logistic or tree-based movement gates, and calibrated retrieval. Evaluate all commits. |
| Does structure add to text? | Compare text-only BM25 or TF–IDF retrieval, Jimpa, graph-only nearest neighbors, and text plus graph. Use the same corpus cutoff and candidate budget. Add path-frequency, co-change, size median or quantile, and no-change controls. |
| Does the target representation improve? | Compare signed motifs, unhashed typed counts, exact fact summaries, deterministic hierarchy, frozen PCA, random encoder, and static and temporal encoders matched on dimension and readout. Evaluate high collision and novel-entity cases. |
| Does movement carry forward? | Compare parent occupancy, lagged deltas at matched horizons, retained-member centroid, mean individual movement, turnover, and a matched-size time-shuffled block. Compare fixed e-means, stable directory groups, and Lloyd clustering using the same representation and scoring map. |
| Does the action change the forecast for the right reason? | Compare state-only, intent-only, structured fields, and action features shuffled within type and area. Compare candidate plans on the same base. Keep controlled prospective actions as the primary test. |
| Do learned graph and uncertainty components earn their cost? | Use the same candidate generator and compare propagation, relation-aware encoder, and temporal memory. Compare point estimates, empirical scenarios, calibrated quantiles, and ensembles. Give each arm the same latency and review budget. |

Measure feature contribution by paired block ablation and permutation within repository, time window, and comparable activity stratum. Group correlated features such as paths and symbols. An ablation measures incremental predictive value in that model and data regime. Use fixed widths and seed budgets for learned control arms. Report pretraining performance, representation rank, and downstream error independently.

### Scoring and decision rules

- **All commits.** Report movement Brier score, binary log loss, precision-recall by threshold, false alarms on stationary snapshots, and unconditional changed-fact MAE. For a probabilistic model, its expected size combines its movement probability with the predicted conditional mean. Break out syntactically stationary but behaviorally significant examples where test evidence exists.
- **Graph movers.** Report top-1 and top-k affected group accuracy, mean group-share error, size MAE and median, interval coverage and width, and the rate of predicting the outside group when it leads. Report file and symbol recall at a fixed inspection budget, typed-edge precision and recall, and how much mass falls on novel coordinates. Report baseline and median size per repository. For leading-group size comparisons use common hits or all cases, with each method's hit-conditioned size as a secondary view.
- **Exact and latent targets.** Measure sparse signed edit L2 and precision-recall, plus direction only when both displacements have nonzero norm. Measure latent error versus persistence in the same fitted basis. Report separate errors by horizon, coverage tier, change size, and novelty. Keep PCA views for case inspection and calibration diagnostics.
- **Agent decisions.** Compare the same agent, task and token or time budget with and without the forecast tool. Score acceptance and constraint violations, regressions on the common validation suite, validation effort, approval escalations, and regret $J(a_{\mathrm{selected}})-\min_{a\in A_{\mathrm{tested}}}J(a)$ among observed candidates. Track risky cases the forecast surfaced and both unnecessary and missed inspections.

The first reuse replay verifies helper behavior in FastAPI Template and Click and compares a matched source-only and graph-assisted model input. Both retrieval methods found all six reference helpers. The local model's preference for the first displayed candidate persisted across both evidence arms and a reversed order. Candidate-order stability is an empirical check for later decision comparisons. [Reuse and caller-review replay](07-jepa-predictor/cross-repository-study.md#reuse-and-caller-review-for-an-llm)

The contract gate checks each proposed call before candidate selection. The same-base FastAPI patch comparison uses the selected helper and runs an endpoint acceptance test before interpreting the graph delta. This supplies a first end-to-end decision check with a registered call, implementation, and outcome. [Contract screening and reuse patch comparison](07-jepa-predictor/cross-repository-study.md#contract-screening-and-the-first-reuse-patch-comparison)
- **Uncertainty and statistical comparisons.** Predeclare one primary endpoint per task type. Compute paired differences on identical cases and confidence intervals by resampling issue blocks or contiguous time blocks within repositories. Cluster prospective alternatives by task. Show per-repository effects and block-length sensitivity. Five repositories support case-level comparisons on these histories and limited inference about transfer; report a leave-one-family-out sensitivity and acquire more project families for broader inference. Publish predeclared tail or outlier sensitivity alongside the complete sample. If formally testing multiple variants, correct the comparison family with Holm or reserve a single locked comparison. [Stationary bootstrap foundations](https://doi.org/10.1080/01621459.1994.10476870)

For the next release, preregister group-share error on movers as the primary impact endpoint and movement Brier score on all cases as the primary gate endpoint. Select the comparator and minimum useful improvement on validation data. A proposed promotion rule is a paired 95% interval favoring the new model on the primary endpoint, size MAE within a predeclared noninferiority margin, and acceptable outside-group recall and forecast latency at a fixed inspection budget. Collect more independent blocks if the intervals span both a meaningful benefit and harm. Set the margin and budgets from the intended workflow before opening the locked test window.

## Computational requirements and scalability

Let $T$ be the number of indexed commits, $F_t$ the number of files, $n_t,m_t$ graph nodes and edges, $N$ embedding entities, $d$ vector width, $k$ groups, $B$ e-means epochs, $s$ training samples, $p$ ridge input width, and $q$ output width. The key workload is reconstructing historical graph and feature evidence. The current pilot indexes occupy about **898 MB for 2,680 Linux snapshots** and **3.95 GB for 1,001 Bright Nights snapshots**. They use different graph layouts and scopes. Their sizes illustrate the storage exposure and do not estimate speed or compression for the same corpus. [Runtime storage](../jepa_git/index.py#L36) · [Compact pilot storage](../.pilot/mixed-1000/dataset.py#L191)

| Operation | Current cost and proposed treatment |
| --- | --- |
| Index and graph serialization | Full snapshots cost $O(\sum_t(n_t+m_t))$ graph records plus path and commit metadata. The runtime walks scoped trees and builds and links graph records per new revision even when it can reuse syntax or blob inputs. The TypeScript subprocess rebuilds the analysis when its scoped source map changes. Measure parse and relink separately. Reuse identical scoped trees, cache facts by blob and extractor version, and add typed delta storage with periodic checkpoints where parity tests show identical graph reconstruction. Invalidate relations when their source blob, resolution context, or dependency changes. |
| Motifs and exact coordinates | Node and edge iteration is linear in graph size. Two-hop counting adds $O(\sum_v\bar d_v^-\bar d_v^+)$ work where degrees count distinct incident motif types. Cold placement and backtests deserialize and diff many graphs, and sparse dictionaries can dominate memory. Maintain fact deltas and motif increments locally at changed endpoints. Validate incremental results against full recomputation on renames, dependency changes, and merges. |
| Project space, PCA, and groups | Dense embeddings use $O(Nd)$ memory, with $d\le1600$. Full centered SVD costs roughly $O(Nd\min(N,d))$. E-means assignment costs $O(BNkd)$ using batches. Group motion can rebuild the vector space for each distinct revision. Cache frozen embeddings and projections by reference and tree, update affected entity neighborhoods, and profile top-component PCA if full SVD becomes material. Compare approximate or sampled results against the existing transform and ranking before adopting them. |
| Retrieval and placement | Current matching can scan the available history for a request. Use a point-in-time lexical inverted index and a typed fact or path lookup for candidates. Restrict graph exploration by scope and depth. An approximate vector index is justified when exact candidate scoring exceeds a measured time budget. Keep candidate recall against exhaustive retrieval as an acceptance check. |
| Regression and neural training | Ridge uses the cheaper primal or dual system. Forming its Gram matrix costs on the order of $sp\min(s,p)$, and factoring costs $\min(s,p)^3$ plus the multihead solves. The exact attachment vocabulary can expand $q$. Sparse target representations or candidate-based readouts keep this bounded on larger indexes. The current encoder experiment uses 100 epochs and CPU-sized MLPs. A local $L$-layer graph encoder has work on the order of $L(md+nd^2)$ with shared relation transforms and the sampled graph's $n,m$. Relation weights and temporal memory can increase it. Start with CPU retrieval and regression and bounded neighborhoods. Measure neural training memory before committing to a GPU or full-graph model. |

Profile cold and warm indexing, disk bytes per revision and changed fact, graph reconstruction, full and incremental motion replay, forecast p50/p95 latency, peak RSS, and concurrent read throughput. Fix the SHAs, scopes, environment, cache state, and thread counts. Use the compact Linux and Bright Nights indexes for scale and a smaller Python project for instrumentation. Build or test execution gets its own cost and latency budget. Consider the simpler representation or storage layout successful when it preserves needed predictions and evidence and improves that budget on the same inputs.

## Implementation order and promotion gates

The first implementation milestone is **a reproducible point-in-time retrieval and movement baseline**. It addresses the strongest signal found in the saved replay and tests the largest validity gap. The priority below allows calibration and pre-change action capture early because they help decision support even if every learned model remains experimental.

| Priority | Work and dependency | Risk and validation criterion |
| --- | --- | --- |
| P0 | Archive manifests, current outputs, adapter coverage, and a per-case forecast contract. Specify movement, exact impacts, group allocation, and file rankings. | Preserves the interpretation of a graph mover across future schema changes. Reproduce archived occupancy and retrieval predictions and confirm known parser blind spots with fixtures. |
| P1 | Build point-in-time request, graph, and outcome datasets. Add simple movement and size baselines, text retrieval, and a frozen typed retrieval control. Depends on P0. | Retrospective descriptions can inflate scores. Run leakage interventions and lock prospective action versions, chronological folds, and common scoring. Report all cases and mover-only errors. |
| P2 | Improve symbol and lineage coverage where audit cases show material churn. Add outside-map detection, a hurdle forecast, calibration, and evidence in the viewer. Depends on P0–P1. | Changes in target definition can simulate model improvement. Version extractors and report old and new targets in parallel. Measure calibration, outside-map recall, interval width, and latency. |
| P3 | Ship the read-only forecast interface and collect prospective shadow outcomes. Run human-reviewed, isolated paired patch comparisons. Depends on P1 and a verified execution policy, with calibrated reports from P2 as available. | Candidate selection can bias the outcome data. Preserve all evaluated candidates and their prerequisites, compare against the same agent without forecasts, and measure paired regret, acceptance, and validation cost. |
| P4 | Test Temporal JEPA on locked folds and prospectively recorded actions. Add local Graph JEPA and hierarchical heads only after matching strong controls on their respective targets. Depends on P1–P3 data and stable graph identity. | Small moving cohorts, collapse, or coarse readouts can create misleading improvements. Require fresh chronological and repository-held-out lift, anti-collapse diagnostics, and an acceptable latency budget. |
| P5 | Add learned probabilistic or action-conditioned components when empirical scenarios and retrieval leave meaningful errors and paired actions are available. Depends on P2–P4 evidence for the relevant output. | A model may learn chosen-action correlations or miscalibrated uncertainty. Require reliable future-window coverage, better paired decision outcomes, and adequate support for out-of-distribution cases. |
| P6 | Run limited planning loops with verified execution and decision logs. Expand to longer horizons only when isolated single-step results show repeatable gains. | Multi-step errors and validation costs accumulate. Compare multi-step outcomes against the same agent and deterministic tools, and require measured benefit under the same execution budget and approval policy. |

**Established results.** The repository provides Git-derived architecture snapshots, deterministic exact and motif representations, group maps, chronological forecasts and replays, and exportable evidence. The saved mixed replay favors retrieval over the tested ridge variants on several endpoints. The learned encoder and group motion have yet to demonstrate a consistent gain on their respective tasks.

**Engineering proposals.** Version forecast and outcome records, construct point-in-time datasets, add movement gating and calibrated retrieval, and preserve stable hierarchy and map references. Use isolated agent-assisted evaluation with tests to gather comparable outcomes. Each can proceed as an independently benchmarked change.

**Research hypotheses.** Temporal or graph JEPA adds transferable forecast information. Latent uncertainty can help compare competing implementations. Multi-step latent planning improves verified software outcomes. Each hypothesis requires its own matched baseline and prospective evidence.
