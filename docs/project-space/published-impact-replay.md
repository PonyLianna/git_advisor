# Published change-impact methods on Cataclysm

The replay uses the original 500 sampled commits, the same five e-means groups, and the same exact graph-diff targets as the earlier predictor benchmark. Sixty cases had graph movement. The training boundary is `a904535`. The benchmark archives reuse recorded commit subjects as proxies for proposed changes.

## Implemented methods

| Method | What this replay implements |
| --- | --- |
| ImpactMiner text retrieval | The request-only mode builds a method-level TF-IDF corpus, fits a 100-component truncated SVD, and ranks methods by cosine similarity. The corpus contains C/C++ function definitions from the training cutoff. Tree-sitter supplies method boundaries in place of the Java plugin's source tooling. [ImpactMiner paper](https://www.cs.wm.edu/~dposhyvanyk/pubs/ImpactMiner_ICSE%2714_CRC.pdf) · [Underlying evaluation](https://memphis-cs.github.io/comp-7085-8085-2012-fall/papers/Gethers2012ICSE.pdf) |
| ImpactMiner retrieval and history | The published fusion alternates between the text ranking and a historical co-change ranking, skipping duplicates. The first text result supplies the seed. Historical transactions include added, removed, and edited methods derived by comparing C/C++ method bodies in the pre-cutoff Git history. This replay uses the two components available from source and history. [Fusion procedure](https://memphis-cs.github.io/comp-7085-8085-2012-fall/papers/Gethers2012ICSE.pdf) |
| ROSE file rules | Compute each candidate file's co-change frequency conditional on the seed file. Use the paper's navigation thresholds of support ≥ 1 and confidence ≥ 0.10. The top LSI method supplies its file as a seed. The total-impact score includes the seed and its suggested additional files. A seed-only control shows the effect of adding co-change suggestions. [ROSE paper](https://www.st.cs.uni-saarland.de/edu/recommendation-systems/papers/zimmermann05.pdf) |
| Jimpa file retrieval | Build a document for each file from past commit titles that touched it, then use the paper's term-saturation, length-normalization, and document-frequency weighting to rank probable files. This corpus uses the available Git titles as historical descriptors. [Jimpa paper](https://citeseerx.ist.psu.edu/document?doi=e4ebf40c7fc934598ba012e8fe38253be7de081a&repid=rep1&type=pdf) |

The replay uses a frozen cutoff corpus of 302 C/C++ files and 5,268 methods. Candidate files must still exist in the forecast parent. Its file and method rule tables use commits through the cutoff. The seed comes from the request and the frozen LSI corpus. Test diffs are used only as scoring targets. These are local implementations of the published methods. The original ImpactMiner is an Eclipse plugin that mines SVN history and uses Java AST tooling. The LocAgent paper uses a Python graph extractor, so its published implementation falls outside this C/C++ replay. [ImpactMiner implementation](https://www.cs.wm.edu/~dposhyvanyk/pubs/ImpactMiner_ICSE%2714_CRC.pdf) · [LocAgent graph construction](https://aclanthology.org/2025.acl-long.426.pdf)

## Scoring

The published methods return ranked code locations. For group scoring, we take up to ten locations, convert each rank to a reciprocal-rank weight, and sum the weights by the file's frozen group. The historical group distribution is used when retrieval returns an empty ranking. Leading-group hits count top-one matches. Group-share error is total variation distance between predicted and observed group distributions.

The published methods' ranked output supports a comparison of **where** edits land. To also score the number of facts attributed to each group, every method uses the same total-size estimate from the occupancy model. Multiply this common estimate by the model's predicted group shares and sum absolute count errors across groups for each case. This scores allocation at a fixed total size. The common size estimate itself has an overall MAE of 66.82 changed facts on the 60 movers.

## Results

| Method | Leading group hits | Mean group-share error | Mean group-count error at the common size |
| --- | ---: | ---: | ---: |
| Occupancy ridge | 32 / 60 | 0.5014 | 94.64 |
| Ridge with group motion | 33 / 60 | 0.5117 | 100.91 |
| Text nearest neighbors | 34 / 60 | 0.4472 | 87.51 |
| ImpactMiner text retrieval | 23 / 60 | 0.5682 | 84.65 |
| ImpactMiner retrieval and history | 22 / 60 | 0.5785 | 80.64 |
| ROSE with a retrieved seed | 21 / 60 | 0.6417 | 79.35 |
| LSI seed file alone | 24 / 60 | 0.6001 | 77.35 |
| Jimpa file retrieval | 31 / 60 | 0.4863 | 130.00 |

All four published-method ports returned rankings for all 60 movers. ImpactMiner's co-change branch supplied candidates on 34 cases, and ROSE supplied additions to the seed on 45. Compared with its seed-only control, ROSE lost three leading-group hits. Jimpa produced the lowest group-share error among the published-method ports and was within one leading-group hit of occupancy ridge.

The sensitivity replay removes two C++ style rewrites and one directory reorganization, the same three largest graph diffs identified in the previous benchmark. ROSE's group-count error went from 79.35 to 24.68. Occupancy ridge went from 94.64 to 24.00, and text nearest neighbors from 87.51 to 22.44. On the remaining 57 moving commits, text nearest neighbors also had the highest leading-group score, 33 hits, and the lowest share error, 0.4559. Jimpa scored 31 hits with a share error of 0.4667.

## Reproduce

Use the existing Cataclysm bare repository, frozen SQLite index, and saved alternative-model benchmark. The script runs with scikit-learn, NLTK's Porter stemmer, and the same Tree-sitter C/C++ packages as the native index.

```powershell
$env:PYTHONPATH = '.pilot/native-packages;.'
$env:GIT_NO_LAZY_FETCH = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -u .pilot/cataclysm-500/benchmark_published_impact.py
```

The JSON report beside the pilot script contains the original cases, retrieved paths or methods, inferred seeds, group shares, leading-group hits, and the sensitivity check excluding the three largest graph diffs.
