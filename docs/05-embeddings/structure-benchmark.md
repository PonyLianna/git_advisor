# Structural movement benchmark

The benchmark compares `typed-motifs-v1` and `exact-structure-v1` on the same extracted nodes and edges in consecutive first-parent snapshots. The first snapshot establishes the baseline. Each subsequent commit contributes one signed movement. The benchmark counts nonzero movements and compares direction signatures on commits where both encoders moved. Two movements share a signature when they point in the same direction after removing any positive integer scale factor. A reversal has the opposite signature.

The rollback replay scores every contiguous range of one to four commits in the 50 commits before the rollback. For each range, it sums the signed movements and ranks positive inverse cosine against the observed rollback movement. The Git-only comparison uses Jaccard similarity over scoped changed-file paths. The report records ties and undefined scores. Git revert references and reviewed rollback ranges supply the target after ranking. Reviewed fixes are measured against their pre-incident state without ranking them as reversals.

## Observed graph movement

| Repository scope | Transitions | Typed motifs | Exact coordinates | Exact only | Scoped file edits with zero graph movement |
| --- | ---: | ---: | ---: | ---: | ---: |
| FastAPI Template app source | 519 | 35 | 38 | 3 | 55 |
| FOnline client, common, server | 119 | 42 | 44 | 2 | 40 |
| Linux LED drivers | 43 | 14 | 20 | 6 | 18 |
| Linux KUnit tooling | 43 | 4 | 5 | 1 | 2 |
| Linux USB-C UCSI drivers | 49 | 3 | 3 | 0 | 3 |
| **Total** | **773** | **98** | **110** | **12** | **118** |

Exact coordinates increased the number of visible graph movements by 12.2% over the motif count. Among the same 98 transitions where both encoders moved, 18 motif movements shared their signed direction with another movement in the same scope. Every corresponding exact movement had a distinct signed direction within its scope.

The FastAPI test reorganization changed 106 exact graph coordinates at zero motif distance. The FOnline commit that made map coordinate width and size limits configurable changed 16 exact coordinates at zero motif distance. These movements are changes to the extracted graph, which has partial coverage of the source and its behavior. [FastAPI test refactor](https://github.com/fastapi/full-stack-fastapi-template/commit/ed9958bc) · [FOnline map configuration](https://github.com/cvet/fonline/commit/27553fd7)

## Recorded outcomes

- FOnline `0bd0702` reversed all 106 exact coordinate changes from the range `82ac7d5..72c1be9`. Its angle to the original movement was 180° and its distance from the pre-integration graph fell from 10.30 to zero. The `Source` Git tree also matched its pre-integration ID. The correct range was the unique first result from both embeddings among 194 candidate ranges. Changed-file overlap tied three ranges for first. The commit describes a rollback after the integration bypassed review. [FOnline rollback](https://github.com/cvet/fonline/commit/0bd0702354f6d8197cf72d1e9235cc0b2bcddb07)
- FastAPI `12202b6` reversed a sidebar label change and screenshot edits. Both graph embeddings stayed fixed, and changed-file overlap tied four candidate ranges. The lint configuration revert `fd9e8e0` was outside the indexed app paths, so all three methods lacked a signal. [Dashboard revert](https://github.com/fastapi/full-stack-fastapi-template/commit/12202b6f) · [Configuration revert](https://github.com/fastapi/full-stack-fastapi-template/commit/fd9e8e08)
- Both reviewed LED follow-up fixes had zero graph movement. Their Git messages identify the earlier hardware-blinking commit. The graph distance to the pre-incident state stayed unchanged through those steps. [First LED fix](https://github.com/torvalds/linux/commit/3268b9e9) · [Second LED fix](https://github.com/torvalds/linux/commit/865d81a9)
- Linux UCSI `0dc580d4` reversed 24 exact coordinates at 180° and restored the pre-change UCSI Git tree. With four-commit windows, both embeddings tied the documented origin with nine other ranges that had the same net movement. Changed-file overlap tied 19 ranges. A single-commit search put the origin first in both embeddings and tied two candidates by file overlap. UCSI `df3e3169` edited a function body and registered zero movement in both embeddings. [Graph-visible UCSI revert](https://github.com/torvalds/linux/commit/0dc580d4a6518b539cbb2877dd9b283df14aac6f) · [UCSI function-body revert](https://github.com/torvalds/linux/commit/df3e3169303f7084db3990c999701934af0c04c0)

Both embeddings found the two graph-visible reverts among five documented reverts. The UCSI window was selected to include known reverts, so these outcomes are examples of when the signal is available. Estimating how well JEPA predicts risky changes before merge requires a separate temporal benchmark with labeled outcomes.

## Reproduce

Install the project's C and C++ parser dependencies before building the native histories. Use the same bounds and paths when reproducing the saved indexes. Each row is one first-parent window.

| Index in `.pilot` | First | Tip | Indexed snapshots | Paths |
| --- | --- | --- | ---: | --- |
| `fastapi-scale.sqlite` | `4b80bdfd` | `af086764` | 520 | `backend/app`, `frontend/src` |
| `fonline-scale.sqlite` | `b4970703` | `26245dff` | 120 | `Source/Client`, `Source/Common`, `Source/Server` |
| `linux-led-review.sqlite` | `cbb4c6d9` | `05b4738b` | 44 | `drivers/leds`, `include/linux/leds.h` |
| `linux-kunit-review.sqlite` | `d26143bb` | `db0c35ca` | 44 | `tools/testing/kunit` |
| `linux-ucsi-structure.sqlite` | `31ca9ff6` | `22201800` | 50 | `drivers/usb/typec/ucsi` |

```powershell
python -m jepa_git --db .pilot/fastapi-scale.sqlite benchmark-structure --cases fixtures/anomaly-cases/fastapi.json --output .pilot/structure-benchmark-fastapi.json
python -m jepa_git --db .pilot/fonline-scale.sqlite benchmark-structure --cases fixtures/anomaly-cases/fonline.json --output .pilot/structure-benchmark-fonline.json
python -m jepa_git --db .pilot/linux-led-review.sqlite benchmark-structure --scope drivers/leds --cases fixtures/anomaly-cases/linux-leds.json --output .pilot/structure-benchmark-leds.json
python -m jepa_git --db .pilot/linux-kunit-review.sqlite benchmark-structure --scope tools/testing/kunit --output .pilot/structure-benchmark-kunit.json
python -m jepa_git --db .pilot/linux-ucsi-structure.sqlite benchmark-structure --scope drivers/usb/typec/ucsi --output .pilot/structure-benchmark-ucsi.json
python -m jepa_git --db .pilot/linux-ucsi-structure.sqlite benchmark-structure --scope drivers/usb/typec/ucsi --max-range 1 --output .pilot/structure-benchmark-ucsi-single.json
```

Only Git revert references whose source and revert are both in the indexed timeline are scored automatically. A reviewed case can supply a range when Git metadata specifies a multi-commit rollback.
