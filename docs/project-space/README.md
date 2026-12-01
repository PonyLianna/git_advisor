# 3D project space

Open **3D project space** at a selected revision. The map places source modules and Git documents in a common embedding, with edges for module dependencies, containment, and document references. Drag to rotate the map, select a point to inspect its links and source locations, or focus on a repository-relative scope. **Selected neighborhood** zooms into the selected entity and its direct relationships. In large spaces, the overview emphasizes the selected entity and top-level module links. **All entities and links** shows the complete map. Module depth controls where tracked file paths are grouped into modules.

The text encoder uses exact TF–IDF terms from module paths, tracked filenames, parsed symbols, and documentation. The vectors combine those terms with text from linked neighbors and a profile of incoming and outgoing relations. The link evidence comes from the source graph, repository-relative document links, and unambiguous code references found in inline markup. Document text is collected from the selected Git commit. The index stores each distinct document body once and loads older revisions on demand.

Markdown, MDX, reStructuredText, AsciiDoc, plain text, and common extensionless project documents are supported. The index reads up to 32,000 characters per document from text blobs up to 512 KiB. Larger documents still appear with their path and available graph links. A scoped map can include a document outside the scope when it links to a module or source file inside it.

## Compare candidate locations

Enter a proposed change and select **Find candidate modules**. The gold point is the query projection. The ranked modules and supporting documents use cosine similarity in the full embedding, so a point that looks near another point on the screen can have a different rank. The candidates provide evidence for review. **Compare with Git history** carries the leading candidates into the separate placement workflow for checking precedents and project rules.

## Work in a cluster

Select **Group with e-means** to color the map by embedding similarity. Choose a group under **Work in** to restrict the map and candidate search. The group keeps its coordinates in the project's existing PCA projection. **Show linked neighbors** displays direct connections from the inspected item into other groups. Select a linked item on the map or in the inspector to open its group. **Entire space** restores the unfiltered search. Use a path scope or the selected neighborhood to explore known module and dependency boundaries.

Use **Predict group** to estimate which regions a proposed change could affect. The report uses exact structural movement from Git history and projects the leading group into the 3D map. [Group forecast, controls, and repository results](bubble-forecast.md)

Use **Show group motion** to inspect the latest 120 indexed snapshots in a fixed embedding. Pick a group and scrub the commits to compare centroid movement, movement among retained members, and changes in membership. The rotatable trail shows the centroid on three fixed PCA axes. **Save motion JSON** includes the full-space displacement vectors as well as the PCA coordinates. [Measurement and benchmark results](group-motion.md)

The CPU implementation uses the e-means mini-batch optimizer with a fixed seed. It assigns groups by squared Euclidean distance in the full embedding. Group names come from frequent, distinctive terms, and IDs belong to the current revision, scope, and embedding. [e-means paper](https://arxiv.org/abs/2611.09501)

On the connected repository snapshot of 244 modules and 942 documents, a 12-group run put examples and build tools together and found document groups for topics including the GUI runtime. Some groups were dominated by documentation, dependencies, or generated reference material. Of 7,241 indexed dependency and reference links, 3,750 crossed group boundaries, including 12 of 28 module dependency links. Grouping by top-level path kept 4,687 links inside their groups, compared with 3,491 for e-means. These counts exclude directory containment and document ownership links. This supports using clusters to focus browsing and keeping the full graph available for cross-cutting work.

The optimizer benchmark fit clusters to 948 vectors and measured mean squared distance to the nearest centroid on 238 held-out vectors from the same snapshot. Each entry is the median over five shared initializations. Lower is better. This measures embedding compactness and leaves placement accuracy and performance on future revisions unmeasured.

| Groups | e-means, 5 epochs | Lloyd, up to 5 iterations | Lloyd, up to 25 iterations |
| ---: | ---: | ---: | ---: |
| 6 | 0.6378 | 0.6512 | 0.6407 |
| 8 | 0.5997 | 0.6171 | 0.6158 |
| 12 | 0.5772 | 0.5861 | 0.5834 |
| 16 | 0.5660 | 0.5657 | 0.5610 |

At this repository size, the CPU fits took tens of milliseconds for both approaches. Either optimizer is fast enough for interactive use on the saved vectors.

## PC1, PC2, and PC3

Principal component analysis (PCA) finds directions through the full embedding space. **PC1** is the direction along which the displayed entities vary most. **PC2** is perpendicular to PC1 and captures the largest remaining variation. **PC3** repeats the process perpendicular to both. Each point's coordinates say how far its embedding lies along those directions relative to the center of the fitted data.

The variance percentage describes how much of the fitted set's overall spread the displayed axes retain. The timeline view fits axes to commit states. The 3D project view fits axes to modules and documents from one revision. Changing scope can change the axes. A saved space retains its original projection and full vectors.

## Save and reopen

**Save space** downloads a JSON snapshot containing the revision, scope, entities, links with provenance, vocabulary, full vectors, fitted PCA axes, camera view, and any fitted groups and active group selection. It also retains the current query when one is present. The exported data contains derived document terms and vectors. The Git index keeps the cached document bodies locally. **Open saved JSON** supports rotation and placement search without reconnecting to the source repository. To apply assignments from a separate cluster file, open the matching project space, then open its cluster JSON.

```powershell
python -m jepa_git --db .pilot/viewer.sqlite project-space --load-documents --output project-space.json
python -m jepa_git project-fit project-space.json "Add a signup registration form"
python -m jepa_git project-clusters project-space.json --clusters 12 --output project-clusters.json
python -m jepa_git benchmark-clusters project-space.json --clusters 6 8 12 16
```
