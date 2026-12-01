# Step 2 · Git revision collection

`index REPO --ref REF` resolves the ref to a commit and traverses its first-parent history in chronological order. `--start` sets an inclusive boundary and `--limit` selects the newest revisions. Repeated `--path` options scope the graph inputs. Git change records still cover the entire commit.

`REPO` accepts a local working tree, a bare directory, or a Git clone URL. Remote refs are fetched into a temporary bare repository. A revision limit bounds fetch depth while preserving an extra parent for the first indexed transition when available. The SQLite index can be browsed after the fetch directory is released. The browser viewer uses the same connection path as the CLI.

The collector reads commit, tree, and blob objects directly in working or bare repositories. It records the commit SHA, tree SHA, all parents, author and committer timestamps, subject, and an optional action label. Conventional Commit prefixes and selected upstream commit markers supply labels. Change records include Git's rename detection and retain the previous path.

The first indexed revision is marked as a boundary. In a shallow repository the raw commit can name a parent whose object is absent. `parent_available` exposes that condition and the first snapshot is still usable. A merge records both parents and compares file changes to the first parent.

SQLite contains one indexed timeline per database. A completed prefix is reused when the repository, source paths, extractor version, and ordered commit IDs match. Replacements and appends occur inside a transaction. A changed timeline or configuration starts a fresh set of derived records in that database.
