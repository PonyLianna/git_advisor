# Step 3 · Typed architecture graph

`graph SHA` returns JSON with nodes, edges, and diagnostics for one revision. An edge cites a repo-relative path, line, and extraction method. A graph query can use a path or stable node ID as `--scope`. `--hops` expands through dependency edges in either direction.

`view` opens the graph in a browser with a revision timeline, node search, relationship filters, a source inspector, and highlights for the previous-commit delta. File tree mode includes tracked files, symlinks, and submodule entries across languages. The semantic view shows relationships that the language adapters can resolve.

| Layer | Current extraction |
| --- | --- |
| Source tree | Directories, files, supported declarations, and `CONTAINS` edges |
| Local references | Python AST imports and resolvable calls, TypeScript compiler symbol resolution for `.ts` and `.tsx`, and optional Tree-sitter C and C++ syntax |
| HTTP | FastAPI application and router mounts, method decorators, literal `fetch` and Axios requests, and the pilot's generated SDK request format |
| Persistence | SQLModel `table=True`, SQLAlchemy `__tablename__`, and recognized model references in calls and query expressions |

HTTP matching uses the method and mounted path, prefers exact matches, and recognizes equivalent parameter names and trailing slashes. Ambiguous matches and unavailable routes appear in diagnostics. The current adapter assumes a shared API namespace across the indexed frontend and backend. Dynamic clients, environment-specific routing, framework plugins, and multiple database schemas require additional adapters or configuration.

TypeScript symbol resolution uses the indexed files and their relative imports. It has partial coverage when a project relies on build aliases or external type definitions. Python resolution targets statically named imports, declarations, and calls. Treat the resulting paths as evidence about source structure. Runtime dispatch and full data flow need further analysis.

Install C and C++ support with `python -m pip install -r requirements-native.txt` and build an index with the same Python environment. Native evidence includes function and type definitions, literal includes that resolve to indexed paths, and syntactically direct calls with one matching definition in the current file or a directly included header. Kernel macros, compiler configuration, cross-translation-unit search, and overload and indirect dispatch resolution remain coverage limits. `inventory` reports whether the adapter was enabled, eligible files, and partial parses. Other languages still contribute the Git tree and change history. [Tree-sitter Python API](https://tree-sitter.github.io/py-tree-sitter/)
