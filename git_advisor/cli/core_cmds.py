"""Core product CLI commands: index, census, advise, select-tests, optimize-structure, verify-refactor, agent-loop, and graph inspection."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shlex
import sqlite3

from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION, embed, embedding_delta, graph_delta
from git_advisor.core.index import Index
from git_advisor.core.source import cache_documents, index_source, source_path_filters
from git_advisor.research import structure_embedding
from git_advisor.core.index import index_identity
from git_advisor.research.records import learning_module, read_records
from .common import positive, nonnegative, save_embedding_result, save_space, vector

CORE_QUERY_COMMANDS = {"graph", "diff", "embed", "trajectory", "history", "inventory", "advise",
                       "mine-outcomes", "benchmark-outcomes", "optimize-structure", "verify-refactor",
                       "select-tests", "agent-loop", "gate", "report"}


def add_commands(commands, parser):
    index = commands.add_parser("index", help="index a repository without checking out revisions")
    index.add_argument("repo", help="local Git repository path or remote Git URL")
    index.add_argument("--ref", default="HEAD", help="tip of the first-parent timeline")
    boundary = index.add_mutually_exclusive_group()
    boundary.add_argument("--start", help="first indexed commit, inclusive")
    boundary.add_argument("--limit", type=positive, help="maximum number of recent revisions")
    index.add_argument("--path", action="append", default=[], help="include a repo-relative path or directory")
    index.add_argument("--exclude", action="append", default=[],
                       help="exclude path glob (repeatable; merged with .git-advisor.json)")
    index.add_argument("--scip", type=Path, default=None,
                       help="overlay compiler-verified SCIP edges on the tip snapshot")
    index.add_argument("--allow-scip-downgrade", action="store_true",
                       help="allow rebuilding an index that previously had SCIP edges without --scip")
    census_cmd = commands.add_parser("census", help="classify repository files and recommend corpus excludes")
    census_cmd.add_argument("repo", help="local Git repository path or remote Git URL")
    census_cmd.add_argument("--ref", default="HEAD", help="revision to census (default HEAD)")
    census_cmd.add_argument("--write-config", action="store_true",
                            help="write recommended excludes to .git-advisor.json in the local repository")

    commands.add_parser("history", help="list indexed commits and file changes")
    inventory = commands.add_parser("inventory", help="summarize files, graph coverage and action labels")
    inventory.add_argument("revision", nargs="?")

    advise_cmd = commands.add_parser("advise", help="forecast affected files, blast radius, and problem risk from natural-language intent")
    advise_cmd.add_argument("intent", help="natural-language description of the planned change or issue")
    advise_cmd.add_argument("--revision", help="base commit SHA or prefix (defaults to the indexed tip)")
    advise_cmd.add_argument("--scope", default=".", help="repository-relative file or directory scope")
    advise_cmd.add_argument("--top", type=positive, default=5, help="number of top candidate files to return (1-20)")
    advise_cmd.add_argument("--horizon", type=positive, default=10, help="lookahead commits used for causal problem mining")
    advise_cmd.add_argument("--anchor", action="append", default=[], help="optional known anchor file path (may be repeated)")
    advise_cmd.add_argument("--no-train", action="store_true", help="skip fitting the local logistic reranker and use default prior weights")
    advise_cmd.add_argument("--llm-context", action="store_true", help="output a compact, token-efficient LLM context payload")
    advise_cmd.add_argument("--ollama-model", help="optional local Ollama model to draft structured candidate plans for cycle/reuse checks")
    advise_cmd.add_argument("--ollama-port", type=positive, default=11434, help="local Ollama port")
    advise_cmd.add_argument("--ollama-timeout", type=positive, default=120, help="local Ollama request timeout in seconds")
    advise_cmd.add_argument("--output", type=Path, help="save the signed advisory packet JSON to a new file")

    outcomes_cmd = commands.add_parser("mine-outcomes", help="mine causal revert, follow-up fix, and call-cycle labels from Git history")
    outcomes_cmd.add_argument("--scope", default=".", help="repository-relative scope")
    outcomes_cmd.add_argument("--through", help="last indexed revision to include")
    outcomes_cmd.add_argument("--horizon", type=positive, default=10, help="lookahead commits for revert and follow-up fix detection")
    outcomes_cmd.add_argument("--cache", action="store_true", help="persist mined outcomes into the additive git_advisor_outcomes SQLite table")
    outcomes_cmd.add_argument("--output", type=Path, help="save the full mined outcomes report as JSON")

    bench_outcomes = commands.add_parser("benchmark-outcomes", help="evaluate causal problem-risk prediction chronologically on mature commits")
    bench_outcomes.add_argument("--scope", default=".", help="repository-relative scope")
    bench_outcomes.add_argument("--through", help="last indexed revision to include")
    bench_outcomes.add_argument("--horizon", type=positive, default=10, help="lookahead commits for problem labeling")
    bench_outcomes.add_argument("--train-fraction", type=float, default=0.6, help="chronological fraction used for training")
    bench_outcomes.add_argument("--max-cases", type=positive, default=200, help="maximum recent mature commits to evaluate")
    bench_outcomes.add_argument("--output", type=Path, help="save the benchmark report as JSON")

    opt_struct = commands.add_parser("optimize-structure", help="detect duplicates, dead code, misplaced files, and cycles, and predict the best refactoring outcome")
    opt_struct.add_argument("--revision", help="base commit SHA or prefix (defaults to the indexed tip)")
    opt_struct.add_argument("--scope", default=".", help="repository-relative scope")
    opt_struct.add_argument("--horizon", type=positive, default=10, help="lookahead commits used for causal risk estimation")
    opt_struct.add_argument("--limit", type=positive, default=10, help="maximum ranked refactoring candidates to return")
    opt_struct.add_argument("--llm-context", action="store_true", help="output a compact, token-efficient LLM refactoring plan")
    opt_struct.add_argument("--output", type=Path, help="save the signed optimization report as JSON")

    verify_cmd = commands.add_parser("verify-refactor", help="verify a refactoring candidate in a clean isolated checkout against tests and live graph deltas")
    verify_cmd.add_argument("--revision", help="base commit SHA or prefix (defaults to the indexed tip)")
    verify_cmd.add_argument("--scope", default=".", help="repository-relative scope")
    verify_cmd.add_argument("--candidate", help="candidate ID from optimize-structure (e.g. dead-1, move-1, dedup-1)")
    verify_cmd.add_argument("--edits", type=Path, help="JSON file with structured edits list (or {\"edits\": [...]})")
    verify_cmd.add_argument("--intent", help="short description of the refactoring being verified")
    verify_cmd.add_argument("--test-cmd", help="test command to execute inside the isolated worktree (parsed with shlex, shell=False)")
    verify_cmd.add_argument("--no-auto-tests", action="store_true", help="disable automatic targeted test selection when --test-cmd is omitted")
    verify_cmd.add_argument("--max-tests", type=positive, default=5, help="maximum auto-selected test files when --test-cmd is omitted")
    verify_cmd.add_argument("--timeout", type=positive, default=120, help="test command timeout in seconds")
    verify_cmd.add_argument("--repo", type=Path, help="optional explicit path to the local Git repository")
    verify_cmd.add_argument("--extra-pythonpath", action="append", default=[], help="extra PYTHONPATH entry for isolated test runs (repeatable)")
    verify_cmd.add_argument("--record", action="store_true", help="persist the verified outcome into the additive git_advisor_verifications SQLite table")
    verify_cmd.add_argument("--output", type=Path, help="save the signed verification report as JSON")
    verify_cmd.add_argument("--strict-api", action="store_true", help="reject refactorings that break public API symbols, routes, models, or signatures")

    gate_cmd = commands.add_parser("gate", help="fast deterministic pre-commit gate (PASS | WARN | BLOCK) without running tests")
    gate_cmd.add_argument("files", nargs="*", help="changed files to check (default: Git working-tree diff)")
    gate_cmd.add_argument("--staged", action="store_true", help="inspect staged changes (git diff --cached)")
    gate_cmd.add_argument("--scope", default=".", help="repository-relative scope")
    gate_cmd.add_argument("--revision", help="base commit SHA or prefix (defaults to indexed tip)")
    gate_cmd.add_argument("--threshold", type=nonnegative, default=10, help="blast-radius affected-file threshold for WARN (default 10)")
    gate_cmd.add_argument("--risk", choices=("low", "medium", "high"), help="optional explicit risk override for deterministic WARN")
    gate_cmd.add_argument("--strict-api", action="store_true", help="escalate public API breakage to BLOCK")
    gate_cmd.add_argument("--repo", type=Path, help="optional explicit path to the local Git repository")

    report_cmd = commands.add_parser("report", help="render a Markdown architecture report (GRAPH_REPORT) with edge sources and topology signals")
    report_cmd.add_argument("--scope", default=".", help="repository-relative scope")
    report_cmd.add_argument("--revision", help="base commit SHA or prefix (defaults to indexed tip)")
    report_cmd.add_argument("--limit", type=nonnegative, default=20, help="max items per section (default 20)")
    report_cmd.add_argument("--output", type=Path, help="write the Markdown report to this path (e.g. GRAPH_REPORT.md)")

    sel_cmd = commands.add_parser("select-tests", help="rank minimal regression test files for touched source files, symbols, or a candidate ID")
    sel_cmd.add_argument("--file", action="append", default=[], help="touched source file path (may be repeated)")
    sel_cmd.add_argument("--symbol", action="append", default=[], help="touched symbol name (may be repeated)")
    sel_cmd.add_argument("--candidate", help="candidate ID from optimize-structure (e.g. dead-1, dedup-2)")
    sel_cmd.add_argument("--intent", default="", help="optional change description")
    sel_cmd.add_argument("--revision", help="base commit SHA or prefix (defaults to the indexed tip)")
    sel_cmd.add_argument("--scope", default=".", help="repository-relative scope")
    sel_cmd.add_argument("--limit", type=positive, default=5, help="maximum test files to return")
    sel_cmd.add_argument("--output", type=Path, help="save the signed test-selection report as JSON")

    loop_cmd = commands.add_parser("agent-loop", help="run a bounded Propose -> Verify -> Refine loop and emit only CERTIFIED_SAFE edits")
    loop_cmd.add_argument("--revision", help="base commit SHA or prefix (defaults to the indexed tip)")
    loop_cmd.add_argument("--scope", default=".", help="repository-relative scope")
    loop_cmd.add_argument("--candidate", help="candidate ID from optimize-structure (defaults to top unverified Pareto candidate)")
    loop_cmd.add_argument("--ollama-model", help="optional local Ollama model name for iterative edit drafting")
    loop_cmd.add_argument("--ollama-port", type=positive, default=11434, help="local Ollama port")
    loop_cmd.add_argument("--ollama-timeout", type=positive, default=120, help="local Ollama request timeout in seconds")
    loop_cmd.add_argument("--max-attempts", type=positive, default=3, help="maximum propose-verify attempts (1-10)")
    loop_cmd.add_argument("--test-cmd", help="optional explicit test command (omit for automatic targeted test selection)")
    loop_cmd.add_argument("--no-auto-tests", action="store_true", help="disable automatic targeted test selection")
    loop_cmd.add_argument("--max-tests", type=positive, default=5, help="maximum auto-selected test files")
    loop_cmd.add_argument("--timeout", type=positive, default=120, help="test command timeout in seconds")
    loop_cmd.add_argument("--repo", type=Path, help="optional explicit path to the local Git repository")
    loop_cmd.add_argument("--extra-pythonpath", action="append", default=[], help="extra PYTHONPATH entry for isolated tests (repeatable)")
    loop_cmd.add_argument("--record", action="store_true", help="persist final verification into git_advisor_verifications SQLite table")
    loop_cmd.add_argument("--output", type=Path, help="save the signed loop report as JSON")

    for command, help_text in (
        ("graph", "show the evidence-backed architecture at a revision"),
        ("diff", "compare two indexed architecture graphs"),
        ("embed", "encode an indexed architecture graph"),
        ("trajectory", "show vectors and their changes across the indexed timeline"),
    ):
        query = commands.add_parser(command, help=help_text)
        if command in {"graph", "embed"}:
            query.add_argument("revision", nargs="?")
        elif command == "diff":
            query.add_argument("before")
            query.add_argument("after")
            query.add_argument("--against", nargs=2, metavar=("BEFORE", "AFTER"), help="compare the directions of two movements")
        if command != "graph":
            query.add_argument("--structure", action="store_true", help="include exact sparse graph coordinates")
            query.add_argument("--output", type=Path, help="save this embedding or movement as JSON")
        query.add_argument("--scope", help="repo-relative path or stable graph node ID")
        query.add_argument("--hops", type=nonnegative, default=0, help="expand scope through dependency edges")



def query_index(index: Index, args: argparse.Namespace):
    if args.command == "gate":
        from git_advisor.advisor.gate import gate

        return gate(index, staged=args.staged, files=tuple(args.files), revision=args.revision,
                    scope=args.scope, blast_radius_threshold=args.threshold, risk=args.risk,
                    strict_api=args.strict_api, repo_path_override=args.repo)
    if args.command == "report":
        from git_advisor.advisor.audit.topology import build_graph_report

        report = build_graph_report(index, revision=args.revision, scope=args.scope, limit=args.limit)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report["markdown"], encoding="utf-8")
            return {"schema": report["schema"], "base_sha": report["base_sha"], "scope": report["scope"],
                    "nodes": report["nodes"], "edges": report["edges"], "edge_sources": report["edge_sources"],
                    "god_nodes": len(report["god_nodes"]),
                    "surprising_connections": len(report["surprising_connections"]),
                    "file": str(args.output.resolve())}
        return report
    if args.command == "advise":
        learning_module()
        from git_advisor.advisor import advise, pack_llm_context
        from git_advisor.research.prospective import write_record

        result = advise(
            index,
            args.intent,
            revision=args.revision,
            scope=args.scope,
            top_k=args.top,
            horizon=args.horizon,
            anchors=tuple(args.anchor),
            train_ranker=not args.no_train,
            include_llm_context=args.llm_context,
            ollama_model=args.ollama_model,
            ollama_port=args.ollama_port,
            ollama_timeout=args.ollama_timeout,
        )
        if args.llm_context and args.output is None:
            return result["llm_context"]
        if args.output is not None:
            saved = write_record(args.output, result)
            return saved | {
                "schema": result["schema"],
                "base_sha": result["base_sha"],
                "packet_sha256": result["packet_sha256"],
                "confidence_gate": result["confidence_gate"],
                "problem_risk_level": result["problem_risk"]["level"],
                "top_files": [row["path"] for row in result["impact"]["files"]],
            }
        return result
    if args.command == "mine-outcomes":
        from git_advisor.outcomes import mine
        from git_advisor.research.prospective import write_record

        result = mine(index, args.scope, args.through, horizon=args.horizon)
        if args.output is not None:
            return write_record(args.output, result) | {"schema": result["schema"], "summary": result["summary"]}
        return result
    if args.command == "benchmark-outcomes":
        learning_module()
        from git_advisor.research.prospective import write_record
        from git_advisor.risk_model import benchmark_outcomes

        result = benchmark_outcomes(
            index, args.scope, through=args.through, horizon=args.horizon,
            train_fraction=args.train_fraction, max_cases=args.max_cases,
        )
        if args.output is not None:
            return write_record(args.output, result) | {"schema": result["schema"], "methods": result["methods"]}
        return result
    if args.command == "optimize-structure":
        learning_module()
        from git_advisor.advisor import optimize_structure
        from git_advisor.research.prospective import write_record

        result = optimize_structure(
            index, revision=args.revision, scope=args.scope, horizon=args.horizon,
            limit=args.limit, include_llm_context=args.llm_context,
        )
        if args.llm_context and args.output is None:
            return result["llm_context"]
        if args.output is not None:
            return write_record(args.output, result) | {"schema": result["schema"], "summary": result["summary"]}
        return result
    if args.command == "verify-refactor":
        import os
        import shlex
        from git_advisor.advisor import verify_refactor
        from git_advisor.research.prospective import write_record

        edits = None
        if args.edits is not None:
            raw_edits = json.loads(args.edits.read_text(encoding="utf-8-sig"))
            edits = raw_edits["edits"] if isinstance(raw_edits, dict) and "edits" in raw_edits else raw_edits
        test_cmd = (
            [tok.strip('"').strip("'") for tok in shlex.split(args.test_cmd, posix=(os.name != "nt"))]
            if args.test_cmd else None
        )
        result = verify_refactor(
            index,
            revision=args.revision,
            scope=args.scope,
            candidate_id=args.candidate,
            edits=edits,
            intent=args.intent,
            test_cmd=test_cmd,
            auto_select_tests=not args.no_auto_tests,
            max_selected_tests=args.max_tests,
            timeout=args.timeout,
            repo_path_override=args.repo,
            extra_pythonpath=tuple(args.extra_pythonpath),
            record_db=None,
            strict_api=getattr(args, "strict_api", False),
        )
        return result
    if args.command == "select-tests":
        from git_advisor.advisor import select_tests
        from git_advisor.research.prospective import write_record

        result = select_tests(
            index,
            touched_files=tuple(args.file),
            touched_symbols=tuple(args.symbol),
            intent=args.intent,
            revision=args.revision,
            scope=args.scope,
            candidate_id=args.candidate,
            limit=args.limit,
        )
        if args.output is not None:
            return write_record(args.output, result) | {
                "schema": result["schema"],
                "selected_count": result["selected_count"],
                "suite_reduction_pct": result["suite_reduction_pct"],
                "recommended_command": result["recommended_command"],
            }
        return result
    if args.command == "agent-loop":
        import os
        import shlex
        from git_advisor.advisor import run_agent_loop

        test_cmd = (
            [tok.strip('"').strip("'") for tok in shlex.split(args.test_cmd, posix=(os.name != "nt"))]
            if args.test_cmd else None
        )
        return run_agent_loop(
            index,
            revision=args.revision,
            scope=args.scope,
            candidate_id=args.candidate,
            ollama_model=args.ollama_model,
            ollama_port=args.ollama_port,
            ollama_timeout=args.ollama_timeout,
            max_attempts=args.max_attempts,
            test_cmd=test_cmd,
            auto_select_tests=not args.no_auto_tests,
            max_selected_tests=args.max_tests,
            timeout=args.timeout,
            repo_path_override=args.repo,
            extra_pythonpath=tuple(args.extra_pythonpath),
            record_db=None,
        )

    scope = args.scope.replace("\\", "/") if args.scope else None
    hops = args.hops
    if args.command == "graph":
        row = index.find(args.revision)
        return {"revision": row["sha"], "scope": scope} | index.graph(row, scope, hops).as_record()

    if args.command == "diff":
        before, after = index.find(args.before), index.find(args.after)
        prior_graph, next_graph = index.graph(before, scope, hops), index.graph(after, scope, hops)
        prior_vector = embed(prior_graph) if scope else json.loads(before["vector"])
        next_vector = embed(next_graph) if scope else json.loads(after["vector"])
        delta, distance = embedding_delta(next_vector, prior_vector)
        result = {"before": before["sha"], "after": after["sha"], "scope": scope,
                  "encoder": ENCODER_VERSION, "delta_vector": delta, "delta_l2": distance} | graph_delta(prior_graph, next_graph)
        if args.structure:
            exact = structure_embedding.displacement(structure_embedding.coordinates(prior_graph),
                                                     structure_embedding.coordinates(next_graph))
            result["structure"] = {"encoder": structure_embedding.VERSION, "index": index_identity(index),
                                   **structure_embedding.movement(exact)}
        if args.against:
            earlier, later = (index.find(revision) for revision in args.against)
            reference, _ = embedding_delta(vector(index, later, scope, hops), vector(index, earlier, scope, hops))
            comparison = {"before": earlier["sha"], "after": later["sha"],
                          "motifs": structure_embedding.orientation(dict(enumerate(delta)), dict(enumerate(reference)))}
            if args.structure:
                reference_exact = structure_embedding.displacement(
                    structure_embedding.coordinates(index.graph(earlier, scope, hops)),
                    structure_embedding.coordinates(index.graph(later, scope, hops)))
                comparison["structure"] = structure_embedding.orientation(exact, reference_exact)
            result["comparison"] = comparison
        return save_embedding_result(args, result)

    metadata = {"encoder": ENCODER_VERSION, "dimensions": DIMENSIONS, "scope": scope, "hops": hops}
    if args.command == "embed":
        row = index.find(args.revision)
        result = metadata | {"revision": row["sha"], "vector": vector(index, row, scope, hops)}
        if args.structure:
            state = structure_embedding.coordinates(index.graph(row, scope, hops))
            result["structure"] = {"encoder": structure_embedding.VERSION, "index": index_identity(index),
                                   "coordinates": sorted(state)}
        return save_embedding_result(args, result)

    snapshots = []
    prior_graph = None
    prior_vector = None
    prior_structure = None
    for row in index.rows():
        graph = index.graph(row, scope, hops)
        current = embed(graph) if scope else json.loads(row["vector"])
        item = json.loads(row["commit_record"]) | {"vector": current, "delta_vector": None,
                                                   "delta_l2": None, "structural_changes": None}
        if prior_graph is not None:
            difference, distance = embedding_delta(current, prior_vector)
            changes = graph_delta(prior_graph, graph)
            item.update(delta_vector=difference, delta_l2=distance,
                        structural_changes={kind: len(records) for kind, records in changes.items()})
        if args.structure:
            structure = structure_embedding.coordinates(graph)
            if prior_structure is None:
                metadata["structure"] = {"encoder": structure_embedding.VERSION, "index": index_identity(index),
                                         "initial": sorted(structure)}
                item["structure_movement"] = None
            else:
                item["structure_movement"] = structure_embedding.movement(structure_embedding.displacement(prior_structure, structure))
            prior_structure = structure
        snapshots.append(item)
        prior_graph, prior_vector = graph, current
    return save_embedding_result(args, metadata | {"snapshots": snapshots})



def run_top_level(args: argparse.Namespace):
    if args.command == "index":
        return index_source(args.db, args.repo, args.ref, args.start, args.limit,
                            source_path_filters(args.path), excludes=tuple(args.exclude),
                            scip=args.scip, allow_scip_downgrade=args.allow_scip_downgrade)
    if args.command == "census":
        from git_advisor.core.census import census, write_config
        from git_advisor.core.source import file_uri_path, open_source

        with open_source(args.repo, args.ref, 1) as (repo, target, _, _):
            result = census(repo, target)
        if args.write_config:
            local = file_uri_path(args.repo) or args.repo
            root = Path(local).expanduser()
            if not root.is_dir():
                raise ValueError("census --write-config requires a local repository path.")
            result["config_file"] = str(write_config(root, result["recommended_excludes"]).resolve())
        return result
    if args.command == "mine-outcomes" and args.cache:
        from git_advisor.advisor.outcomes import cache_outcomes
        from git_advisor.research.prospective import write_record

        result = cache_outcomes(args.db, args.scope, args.through, horizon=args.horizon)
        if args.output is not None:
            return write_record(args.output, result) | {"schema": result["schema"], "summary": result["summary"]}
        return {"schema": result["schema"], "cached": True, "summary": result["summary"]}
    return None


def finalize(args: argparse.Namespace, result):
    if args.command == "verify-refactor":
        from git_advisor.advisor import record_verification
        from git_advisor.research.prospective import write_record

        if args.record:
            result["verification_id"] = record_verification(args.db, result)
        if args.output is not None:
            result = write_record(args.output, result) | {
                "schema": result["schema"], "verdict": result["verdict"],
                "certified": result["certified"], "reason": result["reason"],
            }
    elif args.command == "agent-loop":
        from git_advisor.advisor import record_verification
        from git_advisor.research.prospective import write_record

        if args.record and result.get("final_verification") is not None:
            result["final_verification"]["verification_id"] = record_verification(
                args.db, result["final_verification"]
            )
        if args.output is not None:
            result = write_record(args.output, result) | {
                "schema": result["schema"], "status": result["status"], "certified": result["certified"],
                "attempts_used": result["attempts_used"], "final_verdict": result["final_verdict"],
            }
    return result
