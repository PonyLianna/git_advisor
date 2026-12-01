import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import NamedTemporaryFile

from .graph import DIMENSIONS, ENCODER_VERSION, embed, embedding_delta, graph_delta
from .index import Index
from .jepa_data import index_identity, learning_module, model_path, read_records
from .placement import Proposal, evaluate
from .source import cache_documents, index_source, source_path_filters
from . import structure_embedding


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m git_advisor", description="Inspect Git architecture and its history.")
    parser.add_argument("--db", type=Path, default=Path(".jepa.sqlite"), help="local SQLite index")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="index a repository without checking out revisions")
    index.add_argument("repo", help="local Git repository path or remote Git URL")
    index.add_argument("--ref", default="HEAD", help="tip of the first-parent timeline")
    boundary = index.add_mutually_exclusive_group()
    boundary.add_argument("--start", help="first indexed commit, inclusive")
    boundary.add_argument("--limit", type=positive, help="maximum number of recent revisions")
    index.add_argument("--path", action="append", default=[], help="include a repo-relative path or directory")

    view = commands.add_parser("view", help="open the interactive repository graph in your browser")
    view.add_argument("--port", type=nonnegative, default=0, help="localhost port (defaults to a free port)")
    view.add_argument("--no-open", action="store_true", help="print the address without opening a browser")
    view.add_argument("--forecast-only", action="store_true", help="serve only the read-only forecast API")
    view.add_argument("--reuse-checks", type=Path, help="load verified reuse examples from a benchmark report")

    commands.add_parser("history", help="list indexed commits and file changes")
    inventory = commands.add_parser("inventory", help="summarize files, graph coverage and action labels")
    inventory.add_argument("revision", nargs="?")

    placement = commands.add_parser("placement", help="compare proposed feature locations using Git history")
    placement.add_argument("proposal", type=Path, help="JSON proposal with at least two candidate locations")
    placement.add_argument("--revision", help="base commit SHA or prefix (defaults to the indexed tip)")

    train = commands.add_parser("train-jepa", help="train a frozen-encoder predictor and evaluate a chronological holdout")
    train.add_argument("--through", help="last indexed revision to include")
    train.add_argument("--scope", default=".", help="shared repository-relative scope for every transition")
    train.add_argument("--plans", type=Path, help="JSON array of supplied historical actions")
    train.add_argument("--plan-eval", type=Path, help="JSON array of labeled holdout plan alternatives")
    train.add_argument("--holdout", type=float, default=.25, help="fraction of latest transitions to hold out")
    train.add_argument("--penalty", type=float, default=1.0, help="ridge regularization penalty")
    train.add_argument("--model", type=Path, help="write the trained model here (default beside the index)")

    benchmark = commands.add_parser("benchmark-jepa", help="run an expanding-window benchmark with chronological holdouts")
    benchmark.add_argument("--scope", default=".", help="shared repository-relative scope for every transition")
    benchmark.add_argument("--through", help="last indexed revision to include")
    benchmark.add_argument("--plans", type=Path, help="JSON array of supplied historical actions")
    benchmark.add_argument("--folds", type=positive, default=3, help="number of consecutive holdout blocks")
    benchmark.add_argument("--initial", type=float, default=.4, help="fraction reserved for the first fit")
    benchmark.add_argument("--penalty", type=float, default=1.0, help="ridge regularization penalty")

    feature_benchmark = commands.add_parser("benchmark-plans", help="replay pinned real feature plans against placement and forecast controls")
    feature_benchmark.add_argument("cases", type=Path, help="JSON with base, observed revision and labeled alternatives")
    feature_benchmark.add_argument("--plans", type=Path, help="JSON with earlier structured actions")
    feature_benchmark.add_argument("--scope", default=".", help="repository-relative predictor scope")
    feature_benchmark.add_argument("--penalty", type=float, default=1.0, help="ridge regularization penalty")
    feature_benchmark.add_argument("--output", type=Path, help="save the per-case benchmark report as JSON")

    capture = commands.add_parser("prospective-capture", help="freeze a forecast from a request at the indexed tip")
    capture.add_argument("request", type=Path, help="timestamped issue or plan JSON with the full base SHA")
    capture.add_argument("--scope", default=".", help="repository-relative scope for graph scoring")
    capture.add_argument("--depth", type=positive, default=3, help="directory depth for impact groups")
    capture.add_argument("--clusters", type=positive, help="number of e-means groups")
    capture.add_argument("--output", type=Path, required=True, help="new forecast JSON file")

    score = commands.add_parser("prospective-score", help="score saved forecasts against later indexed outcomes")
    score.add_argument("outcomes", type=Path, help="JSON array linking forecast checksums to observed revisions")
    score.add_argument("--output", type=Path, required=True, help="new benchmark report JSON file")

    decide = commands.add_parser("prospective-decide", help="freeze choices among same-base candidate forecasts")
    decide.add_argument("manifest", type=Path, help="task, common validation suite checksum and forecast references")
    decide.add_argument("--output", type=Path, required=True, help="new decision JSON file")

    compare = commands.add_parser("prospective-compare", help="compare frozen choices against validated alternatives")
    compare.add_argument("manifest", type=Path, help="decision reference and scored outcomes with validation evidence")
    compare.add_argument("--output", type=Path, required=True, help="new paired comparison JSON file")

    from .llm_review import DEFAULT_IMPACT_BUDGET, PROFILES
    from .local_model import DEFAULT_PORT

    review = commands.add_parser("llm-review", help="export and validate a cited LLM plan review")
    review_commands = review.add_subparsers(dest="review_command", required=True)
    draft = review_commands.add_parser("draft", help="draft implementation alternatives with a local Ollama model")
    draft.add_argument("task", type=Path, help="pinned task JSON with acceptance checks and anchor paths")
    draft.add_argument("--ollama-model", required=True, help="installed local model name")
    draft.add_argument("--ollama-port", type=positive, default=DEFAULT_PORT)
    draft.add_argument("--timeout", type=positive, default=120)
    draft.add_argument("--output", type=Path, required=True, help="new planner request JSON file")
    export = review_commands.add_parser("export", help="write a compact evidence context for an LLM")
    origin = export.add_mutually_exclusive_group(required=True)
    origin.add_argument("--packet-id", help="existing viewer planning packet ID")
    origin.add_argument("--request", type=Path, help="planning request with alternatives on a pinned base")
    export.add_argument("--reuse-checks", type=Path, help="verified reuse examples for a new request")
    export.add_argument("--profile", choices=PROFILES, default="graph-and-forecast")
    export.add_argument("--impact-budget", type=int, choices=range(DEFAULT_IMPACT_BUDGET + 1),
                        default=DEFAULT_IMPACT_BUDGET, help="maximum dependency paths per alternative (default: %(default)s)")
    export.add_argument("--output", type=Path, required=True, help="new context JSON file")
    validate = review_commands.add_parser("validate", help="check a model response against the original packet")
    validate.add_argument("context", type=Path)
    validate.add_argument("response", type=Path)
    validate.add_argument("--output", type=Path, required=True, help="new validated review JSON file")
    run = review_commands.add_parser("run", help="invoke a model adapter and validate its response")
    run.add_argument("--output", type=Path, required=True, help="new validated review JSON file")
    run.add_argument("--timeout", type=positive, default=120, help="model adapter time limit in seconds")
    run.add_argument("--ollama-model", help="use the named locally installed Ollama model")
    run.add_argument("--ollama-port", type=positive, default=DEFAULT_PORT)
    run.add_argument("context", type=Path)
    run.add_argument("model_command", nargs=argparse.REMAINDER, help="adapter command and arguments after --")
    record = review_commands.add_parser("record", help="freeze a cited review, human choice, and acceptance suite")
    record.add_argument("context", type=Path)
    record.add_argument("review", type=Path)
    record.add_argument("--checks", type=Path, required=True, help="developer-authored named commands for the task's acceptance checks")
    choice = record.add_mutually_exclusive_group(required=True)
    choice.add_argument("--choice", help="choose an alternative by ID")
    choice.add_argument("--defer", action="store_true", help="record a decision to defer")
    record.add_argument("--rationale", required=True)
    record.add_argument("--author", default="developer")
    record.add_argument("--next-check", action="append", help="human follow-up check, repeatable")
    record.add_argument("--output", type=Path, required=True, help="new portable decision JSON file")
    outcome = review_commands.add_parser("outcome", help="run frozen checks and score an indexed implementation")
    outcome.add_argument("decision", type=Path)
    outcome.add_argument("--revision", required=True, help="full indexed implementation commit SHA")
    outcome.add_argument("--checkout", type=Path, required=True, help="clean worktree where the frozen commands will run")
    outcome.add_argument("--timeout", type=positive, default=120, help="time limit per acceptance check in seconds")
    outcome.add_argument("--output", type=Path, required=True, help="new portable outcome JSON file")
    replay = review_commands.add_parser("replay", help="verify a portable review or scored outcome")
    replay.add_argument("artifact", type=Path)
    replay.add_argument("--check-index", action="store_true", help="compare the outcome to the pinned SQLite graph index")

    optimizer = commands.add_parser("optimize-embedding", help="simulate and rank declared graph edits in a fixed embedding space")
    optimizer.add_argument("request", type=Path, help="planning request or a JSON object with request and objective")
    optimizer.add_argument("--output", type=Path, help="save vectors, graph deltas, forecasts, and rankings to a new JSON file")

    space = commands.add_parser("embedding-space", help="show 2D and 3D commit trajectories, rolling variance, and forecasts")
    space.add_argument("--scope", default=".", help="repository-relative path or '.' for the whole index")

    project = commands.add_parser("project-space", help="build a 3D module and documentation embedding")
    project.add_argument("--revision", help="commit SHA or prefix (defaults to the indexed tip)")
    project.add_argument("--scope", default=".", help="repository-relative source directory")
    project.add_argument("--depth", type=positive, default=3, help="directory depth below the scope")
    project.add_argument("--load-documents", action="store_true", help="read documentation from the selected Git revision")
    project.add_argument("--output", type=Path, help="save vectors, links, and PCA coordinates as JSON")
    project.add_argument("--intent", help="rank candidate placement modules and supporting documents")

    fit = commands.add_parser("project-fit", help="rank placement in a saved project space")
    fit.add_argument("space", type=Path, help="JSON saved by project-space or the viewer")
    fit.add_argument("intent", help="description of the proposed change")

    clusters = commands.add_parser("project-clusters", help="group a saved project space with e-means")
    clusters.add_argument("space", type=Path, help="JSON saved by project-space or the viewer")
    clusters.add_argument("--clusters", type=positive, help="number of clusters to fit (default depends on the space size)")
    clusters.add_argument("--output", type=Path, help="save cluster assignments as a separate JSON file")

    cluster_benchmark = commands.add_parser("benchmark-clusters", help="compare e-means and Lloyd k-means on saved vectors")
    cluster_benchmark.add_argument("space", type=Path, help="JSON saved by project-space or the viewer")
    cluster_benchmark.add_argument("--clusters", type=positive, nargs="+", default=[6, 8, 12, 16])

    size_comparison = commands.add_parser("compare-group-sizes", help="compare size forecasts on commits with a correct leading group")
    size_comparison.add_argument("report", type=Path, help="JSON saved by benchmark-group-motion")
    size_comparison.add_argument("--baseline", default="grouped", help="reference method (default: grouped)")
    size_comparison.add_argument("--against", nargs="+", help="forecast methods to compare")
    size_comparison.add_argument("--output", type=Path, help="save size and leading-group comparisons as JSON")

    for command, help_text in (
        ("forecast-bubble", "predict the impact group for a proposed change"),
        ("benchmark-bubbles", "replay predictions against exact movement in a frozen e-means map"),
        ("group-motion", "measure how fixed e-means groups move across commits"),
        ("benchmark-group-motion", "compare group occupancy with and without past motion"),
    ):
        bubble = commands.add_parser(command, help=help_text)
        bubble.add_argument("--scope", default=".", help="repository-relative source directory")
        bubble.add_argument("--depth", type=positive, default=3, help="module depth below the scope")
        bubble.add_argument("--clusters", type=positive, help="number of e-means groups")
        bubble.add_argument("--output", type=Path, help="save the report as JSON")
        if command == "forecast-bubble":
            bubble.add_argument("intent", help="description of the proposed change")
            bubble.add_argument("--action", default="feat", help="change tag such as feat, fix, or refactor")
            bubble.add_argument("--revision", help="base commit SHA or prefix")
            bubble.add_argument("--planned-path", action="append", default=[], help="repeat for each path declared in the plan")
        elif command == "group-motion":
            bubble.add_argument("--revision", help="last indexed commit in the display and basis for the e-means map")
            bubble.add_argument("--limit", type=positive, default=120, help="maximum number of recent snapshots to include")
            bubble.add_argument("--vectors", action="store_true", help="include nonzero full-space displacement vectors")
        else:
            bubble.add_argument("--initial", type=float, default=.6, help="fraction reserved for fitting the map and predictor")
            if command == "benchmark-group-motion":
                bubble.add_argument("--ablation", action="store_true",
                                    help="also test centroid, individual motion, and membership turnover separately")

    direction = commands.add_parser("change-direction", help="compare a planned file change with recent action-specific history")
    direction.add_argument("plan", type=Path, help="JSON with an action tag and planned Git file changes")
    direction.add_argument("--revision", help="base SHA or prefix (defaults to the indexed tip)")
    direction.add_argument("--scope", default=".", help="repository-relative file or directory")

    graph_direction = commands.add_parser("graph-direction", help="score an observed graph embedding delta against earlier history")
    graph_direction.add_argument("revision", nargs="?", help="observed revision SHA or prefix (defaults to the indexed tip)")
    graph_direction.add_argument("--scope", default=".", help="repository-relative file or directory")
    graph_direction.add_argument("--structure", action="store_true", help="use exact sparse graph coordinates")

    direction_test = commands.add_parser("benchmark-direction", help="evaluate the Git change direction baseline chronologically")
    direction_test.add_argument("--through", help="last indexed revision to include")
    direction_test.add_argument("--scope", default=".", help="repository-relative file or directory")
    direction_test.add_argument("--architecture", action="store_true", help="use graph embedding residuals for this benchmark")

    anomaly = commands.add_parser("anomaly-replay", help="inspect forecast errors, unusual movement, and recorded follow-ups")
    anomaly.add_argument("--scope", default=".", help="fixed repository-relative scope")
    anomaly.add_argument("--through", help="last indexed revision to include")
    anomaly.add_argument("--benchmark", type=Path, help="benchmark-jepa report for the same timeline and scope")
    anomaly.add_argument("--cases", type=Path, help="reviewed incident ranges and later fixes or reverts")
    anomaly.add_argument("--top", type=positive, default=5, help="number of leading candidates per ranking")
    anomaly.add_argument("--horizon", type=positive, default=12, help="number of later commits to scan for counter-movement")
    anomaly.add_argument("--output", type=Path, help="save the detailed report as JSON")

    structure_test = commands.add_parser("benchmark-structure", help="measure structural coverage and retrieve recorded rollback origins")
    structure_test.add_argument("--scope", default=".", help="fixed repository-relative scope")
    structure_test.add_argument("--through", help="last indexed revision to include")
    structure_test.add_argument("--cases", type=Path, help="reviewed origin ranges and their fixes or reverts")
    structure_test.add_argument("--lookback", type=positive, default=50, help="number of earlier commits searched for each revert")
    structure_test.add_argument("--max-range", type=positive, default=4, help="maximum candidate origin length")
    structure_test.add_argument("--output", type=Path, help="save the benchmark report as JSON")

    exact_forecast = commands.add_parser("benchmark-structure-forecast", help="replay exact structural forecasts using earlier commits")
    exact_forecast.add_argument("--scope", default=".", help="fixed repository-relative scope")
    exact_forecast.add_argument("--initial", type=float, default=.4, help="fraction of transitions reserved as initial history")

    forecast = commands.add_parser("forecast", help="project a placement proposal with a trained predictor")
    forecast.add_argument("proposal", type=Path, help="JSON proposal used by the placement command")
    forecast.add_argument("--revision", help="base commit SHA or prefix (defaults to the indexed tip)")
    forecast.add_argument("--model", type=Path, help="read a trained model (default beside the index)")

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
    outcomes_cmd.add_argument("--cache", action="store_true", help="persist mined outcomes into the additive jepa_outcomes SQLite table")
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
    verify_cmd.add_argument("--record", action="store_true", help="persist the verified outcome into the additive jepa_verifications SQLite table")
    verify_cmd.add_argument("--output", type=Path, help="save the signed verification report as JSON")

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
    loop_cmd.add_argument("--record", action="store_true", help="persist final verification into jepa_verifications SQLite table")
    loop_cmd.add_argument("--output", type=Path, help="save the signed loop report as JSON")

    mcp_cmd = commands.add_parser("mcp-serve", help="start a zero-dependency stdio MCP server exposing git_advisor tools to coding agents")
    mcp_cmd.add_argument("--scope", default=".", help="default repository-relative scope for tool calls")
    mcp_cmd.add_argument("--read-only", action="store_true", help="expose only read-only planning tools (disable sandboxed test execution)")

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
    return parser.parse_args(argv)


def vector(index: Index, row: sqlite3.Row, scope: str | None, hops: int) -> list[int]:
    return embed(index.graph(row, scope, hops)) if scope else json.loads(row["vector"])


def query_index(index: Index, args: argparse.Namespace):
    if args.command == "advise":
        learning_module()
        from .advisor import advise, pack_llm_context
        from .prospective import write_record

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
        from .outcomes import mine
        from .prospective import write_record

        result = mine(index, args.scope, args.through, horizon=args.horizon)
        if args.output is not None:
            return write_record(args.output, result) | {"schema": result["schema"], "summary": result["summary"]}
        return result
    if args.command == "benchmark-outcomes":
        learning_module()
        from .prospective import write_record
        from .risk_model import benchmark_outcomes

        result = benchmark_outcomes(
            index, args.scope, through=args.through, horizon=args.horizon,
            train_fraction=args.train_fraction, max_cases=args.max_cases,
        )
        if args.output is not None:
            return write_record(args.output, result) | {"schema": result["schema"], "methods": result["methods"]}
        return result
    if args.command == "optimize-structure":
        learning_module()
        from .advisor import optimize_structure
        from .prospective import write_record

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
        from .advisor import verify_refactor
        from .prospective import write_record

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
        )
        return result
    if args.command == "select-tests":
        from .advisor import select_tests
        from .prospective import write_record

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
        from .advisor import run_agent_loop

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
    if args.command == "optimize-embedding":
        learning_module()
        from .embedding_optimizer import optimize
        from .planning import record
        from .prospective import write_record

        value = json.loads(args.request.read_text(encoding="utf-8-sig"))
        if isinstance(value, dict) and "request" in value:
            envelope = record(value, {"request"}, ("objective",))
        else:
            envelope = {"request": value}
        result = optimize(index, envelope["request"], envelope.get("objective"))
        if args.output is not None:
            return write_record(args.output, result) | {"status": result["status"], "best": result["best"],
                                                       "ranking": result["ranking"],
                                                       "recommendation": result["recommendation"]}
        return result
    if args.command in {"prospective-capture", "prospective-score"}:
        learning_module()
        from . import prospective

        if args.command == "prospective-capture":
            request = json.loads(args.request.read_text(encoding="utf-8-sig"))
            result = prospective.forecast(index, request, args.scope, args.depth, args.clusters)
            overview = {"request": result["request"], "captured_at": result["captured_at"],
                        "training_transitions": result["training_transitions"], "training_movers": result["training_movers"]}
        else:
            result = prospective.score(index, args.outcomes)
            overview = {field: result[field] for field in ("case_count", "movers", "metrics", "outside_path_detection")}
        return prospective.write_record(args.output, result) | overview
    if args.command == "history":
        return [json.loads(row["commit_record"]) | {"changes": json.loads(row["changes"])} for row in index.rows()]
    if args.command == "inventory":
        return index.inventory(args.revision)
    if args.command in {"forecast-bubble", "benchmark-bubbles", "group-motion", "benchmark-group-motion"}:
        learning_module()
        from .bubble_forecast import benchmark, forecast
        from . import group_motion
        from .jepa_data import Action
        from .placement import required_text

        if args.output is not None and args.output.resolve() == args.db.resolve():
            raise ValueError("Save the group report to a path separate from the index.")
        if args.command == "forecast-bubble":
            action = Action(required_text(args.action, "a change type").lower(), required_text(args.intent, "a planned change"))
            report = forecast(index, args.revision, args.scope, args.depth, args.clusters, action, paths=tuple(args.planned_path))
        elif args.command == "group-motion":
            report = group_motion.build(index, args.revision, args.scope, args.depth, args.clusters, args.limit,
                                        include_vectors=args.vectors)
        elif args.command == "benchmark-group-motion":
            report = group_motion.benchmark(index, args.scope, args.depth, args.clusters, args.initial, ablation=args.ablation)
        else:
            report = benchmark(index, args.scope, args.depth, args.clusters, args.initial)
        if args.output is not None:
            save_space(args.output, report)
        return report
    if args.command == "benchmark-structure-forecast":
        learning_module()
        from .placement import repo_path
        from .structure_forecast import run_backtest

        return run_backtest(index, repo_path(args.scope), args.initial)
    if args.command == "benchmark-structure":
        from .structure_benchmark import benchmark

        inputs = {path.resolve() for path in (args.db, args.cases) if path is not None}
        if args.output is not None and args.output.resolve() in inputs:
            raise ValueError("Save the benchmark report to a path separate from the index and inputs.")
        report = benchmark(index, args.scope, args.through, read_records(args.cases, "Reviewed incidents"),
                           args.lookback, args.max_range)
        if args.output is not None:
            save_space(args.output, report)
        return report
    if args.command == "anomaly-replay":
        learning_module()
        from .anomaly import replay

        inputs = {path.resolve() for path in (args.db, args.benchmark, args.cases) if path is not None}
        if args.output is not None and args.output.resolve() in inputs:
            raise ValueError("Save the anomaly report to a path separate from the index and inputs.")
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8-sig")) if args.benchmark else None
        report = replay(index, args.scope, args.through, benchmark, read_records(args.cases, "Reviewed incidents"),
                        args.top, args.horizon)
        if args.output is not None:
            save_space(args.output, report)
        return report
    if args.command == "benchmark-plans":
        jepa = learning_module()
        inputs = {path.resolve() for path in (args.db, args.cases, args.plans) if path is not None}
        if args.output is not None and args.output.resolve() in inputs:
            raise ValueError("Save the benchmark report to a path separate from the index and inputs.")
        report = jepa.benchmark_plans(index, read_records(args.cases, "Labeled feature cases"),
                                      read_records(args.plans, "Historical actions"),
                                      args.scope.replace("\\", "/").strip("/") or ".", args.penalty)
        if args.output is not None:
            save_space(args.output, report)
        return report
    if args.command in {"change-direction", "graph-direction", "benchmark-direction"}:
        from .direction import backtest, review, review_graph_change

        if args.command == "benchmark-direction":
            return backtest(index, args.through, args.scope, args.architecture)
        if args.command == "graph-direction":
            return review_graph_change(index, args.revision, args.scope, exact=args.structure)
        return review(index, args.revision, args.scope, json.loads(args.plan.read_text(encoding="utf-8-sig")))
    if args.command == "placement":
        proposal = Proposal.parse(json.loads(args.proposal.read_text(encoding="utf-8-sig")))
        return evaluate(index, args.revision, proposal)
    if args.command == "project-space":
        learning_module()
        from .project_space import build, locate

        space = build(index, args.revision, args.scope, args.depth)
        if args.intent:
            space["proposal"] = {"intent": args.intent} | locate(space, args.intent)
        if args.output is None:
            return space
        if args.output.resolve() == args.db.resolve():
            raise ValueError("Save the project space to a path separate from the SQLite index.")
        save_space(args.output, space)
        return {"file": str(args.output.resolve()), "revision": space["revision"], "entities": len(space["entities"]),
                "links": len(space["links"]), "documents_cached": space["documents_cached"],
                "proposal": space.get("proposal")}
    if args.command in {"benchmark-jepa", "embedding-space"}:
        jepa = learning_module()
        scope = args.scope.replace("\\", "/").strip("/") or "."
        if args.command == "benchmark-jepa":
            from .benchmark import backtest

            return backtest(index, args.through, scope, read_records(args.plans, "Historical actions"),
                            args.folds, args.initial, args.penalty)
        from .embedding_space import describe

        path = model_path(args.db)
        return describe(index, scope, jepa.load(path) if path.is_file() else None)
    if args.command in {"train-jepa", "forecast"}:
        jepa = learning_module()
        path = args.model or model_path(args.db)
        if args.command == "forecast":
            proposal = Proposal.parse(json.loads(args.proposal.read_text(encoding="utf-8-sig")))
            return jepa.forecast(index, args.revision, proposal, jepa.load(path))
        inputs = {file.resolve() for file in (args.db, args.plans, args.plan_eval) if file is not None}
        if path.resolve() in inputs:
            raise ValueError("Save the model to a path separate from the index and training inputs.")
        plans = read_records(args.plans, "Historical actions")
        cases = read_records(args.plan_eval, "Labeled plans")
        scope = args.scope.replace("\\", "/").strip("/") or "."
        model = jepa.train(index, args.through, scope, plans, args.holdout, args.penalty)
        if cases:
            model.metadata["evaluation"]["plan_ranking"] = jepa.evaluate_plans(index, cases, model)
        jepa.save(model, path)
        return {"artifact": str(path.resolve())} | {key: value for key, value in model.metadata.items()
                                                   if key != "attachment_labels"}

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


def save_embedding_result(args: argparse.Namespace, result: dict) -> dict:
    if args.output is None:
        return result
    if args.output.resolve() == args.db.resolve():
        raise ValueError("Save the embedding to a path separate from the SQLite index.")
    save_space(args.output, result)
    return {"file": str(args.output.resolve()), "encoder": result["encoder"],
            "structure_encoder": result.get("structure", {}).get("encoder")}


def save_space(destination: Path, space: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_text(json.dumps(space, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def review_index(database: Path):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        yield Index(connection)


def llm_review_command(args: argparse.Namespace) -> dict:
    from . import llm_review
    from . import local_model, review_workflow
    from .planning import PlanningLog, compare
    from .reuse import load_examples

    database = args.db.resolve()
    log = PlanningLog(database.with_suffix(".planning.sqlite"))
    command = args.review_command
    output = getattr(args, "output", None)
    if output is not None and output.exists():
        raise ValueError("Choose a new output file so prior evidence stays available.")
    if command == "draft":
        with review_index(database) as index:
            request, metadata = local_model.draft(index, llm_review.read(args.task), args.ollama_model,
                                                  args.ollama_port, args.timeout)
        llm_review.save(output, request)
        return {"base_sha": request["base_sha"], "alternatives": [row["id"] for row in request["alternatives"]],
                "model_run": metadata, "file": str(output.resolve())}
    if command == "export":
        if args.packet_id:
            if args.reuse_checks:
                raise ValueError("Reuse checks belong to a new planning request.")
            saved = log.read(args.packet_id)
        else:
            with review_index(database) as index:
                packet = compare(index, llm_review.read(args.request), load_examples(args.reuse_checks))
            saved = log.save(packet)
        result = llm_review.make_context(saved, args.profile, impact_budget=args.impact_budget)
    elif command in {"validate", "run"}:
        context = llm_review.verified_context(log, llm_review.read(args.context))
        if command == "validate":
            result = llm_review.verify_response(context, llm_review.read(args.response))
        elif args.ollama_model:
            if args.model_command:
                raise ValueError("Select either Ollama or a custom model adapter command.")
            result = local_model.review(context, args.ollama_model, args.ollama_port, args.timeout)
        else:
            result = llm_review.run_model(context, args.model_command, args.timeout)
    elif command == "record":
        context = llm_review.verified_context(log, llm_review.read(args.context))
        choice = {"choice": args.choice, "rationale": args.rationale, "author": args.author,
                  "next_checks": args.next_check or context["task"]["acceptance_checks"]}
        result = review_workflow.freeze(log, context, llm_review.read(args.review), llm_review.read(args.checks), choice)
    elif command == "outcome":
        with review_index(database) as index:
            result = review_workflow.outcome(index, llm_review.read(args.decision), args.revision, args.checkout, args.timeout)
    else:
        artifact = llm_review.read(args.artifact)
        if args.check_index:
            with review_index(database) as index:
                result = review_workflow.replay(artifact, index)
        else:
            result = review_workflow.replay(artifact)
    if output is not None:
        llm_review.save(output, result)
    if result["schema"] in {review_workflow.DECISION_SCHEMA, review_workflow.OUTCOME_SCHEMA}:
        choice = result.get("reviewed_choice", result)["decision"]
        summary = {"schema": result["schema"], "sha256": result["sha256"], "packet_id": choice["packet_id"],
                   "base_sha": choice["base_sha"], "choice": choice["choice"]}
        if result["schema"] == review_workflow.OUTCOME_SCHEMA:
            observed = result["observation"]
            summary.update(accepted=result["accepted"], revision=observed["revision"], changed_facts=observed["graph"]["total"])
        if output is not None:
            summary["file"] = str(output.resolve())
        return summary
    summary = {key: result[key] for key in ("schema", "packet_id", "context_id", "base_sha")}
    if "reference_validation" in result:
        summary.update(recommendation=result["recommendation"], reference_validation=result["reference_validation"],
                       citation_count=len(result["cited_evidence"]))
    return summary | {"file": str(output.resolve())}


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    try:
        if args.command == "index":
            result = index_source(args.db, args.repo, args.ref, args.start, args.limit, source_path_filters(args.path))
        elif args.command == "llm-review":
            result = llm_review_command(args)
        elif args.command in {"prospective-decide", "prospective-compare"}:
            learning_module()
            from .paired import compare, decide
            from .prospective import write_record

            if args.command == "prospective-decide":
                record = decide(args.manifest)
                summary = {field: record[field] for field in ("task_id", "choices")}
            else:
                record = compare(args.manifest)
                summary = {field: record[field] for field in ("task_id", "best_validated_size", "policies")}
            result = write_record(args.output, record) | summary
        elif args.command == "project-fit":
            learning_module()
            from .project_space import VERSION, locate

            space = json.loads(args.space.read_text(encoding="utf-8-sig"))
            if not isinstance(space, dict) or space.get("schema") != VERSION:
                raise ValueError("Choose a saved project space from a compatible version.")
            result = locate(space, args.intent)
        elif args.command == "compare-group-sizes":
            learning_module()
            from .group_motion import compare_sizes

            report = json.loads(args.report.read_text(encoding="utf-8-sig"))
            result = compare_sizes(report, args.baseline, args.against)
            if args.output is not None:
                if args.output.resolve() in {args.report.resolve(), args.db.resolve()}:
                    raise ValueError("Save the comparison to a path separate from the benchmark report and SQLite index.")
                save_space(args.output, result)
        elif args.command in {"project-clusters", "benchmark-clusters"}:
            learning_module()
            from .project_clusters import benchmark, cluster

            space = json.loads(args.space.read_text(encoding="utf-8-sig"))
            if args.command == "benchmark-clusters":
                result = benchmark(space, args.clusters)
            else:
                result = cluster(space, args.clusters)
                if args.output is not None:
                    if args.output.resolve() in {args.space.resolve(), args.db.resolve()}:
                        raise ValueError("Save clusters to a path separate from the space JSON and SQLite index.")
                    save_space(args.output, result)
                    result = {"file": str(args.output.resolve()), "groups": result["groups"], "links": result["links"]}
        elif args.command == "mine-outcomes" and args.cache:
            from .outcomes import cache_outcomes
            from .prospective import write_record

            result = cache_outcomes(args.db, args.scope, args.through, horizon=args.horizon)
            if args.output is not None:
                result = write_record(args.output, result) | {"schema": result["schema"], "summary": result["summary"]}
            else:
                result = {"schema": result["schema"], "cached": True, "summary": result["summary"]}
        elif args.command == "view":
            from .viewer import serve

            if args.port > 65535:
                raise ValueError("The port must be between 0 and 65535.")
            serve(args.db, args.port, not args.no_open, forecast_only=args.forecast_only, reuse_checks=args.reuse_checks)
            return 0
        elif args.command == "mcp-serve":
            from .advisor import serve_stdio

            default_db = args.db if args.db.is_file() else None
            return serve_stdio(default_db, default_scope=args.scope, read_only=args.read_only)
        else:
            if args.command == "project-space" and args.load_documents:
                cache_documents(args.db, args.revision)
            uri = args.db.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as connection:
                connection.execute("BEGIN")
                result = query_index(Index(connection), args)
            if args.command == "verify-refactor":
                from .advisor import record_verification
                from .prospective import write_record

                if args.record:
                    result["verification_id"] = record_verification(args.db, result)
                if args.output is not None:
                    result = write_record(args.output, result) | {
                        "schema": result["schema"],
                        "verdict": result["verdict"],
                        "certified": result["certified"],
                        "reason": result["reason"],
                    }
            elif args.command == "agent-loop":
                from .advisor import record_verification
                from .prospective import write_record

                if args.record and result.get("final_verification") is not None:
                    result["final_verification"]["verification_id"] = record_verification(
                        args.db, result["final_verification"]
                    )
                if args.output is not None:
                    result = write_record(args.output, result) | {
                        "schema": result["schema"],
                        "status": result["status"],
                        "certified": result["certified"],
                        "attempts_used": result["attempts_used"],
                        "final_verdict": result["final_verdict"],
                    }
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"git_advisor: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
