"""Research/legacy CLI commands (JEPA, bubbles, prospective, project space, LLM review)."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from git_advisor.core.graph import DIMENSIONS, ENCODER_VERSION, embed, embedding_delta, graph_delta
from git_advisor.core.index import Index
from git_advisor.research import structure_embedding
from git_advisor.research.jepa_data import index_identity, learning_module, model_path, read_records
from git_advisor.research.placement import Proposal, evaluate
from .common import positive, nonnegative, review_index, save_embedding_result, save_space, vector


def add_commands(commands, parser):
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

    from git_advisor.research.llm_review import DEFAULT_IMPACT_BUDGET, PROFILES
    from git_advisor.research.local_model import DEFAULT_PORT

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



def query_index(index: Index, args: argparse.Namespace):
    if args.command == "optimize-embedding":
        learning_module()
        from git_advisor.research.embedding_optimizer import optimize
        from git_advisor.research.planning import record
        from git_advisor.research.prospective import write_record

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
        from git_advisor.research import prospective

        if args.command == "prospective-capture":
            request = json.loads(args.request.read_text(encoding="utf-8-sig"))
            result = prospective.forecast(index, request, args.scope, args.depth, args.clusters)
            overview = {"request": result["request"], "captured_at": result["captured_at"],
                        "training_transitions": result["training_transitions"], "training_movers": result["training_movers"]}
        else:
            result = prospective.score(index, args.outcomes)
            overview = {field: result[field] for field in ("case_count", "movers", "metrics", "outside_path_detection")}
        return prospective.write_record(args.output, result) | overview

    if args.command in {"forecast-bubble", "benchmark-bubbles", "group-motion", "benchmark-group-motion"}:
        learning_module()
        from git_advisor.research.bubble_forecast import benchmark, forecast
        from git_advisor.research import group_motion
        from git_advisor.research.jepa_data import Action
        from git_advisor.research.placement import required_text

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
        from git_advisor.research.placement import repo_path
        from git_advisor.research.structure_forecast import run_backtest

        return run_backtest(index, repo_path(args.scope), args.initial)
    if args.command == "benchmark-structure":
        from git_advisor.research.structure_benchmark import benchmark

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
        from git_advisor.research.anomaly import replay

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
        model_module = learning_module()
        inputs = {path.resolve() for path in (args.db, args.cases, args.plans) if path is not None}
        if args.output is not None and args.output.resolve() in inputs:
            raise ValueError("Save the benchmark report to a path separate from the index and inputs.")
        report = model_module.benchmark_plans(index, read_records(args.cases, "Labeled feature cases"),
                                      read_records(args.plans, "Historical actions"),
                                      args.scope.replace("\\", "/").strip("/") or ".", args.penalty)
        if args.output is not None:
            save_space(args.output, report)
        return report
    if args.command in {"change-direction", "graph-direction", "benchmark-direction"}:
        from git_advisor.research.direction import backtest, review, review_graph_change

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
        from git_advisor.research.project_space import build, locate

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
        model_module = learning_module()
        scope = args.scope.replace("\\", "/").strip("/") or "."
        if args.command == "benchmark-jepa":
            from git_advisor.research.benchmark import backtest

            return backtest(index, args.through, scope, read_records(args.plans, "Historical actions"),
                            args.folds, args.initial, args.penalty)
        from git_advisor.research.embedding_space import describe

        path = model_path(args.db)
        return describe(index, scope, model_module.load(path) if path.is_file() else None)
    if args.command in {"train-jepa", "forecast"}:
        model_module = learning_module()
        path = args.model or model_path(args.db)
        if args.command == "forecast":
            proposal = Proposal.parse(json.loads(args.proposal.read_text(encoding="utf-8-sig")))
            return model_module.forecast(index, args.revision, proposal, model_module.load(path))
        inputs = {file.resolve() for file in (args.db, args.plans, args.plan_eval) if file is not None}
        if path.resolve() in inputs:
            raise ValueError("Save the model to a path separate from the index and training inputs.")
        plans = read_records(args.plans, "Historical actions")
        cases = read_records(args.plan_eval, "Labeled plans")
        scope = args.scope.replace("\\", "/").strip("/") or "."
        model = model_module.train(index, args.through, scope, plans, args.holdout, args.penalty)
        if cases:
            model.metadata["evaluation"]["plan_ranking"] = model_module.evaluate_plans(index, cases, model)
        model_module.save(model, path)
        return {"artifact": str(path.resolve())} | {key: value for key, value in model.metadata.items()
                                                   if key != "attachment_labels"}



def llm_review_command(args: argparse.Namespace) -> dict:
    from git_advisor.research import llm_review
    from git_advisor.research import local_model, review_workflow
    from git_advisor.research.planning import PlanningLog, compare
    from git_advisor.research.reuse import load_examples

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


def run_special(args: argparse.Namespace):
    """Handle top-level commands that do not open the index DB. Returns (handled, result)."""
    if args.command == "llm-review":
        return True, llm_review_command(args)
    if args.command in {"prospective-decide", "prospective-compare"}:
        learning_module()
        from git_advisor.research.paired import compare, decide
        from git_advisor.research.prospective import write_record

        if args.command == "prospective-decide":
            record = decide(args.manifest)
            summary = {field: record[field] for field in ("task_id", "choices")}
        else:
            record = compare(args.manifest)
            summary = {field: record[field] for field in ("task_id", "best_validated_size", "policies")}
        return True, write_record(args.output, record) | summary
    if args.command == "project-fit":
        learning_module()
        from git_advisor.research.project_space import VERSION, locate

        space = json.loads(args.space.read_text(encoding="utf-8-sig"))
        if not isinstance(space, dict) or space.get("schema") != VERSION:
            raise ValueError("Choose a saved project space from a compatible version.")
        return True, locate(space, args.intent)
    if args.command == "compare-group-sizes":
        learning_module()
        from git_advisor.research.group_motion import compare_sizes

        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        result = compare_sizes(report, args.baseline, args.against)
        if args.output is not None:
            if args.output.resolve() in {args.report.resolve(), args.db.resolve()}:
                raise ValueError("Save the comparison to a path separate from the benchmark report and SQLite index.")
            save_space(args.output, result)
        return True, result
    if args.command in {"project-clusters", "benchmark-clusters"}:
        learning_module()
        from git_advisor.research.project_clusters import benchmark, cluster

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
        return True, result
    return False, None
