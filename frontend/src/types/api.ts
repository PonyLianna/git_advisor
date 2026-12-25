/** Typed API contracts matching FastAPI OpenAPI schemas in git_advisor/interfaces/api. */

export type TabId = "overview" | "advise" | "graph" | "audit" | "gate" | "corpus";
export type ThemeMode = "dark" | "light";
export type GraphDimension = "2d" | "3d";
export type GraphMode = "files" | "symbols" | "modules";
export type GraphLayoutMode = "hierarchy" | "subsystems" | "radial";
export type BadgeTone = "ok" | "warn" | "danger" | "info" | "muted";

export interface RevisionItem {
  sha: string;
  subject?: string;
  timestamp?: number;
  position?: number;
}

export interface IndexDescription {
  database?: string;
  source: string | null;
  paths?: string[];
  revisions: RevisionItem[];
  read_only?: boolean;
  workspace?: string;
  settings?: Record<string, unknown> & {
    excludes?: string[];
    scip_covered_files?: number;
    workspace?: string;
  };
  scip?: { covered_files: number; enabled?: boolean };
}

export interface FreshnessReport {
  schema?: string;
  status: string;
  commits_behind?: number;
  diverged?: boolean;
  stale_focus_files?: string[];
  worktree_mismatch?: boolean;
  settings?: { excludes?: string[]; scip_covered_files?: number };
}

export interface IndexEntry {
  database: string;
  name: string;
  source: string | null;
  snapshots: number;
  tip_sha: string | null;
  is_current: boolean;
  is_available?: boolean;
}

export interface IndexesResponse {
  current_database: string;
  indexes: IndexEntry[];
}

export interface GraphNode {
  id: string;
  name?: string;
  fullName?: string;
  label?: string;
  kind: string;
  path?: string;
  line?: number;
  degree?: number;
  notebook?: boolean;
  color?: string;
  size?: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
  path?: string;
  line?: number;
  method?: string;
  __removed?: boolean;
}

export interface GraphDelta {
  added_nodes?: GraphNode[];
  removed_nodes?: GraphNode[];
  changed_nodes?: Array<{ before?: GraphNode; after?: GraphNode }>;
  added_edges?: GraphEdge[];
  removed_edges?: GraphEdge[];
}

export interface GraphRecord {
  revision: string;
  compare_from?: string | null;
  scope?: string | null;
  nodes: GraphNode[];
  edges: GraphEdge[];
  delta?: GraphDelta | null;
}

export interface GraphOverlayState {
  godNodes?: string[];
  bridges?: string[];
  cycles?: string[];
  blast?: string[];
  witness?: string[];
  dimOthers?: boolean;
}

export interface MethodOverlaySpec {
  method: string;
  label: string;
  primaryPaths?: string[];
  secondaryPaths?: string[];
  cyclePaths?: string[];
  dimension?: GraphDimension | null;
}

export interface MethodOverlayBanner {
  method: string;
  label: string;
  primaryCount: number;
  secondaryCount: number;
  cycleCount: number;
}

export interface EmbeddingPoint {
  x: number;
  y: number;
  sha: string;
  subject?: string;
  drift?: number;
  position?: number;
}

export interface GraphReport {
  schema?: string;
  markdown?: string;
  god_nodes?: Array<string | { id?: string; node?: string }>;
  surprising_connections?: Array<string | { id?: string; source?: string; target?: string }>;
  cycles?: Array<string | { id?: string; files?: string[] }>;
  structure?: { cycles?: unknown[]; god_nodes?: unknown[] };
  summary?: { cycles?: unknown[]; god_nodes?: unknown[] };
}

export interface OodGeometry {
  calibrated?: boolean;
  is_ood?: boolean;
  distance?: number;
  threshold?: number;
  eig?: number;
  eig_threshold?: number;
  alpha?: number;
}

export interface CodeSnippet {
  path?: string;
  text: string;
  start_line?: number;
  line?: number;
  language?: string;
  cell?: number | null;
}

export interface AdvisePacket {
  schema?: string;
  base_sha?: string;
  intent?: string;
  envelope?: {
    confidence_tier?: string;
    freshness?: FreshnessReport | null;
  };
  confidence_gate?: {
    status?: string;
    reasons?: string[];
    ood_geometry?: OodGeometry;
  };
  ood_geometry?: OodGeometry;
  grounding?: {
    confidence?: string;
    candidate_pool_size?: number;
    anchors?: Array<string | { id?: string; path?: string }>;
  };
  blast_radius?: {
    status?: string;
    size_point_estimate?: number;
    size_interval?: number[];
    movement_probability?: number;
  };
  problem_risk?: {
    level?: string;
    history_risk?: number;
    churn_risk?: number;
    estimated_problem_probability?: number;
  };
  impact?: {
    ranker_mode?: string;
    files?: Array<{ path: string; probability?: number; sources?: string[] }>;
  };
  coverage?: {
    dynamic_boundaries?: Array<{ kind?: string; path?: string; detail?: string }>;
  };
  snippets?: CodeSnippet[];
  llm_context?: string | Record<string, unknown>;
}

export interface ExploreHop {
  symbol?: string;
  name?: string;
  path?: string;
  line?: number;
}

export interface ExploreResult {
  schema?: string;
  targets?: Array<{ name?: string; symbol?: string; path?: string }>;
  snippets?: CodeSnippet[];
  callers?: ExploreHop[];
  callees?: ExploreHop[];
  blast_radius?: {
    files?: Array<{ path: string }>;
    conformal_ci?: { size_point_estimate?: number; movement_probability?: number };
    size_point_estimate?: number;
    movement_probability?: number;
  };
  tests?: Array<string | { path?: string; name?: string }>;
  suggested_tests?: Array<string | { path?: string; name?: string }>;
  minimal_tests?: Array<string | { path?: string; name?: string }>;
  federation?: { databases?: unknown[]; imports?: unknown[] };
  cross_repo?: { databases?: unknown[]; imports?: unknown[] };
  databases?: unknown[];
}

export interface AuditCandidate {
  id: string;
  kind: string;
  intent?: string;
  rank?: number;
  predictive_rank?: number;
  touched_files?: string[];
  details?: { touched_files?: string[] };
}

export interface AuditPlan {
  base_sha?: string;
  candidates: AuditCandidate[];
}

export interface VerificationItem {
  verification_id?: string;
  candidate_id?: string;
  verdict?: string;
  provenance?: string;
  stage?: string;
  kind?: string;
  intent?: string;
  reason?: string;
  recorded_at?: string;
}

export interface VerificationsResponse {
  total: number;
  by_verdict: Record<string, number>;
  by_provenance: Record<string, number>;
  by_stage: Record<string, number>;
  items: VerificationItem[];
}

export interface GateResult {
  schema?: string;
  verdict: string;
  elapsed_ms?: number;
  base_sha?: string;
  changed_files?: string[];
  reasons?: Array<{ severity?: string; code?: string; message?: string }>;
  new_cycles?: Array<{ files?: string[] }>;
  risk_axes?: {
    overall_risk?: string | number;
    incomplete_walk?: boolean;
    upstream?: { file_count?: number; files?: string[] };
    downstream?: { file_count?: number; files?: string[] };
  };
  breaking_api?: {
    issues?: Array<{ kind?: string; symbol?: string; path?: string; detail?: string }>;
  };
}

export interface SelectTestsResult {
  selected_count?: number;
  total_test_files?: number;
  suite_reduction_pct?: number;
  recommended_command?: string[] | string;
  selected_tests?: Array<{ path: string; score?: number; reasons?: string[] }>;
}

export interface CensusReport {
  files?: number;
  roles?: Record<string, number>;
  languages?: Record<string, number>;
  recommended_excludes?: string[];
  optional_generated_excludes?: string[];
  config_exists?: boolean;
  scip_hints?: Record<string, string>;
}

export interface JobStatus {
  status: "idle" | "running" | "ready" | "failed";
  kind?: string;
  error?: string;
  result?: {
    verdict?: string;
    reason?: string;
    summary?: string;
    provenance?: string;
    applied_edits?: unknown[] | number;
  };
}
