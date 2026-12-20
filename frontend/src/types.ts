export interface GraphNode {
  id: string;
  state: number;
  label: string;
  is_start: boolean;
  is_accept: boolean;
  is_reject?: boolean;
  role?: "red" | "blue" | "white";
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  symbols: string[];
  label: string;
}

export interface DFAData {
  name: string;
  num_states: number;
  states: number[];
  alphabet: string[];
  start_state: number;
  accept_states: number[];
  transitions: Record<string, Record<string, number>>;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface SplitStats {
  total: number;
  positive: number;
  negative: number;
  min_len: number;
  max_len: number;
  avg_len: number;
}

export interface LengthBucket {
  length: number;
  train: number;
  test_standard: number;
  test_2x: number;
  test_5x: number;
}

export interface DatasetStats {
  max_train_len: number;
  max_len_observed: number;
  train: SplitStats;
  test_standard: SplitStats;
  test_2x: SplitStats;
  test_5x: SplitStats;
  length_histogram: LengthBucket[];
  sample_positive: string[];
  sample_negative: string[];
}

export interface GenerateDatasetResponse {
  target_dfa: DFAData;
  dataset_stats: DatasetStats;
}

export interface TraceSnapshot {
  total_active_states: number;
  truncated: boolean;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface RPNITraceStep {
  step: number;
  action: "init_pta" | "merge_accepted" | "merge_rejected" | "promote" | "complete";
  red_state: number | null;
  blue_state: number | null;
  consistent: boolean;
  evidence?: number;
  folded_states?: number;
  state_count: number;
  red_count: number;
  blue_count: number;
  message: string;
  snapshot: TraceSnapshot;
}

export interface RPNIResponse {
  target_dfa: DFAData;
  dfa: DFAData;
  exact_equivalent: boolean;
  counterexample: string | null;
  acc_train: number;
  acc_standard: number;
  acc_2x: number;
  acc_5x: number;
  pta_initial_states: number;
  merge_attempts: number;
  merges_accepted: number;
  merges_rejected: number;
  promotions: number;
  runtime_ms: number;
  total_steps?: number;
  trace_truncated?: boolean;
  trace: RPNITraceStep[];
}

export interface EDSMTraceStep {
  step: number;
  action: "init_pta" | "merge_accepted" | "promote" | "complete";
  red_state: number | null;
  blue_state: number | null;
  best_score: number | null;
  folded_states?: number;
  candidates_evaluated: number;
  top_candidates?: Array<{ red: number; blue: number; evidence: number; folded: number }>;
  state_count: number;
  red_count: number;
  blue_count: number;
  message: string;
  snapshot: TraceSnapshot;
}

export interface ClassicalSummary {
  states: number;
  target_states: number;
  pta_initial_states?: number;
  exact_equivalent: boolean;
  counterexample: string | null;
  acc_train?: number;
  acc_standard: number;
  acc_2x: number;
  acc_5x: number;
  merge_attempts: number;
  merges_accepted: number;
  merges_rejected?: number;
  promotions: number;
  runtime_ms: number;
  total_steps?: number;
  trace_truncated?: boolean;
  dfa: DFAData;
  trace?: EDSMTraceStep[];
}

export interface LStarResult {
  states: number;
  exact_equivalent: boolean;
  membership_queries: number;
  equivalence_queries: number;
  runtime_ms: number;
  rounds: Array<{
    round: number;
    states: number;
    membership_queries: number;
    equivalent: boolean;
    counterexample: string | null;
  }>;
}

export interface EDSMResponse {
  target_dfa: DFAData;
  rpni: ClassicalSummary;
  edsm: ClassicalSummary;
  lstar: LStarResult | null;
}

export interface StringTraceStep {
  step: number;
  symbol: string | null;
  from_state: number | null;
  to_state: number;
  is_accepting: boolean;
}

export interface StringRunTrace {
  string: string;
  accepted: boolean;
  final_state: number;
  steps: StringTraceStep[];
}

export interface TestStringResponse {
  input_string: string;
  target: StringRunTrace;
  rpni: StringRunTrace | null;
  edsm: StringRunTrace | null;
  extracted: StringRunTrace | null;
}

export interface ScalingCurvePoint {
  train_size: number;
  rpni_acc_std: number;
  rpni_acc_2x: number;
  rpni_acc_5x: number;
  rpni_exact_rate: number;
  edsm_acc_std: number;
  edsm_acc_2x: number;
  edsm_acc_5x: number;
  edsm_exact_rate: number;
  rnn_acc_std: number;
  rnn_acc_2x: number;
  rnn_acc_5x: number;
  lstm_acc_std: number;
  lstm_acc_2x: number;
  lstm_acc_5x: number;
  transformer_acc_std: number;
  transformer_acc_2x: number;
  transformer_acc_5x: number;
  extracted_acc_std: number;
  extracted_acc_2x: number;
  extracted_acc_5x: number;
  extracted_exact_rate: number;
  extracted_fidelity: number;
  lstar_acc_std: number;
  lstar_exact_rate: number;
}

export interface LengthGenRow {
  model: string;
  standard: number;
  len_2x: number;
  len_5x: number;
}

export interface ParityBenchmarkRow {
  name: string;
  variant: string;
  num_states: number;
  train_size: number;
  rpni: { acc_std: number; acc_2x: number; acc_5x: number; exact: boolean };
  edsm: { acc_std: number; acc_2x: number; acc_5x: number; exact: boolean };
  rnn: { acc_std: number; acc_2x: number; acc_5x: number };
  lstm: { acc_std: number; acc_2x: number; acc_5x: number };
  transformer: { acc_std: number; acc_2x: number; acc_5x: number };
  extracted: { acc_std: number; acc_2x: number; acc_5x: number; exact: boolean; fidelity: number };
  lstar: { acc_std: number; exact: boolean; membership_queries: number };
}

export interface TargetDetailRow {
  target_id: number;
  name: string;
  num_states: number;
  max_train_len: number;
  largest_train_size: number;
  rpni_exact: boolean;
  edsm_exact: boolean;
  rpni_states: number;
  edsm_states: number;
  extracted_states: number;
  extracted_exact: boolean;
  extracted_counterexample: string | null;
  extracted_acc_std: number;
  extracted_fidelity: number;
  rpni_acc_std: number;
  edsm_acc_std: number;
  rnn_acc_std: number;
  lstm_acc_std: number;
  transformer_acc_std: number;
  lstar_mq: number;
}

export interface ExtractionShowcase {
  target_name: string;
  target_dfa: DFAData;
  extracted_dfa: DFAData;
  exact_equivalent: boolean;
  counterexample: string | null;
  chosen_k: number;
  silhouette_score: number;
  k_sweep: Array<{ k: number; silhouette: number; fidelity?: number; inertia: number }>;
  cluster_points_2d: Array<{ x: number; y: number; cluster: number; accept_prob: number }>;
  acc_standard: number;
  acc_2x: number;
  acc_5x: number;
  rnn_fidelity_standard: number;
  rnn_acc_standard?: number;
  runtime_ms?: number;
}

export interface BenchmarkResults {
  schema_version: string;
  metadata: {
    mode: "smoke" | "full";
    generated_at: string;
    device: string;
    gpu_name: string | null;
    num_random_targets: number;
    state_range: [number, number];
    train_sizes: number[];
    epochs: number;
    total_runtime_sec: number;
  };
  scaling_curves: ScalingCurvePoint[];
  length_generalization_summary: LengthGenRow[];
  exact_recovery_summary: {
    train_size: number;
    rpni_exact_rate: number;
    edsm_exact_rate: number;
    extracted_exact_rate: number;
    lstar_exact_rate: number;
    avg_extracted_closeness_std: number;
    avg_extracted_closeness_2x: number;
    avg_extracted_closeness_5x: number;
    avg_extracted_fidelity: number;
  };
  parity_benchmarks: ParityBenchmarkRow[];
  target_details: TargetDetailRow[];
  sample_extraction: ExtractionShowcase | null;
}
