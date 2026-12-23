const BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public body?: unknown,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  const text = await res.text();
  const body = text ? JSON.parse(text) : null;
  if (!res.ok) {
    const detail = body?.detail;
    const msg =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: { msg: string }) => d.msg).join("; ")
          : (detail?.message ?? `Request failed (${res.status})`);
    throw new ApiError(res.status, msg, body);
  }
  return body as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

// ------------------------------------------------------------------ types
export type ModelName = "lightgbm" | "lstm";
export type RiskLevel = "critical" | "high" | "medium" | "low";

export interface Risk {
  failure_prob: Record<string, number>;
  rul_p05: number;
  rul_p50: number;
  rul_p95: number;
  safe_operating_cycles: number;
}

export interface FleetEngine {
  unit: number;
  last_cycle: number;
  predicted_rul: number;
  predictions: Record<ModelName, number>;
  true_rul: number | null;
  risk: Risk;
  risk_level: RiskLevel;
}

export interface Fleet {
  subset: string;
  model: ModelName;
  champion: ModelName;
  risk_counts: Partial<Record<RiskLevel, number>>;
  engines: FleetEngine[];
}

export interface Metrics {
  mae: number;
  rmse: number;
  r2: number;
  nasa_score: number;
  nasa_score_mean: number;
  mean_error: number;
  late_fraction: number;
  n: number;
}

export interface Contribution {
  feature: string;
  contribution: number;
  description: string;
}

export interface UnitDetail {
  unit: number;
  subset: string;
  model: ModelName;
  last_cycle: number;
  true_rul: number | null;
  predictions: Record<ModelName, number>;
  predicted_rul: number;
  risk: Risk;
  risk_level: RiskLevel;
  failure_cdf: { cycles: number[]; prob: number[] };
  sensors: {
    cycle: number[];
    raw: Record<string, number[]>;
    normalized: Record<string, number[]>;
    descriptions: Record<string, string>;
  };
  explanations: {
    lightgbm_shap: {
      method: string;
      base_value: number;
      prediction: number;
      by_sensor: Contribution[];
      top_features: { feature: string; contribution: number; value: number }[];
    };
    lstm_integrated_gradients: {
      method: string;
      prediction: number;
      baseline_prediction: number;
      completeness_gap: number;
      by_sensor: Contribution[];
      time_attribution: number[];
      heatmap: { sensors: string[]; values: number[][] };
    };
  };
}

export interface DatasetStatus {
  subset: string;
  files_present: boolean;
  missing_files: string[];
  trained: boolean;
  trained_at?: string;
  champion?: ModelName;
  test_rmse?: Record<ModelName, number>;
  facts: Record<string, number>;
}

export interface Issue {
  severity: "error" | "warning" | "info";
  check: string;
  message: string;
  details: Record<string, unknown>;
}

export interface QualityReport {
  file_kind: string;
  subset: string | null;
  n_rows: number;
  n_columns: number;
  n_units: number;
  is_valid: boolean;
  n_errors: number;
  n_warnings: number;
  issues: Issue[];
  missing_by_column: Record<string, number>;
  cycles_per_unit: Record<string, number>;
}

export interface TrainingRun {
  id: number;
  subset: string;
  status: "queued" | "running" | "succeeded" | "failed";
  stage: string | null;
  progress: number;
  champion: string | null;
  error: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface CostParams {
  preventive_cost: number;
  failure_cost: number;
  downtime_cost_per_cycle: number;
  planned_downtime_cycles: number;
  unplanned_downtime_cycles: number;
  inspection_cost: number;
  inspection_interval_cycles: number;
}

export interface Constraints {
  max_maintenance_per_period: number | null;
  period_length_cycles: number;
  planning_horizon_cycles: number;
  blocked_periods: number[];
  min_lead_cycles: number;
}

export interface Plan {
  unit: number;
  current_cycle: number;
  predicted_rul: number;
  true_rul: number | null;
  risk: Risk;
  risk_level: RiskLevel;
  optimal_tau: number;
  scheduled_tau: number | null;
  scheduled_period: number | null;
  deferred: boolean;
  capacity_delay: number;
  p_fail_before_maintenance: number;
  expected_cost: number;
  expected_cycles: number;
  excess_cost: number;
  curve: { tau: number[]; excess_cost: number[]; p_fail: number[] };
}

export interface PolicyOutcome {
  failures: number;
  preventive_actions: number;
  total_cost: number;
  operating_cycles: number;
  cost_per_cycle: number;
  wasted_life_cycles: number;
}

export interface Savings {
  cost_per_cycle_reduction: number;
  relative_reduction: number;
  savings_over_backtest?: number;
  expected_savings?: number;
}

export interface ScheduleResult {
  schedule_id: number;
  subset: string;
  model: ModelName;
  solver: { method: string; status: string; objective: number };
  plans: Plan[];
  period_load: { period: number; start_cycle: number; count: number; blocked: boolean }[];
  n_deferred: number;
  cost_params: CostParams;
  constraints: Constraints & { max_maintenance_per_period: number };
  age_replacement: {
    optimal_age: number;
    optimal_cost_rate: number;
    failure_prob_at_optimal_age: number;
    run_to_failure_cost_rate: number;
    mean_life: number;
    curve: { age: number[]; cost_rate: number[] };
  };
  expected: Record<
    "predictive" | "fixed_age" | "run_to_failure",
    { expected_cost: number; expected_cycles: number; expected_failures: number; cost_per_cycle: number }
  > & { savings_vs_run_to_failure: Savings; savings_vs_fixed_age: Savings };
  backtest: {
    n_engines: number;
    policies: Record<"predictive" | "fixed_age" | "run_to_failure", PolicyOutcome>;
    savings_vs_run_to_failure: Savings;
    savings_vs_fixed_age: Savings;
  } | null;
}

export interface ModelReport {
  subset: string;
  trained_at: string;
  metrics: {
    validation: Record<ModelName, Metrics> & { n_engines: number };
    test: Record<ModelName, Metrics> & { n_engines: number };
    test_capped_truth: Record<ModelName, Metrics>;
    champion: ModelName;
    champion_rule: string;
  };
  config: Record<string, Record<string, unknown>>;
  preprocessor: {
    feature_cols: string[];
    dropped_cols: Record<string, string>;
    n_regimes: number;
    imputation_counts: Record<string, number>;
    missing_value_strategy: string;
    normalisation: string;
  };
  windows: Record<string, number>;
  lstm: {
    best_epoch: number;
    epochs_run: number;
    device: string;
    history: { train_loss: number[]; val_loss: number[]; val_rmse: number[]; lr: number[] };
  };
  lightgbm: { best_iteration: number; n_features: number; history: { train_rmse: number[]; val_rmse: number[] } };
  timings_s: Record<string, number>;
  split: Record<string, number>;
  validation_samples: { unit: number[]; cycle: number[]; true: number[]; lightgbm: number[]; lstm: number[] };
  test_predictions: { unit: number; last_cycle: number; true_rul: number; lightgbm: number; lstm: number }[];
  residuals: Record<
    ModelName,
    { bin: number; pred_low: number | null; pred_high: number | null; n: number; mean_residual: number; std_residual: number; p05: number; p95: number }[]
  >;
}

export interface GlobalShap {
  method: string;
  base_value: number;
  n_samples: number;
  by_sensor: { feature: string; importance: number; description: string }[];
  by_feature: { feature: string; importance: number }[];
}

export interface HistBin {
  bin_start: number;
  bin_end: number;
  bin_mid: number;
  count: number;
}

export interface Eda {
  subset: string;
  summary: {
    train_units: number;
    test_units: number;
    train_rows: number;
    test_rows: number;
    n_regimes: number;
    informative_sensors: string[];
    dropped_sensors: Record<string, string>;
  };
  sensor_descriptions: Record<string, string>;
  lifecycle: { histogram: HistBin[]; stats: Record<string, number> };
  rul: { train_histogram: HistBin[]; test_histogram: HistBin[]; test_stats: Record<string, number> };
  sensor_distributions: Record<string, HistBin[]>;
  correlation: { labels: string[]; matrix: number[][]; rul_correlation: { feature: string; corr: number }[] };
  degradation: ({ rul: number } & Record<string, number>)[];
  trends: Record<string, { cycle: number[] } & Record<string, number[]>>;
  operating_conditions: { regime: number; rows: number; settings: Record<string, number>; sensor_means: Record<string, number> }[];
  outliers: { feature: string; count: number; fraction: number; within_30_cycles_of_failure: number }[];
  missing: Record<string, { missing_by_column: Record<string, number>; issues: Issue[] }>;
  explanations: Record<string, string>;
}

export interface ScheduleHistoryItem {
  id: number;
  subset: string;
  model: string;
  created_at: string;
  savings_vs_run_to_failure: Savings | null;
  savings_vs_fixed_age: Savings | null;
}

// ---------------------------------------------------------------- endpoints
const q = (model?: ModelName | null) => (model ? `?model=${model}` : "");

export const api = {
  health: () => request<{ status: string; trained_subsets: string[]; training_in_progress: boolean }>("/api/health"),
  datasets: () => request<DatasetStatus[]>("/api/datasets"),
  download: (subsets: string[]) => request<Record<string, unknown>>("/api/datasets/download", json({ subsets })),
  quality: (subset: string) => request<Record<string, QualityReport>>(`/api/datasets/${subset}/quality`),
  upload: (subset: string, files: { train: File; test: File; rul: File }) => {
    const fd = new FormData();
    fd.append("train", files.train);
    fd.append("test", files.test);
    fd.append("rul", files.rul);
    return request<{ accepted: boolean; reports: Record<string, QualityReport> }>(
      `/api/datasets/${subset}/upload`,
      { method: "POST", body: fd },
    );
  },
  eda: (subset: string) => request<Eda>(`/api/eda/${subset}`),
  train: (subset: string) => request<{ run_id: number }>(`/api/training/${subset}`, { method: "POST" }),
  runs: (subset?: string) => request<TrainingRun[]>(`/api/training/runs${subset ? `?subset=${subset}` : ""}`),
  run: (id: number) => request<TrainingRun>(`/api/training/runs/${id}`),
  models: (subset: string) => request<ModelReport>(`/api/models/${subset}`),
  globalShap: (subset: string) => request<GlobalShap>(`/api/explain/${subset}/global`),
  fleet: (subset: string, model?: ModelName | null) => request<Fleet>(`/api/fleet/${subset}${q(model)}`),
  unit: (subset: string, unit: number, model?: ModelName | null) =>
    request<UnitDetail>(`/api/units/${subset}/${unit}${q(model)}`),
  schedule: (subset: string, body: { model?: ModelName | null; cost: CostParams; constraints: Constraints }) =>
    request<ScheduleResult>(`/api/schedule/${subset}`, json(body)),
  schedules: (subset: string) => request<ScheduleHistoryItem[]>(`/api/schedules?subset=${subset}`),
};
