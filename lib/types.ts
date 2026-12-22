export type CanonicalLabel = "helmet" | "no_helmet" | "person" | "unknown"
export type ComplianceStatus = "compliant" | "violation" | "pending_violation" | "helmet_only" | "no_person"
export type Severity = "high" | "medium" | "low"

export interface DetectionItem {
  track_id: number | null
  x1: number
  y1: number
  x2: number
  y2: number
  label: CanonicalLabel
  raw_label: string
  confidence: number
  in_zone: boolean
  zone_names: string[]
  compliance_status: ComplianceStatus | null
  associated_helmet_conf: number | null
  consecutive_violations: number
}

export interface FrameSummary {
  total_detections: number
  helmet_count: number
  no_helmet_count: number
  person_count: number
  active_tracks: number
  compliant_count: number
  pending_violations: number
  confirmed_violations: number
  compliance_rate: number | null
  status: ComplianceStatus
  alert_active: boolean
}

export interface LatencyBreakdown {
  preprocess_ms: number
  inference_ms: number
  tracking_ms: number
  compliance_ms: number
  total_ms: number
}

export interface IncidentRecord {
  id: number
  track_id: number | null
  camera_id: string
  zone_name: string
  severity: Severity
  confidence: number
  bbox: [number, number, number, number]
  consecutive_frames: number
  acknowledged: boolean
  notes: string | null
  created_at: string
}

export interface DetectionResponse {
  frame_id: number
  image_width: number
  image_height: number
  backend: string
  model_mode: string
  confidence_threshold: number
  iou_threshold: number
  detections: DetectionItem[]
  summary: FrameSummary
  new_incidents: IncidentRecord[]
  latency: LatencyBreakdown
}

export interface ZonePoint {
  x: number
  y: number
}

export interface ZoneRecord {
  id: number
  name: string
  points: ZonePoint[]
  enabled: boolean
  severity: Severity
  created_at: string
}

export interface HealthResponse {
  status: "ok" | "degraded"
  ready: boolean
  backend: string
  model_loaded: boolean
  model_mode: string
  class_names: Record<string, string>
  uptime_seconds: number
  notes: string | null
}

export interface TelemetryResponse {
  uptime_seconds: number
  total_frames: number
  dropped_frames: number
  total_detections: number
  total_violations_confirmed: number
  active_tracks: number
  current_fps: number
  latency_p50_ms: number
  latency_p95_ms: number
  latency_p99_ms: number
  latency_mean_ms: number
  backend: string
  recent_incidents_count: number
}

export interface EpochPoint {
  epoch: number
  time_sec: number
  train_box_loss: number
  train_cls_loss: number
  train_dfl_loss: number
  val_box_loss: number
  val_cls_loss: number
  val_dfl_loss: number
  precision: number
  recall: number
  f1: number
  map50: number
  map50_95: number
  lr: number
}

export interface BaselineReport {
  model_artifact: {
    weights_file: string
    weights_size_mb: number | null
    task: string
    classes: string[]
    class_count: number
    epochs_completed: number
    batch_size: number | null
    input_size: number | null
    close_mosaic_epoch: number
    total_train_time_sec: number
    source_dataset_path_hint: string
  }
  summary_metrics: {
    best_map50: { value: number; epoch: number }
    best_map50_95: { value: number; epoch: number }
    best_f1: { value: number; epoch: number }
    lowest_val_cls_loss: { value: number; epoch: number }
    final_epoch: EpochPoint
    cls_loss_overfit_ratio_final: number
  }
  confusion_matrix_audit: {
    class_name: string
    true_positives: number
    false_positives_background: number
    false_negatives: number
    total_val_ground_truth: number
    precision_at_eval_conf: number
    recall_at_eval_conf: number
    f1_at_eval_conf: number
  }
  engineering_findings: Array<{
    severity: "critical" | "high" | "medium"
    title: string
    detail: string
  }>
  epoch_history: EpochPoint[]
}

export interface BenchmarkEntry {
  backend: string
  model_path: string
  model_size_mb: number | null
  input_size: number
  warmup_runs: number
  timed_runs: number
  latency_mean_ms: number
  latency_p50_ms: number
  latency_p95_ms: number
  latency_p99_ms: number
  throughput_fps: number
}

export interface ModelInfoResponse {
  backend: string
  model_path: string
  model_mode: string
  class_names: Record<string, string>
  input_size: number
  default_conf_threshold: number
  default_iou_threshold: number
  violation_confirm_frames: number
  violation_clear_frames: number
  baseline_report: BaselineReport | null
  benchmark_report: {
    hardware: Record<string, string>
    benchmarks: BenchmarkEntry[]
  } | null
}
