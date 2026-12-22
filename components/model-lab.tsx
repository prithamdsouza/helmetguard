"use client"

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts"
import { AlertCircle, CheckCircle2, FileBarChart2, Microscope } from "lucide-react"
import type { BaselineReport } from "@/lib/types"

interface ModelLabProps {
  report: BaselineReport
}

export default function ModelLab({ report }: ModelLabProps) {
  const { summary_metrics: sm, confusion_matrix_audit: cm, model_artifact: ma } = report

  const kpis = [
    {
      label: "PEAK mAP@50",
      value: `${(sm.best_map50.value * 100).toFixed(1)}%`,
      sub: `Epoch ${sm.best_map50.epoch}`,
    },
    {
      label: "PEAK mAP@50-95",
      value: `${(sm.best_map50_95.value * 100).toFixed(1)}%`,
      sub: `Epoch ${sm.best_map50_95.epoch}`,
    },
    {
      label: "BEST F1 SCORE",
      value: `${(sm.best_f1.value * 100).toFixed(1)}%`,
      sub: `Epoch ${sm.best_f1.epoch}`,
    },
    {
      label: "OVERFIT RATIO (CLS)",
      value: `${sm.cls_loss_overfit_ratio_final}×`,
      sub: `Val/Train loss @ Ep ${sm.final_epoch.epoch}`,
    },
  ]

  return (
    <div className="space-y-4 animate-rise">
      {/* Header strip */}
      <div className="panel-surface rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-amber-400 text-[11px] font-mono-tabular tracking-widest uppercase">
              <FileBarChart2 className="w-3.5 h-3.5" />
              Verified Baseline Training Audit
            </div>
            <h2 className="font-display text-3xl tracking-wider uppercase mt-1">
              Model Lab &amp; Error Diagnostics
            </h2>
            <p className="text-xs text-muted-foreground mt-1 max-w-2xl">
              Every curve and metric below is parsed directly from the repository&apos;s actual training CSV and confusion matrix — no synthetic benchmarks.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-[11px] font-mono-tabular">
            <span className="px-2.5 py-1 rounded bg-secondary border border-border">
              WEIGHTS: {ma.weights_size_mb ?? "—"} MB
            </span>
            <span className="px-2.5 py-1 rounded bg-secondary border border-border">
              IMGSZ: {ma.input_size ?? "—"}px
            </span>
            <span className="px-2.5 py-1 rounded bg-secondary border border-border">
              EPOCHS: {ma.epochs_completed}
            </span>
            <span className="px-2.5 py-1 rounded bg-secondary border border-border">
              CLASS: {ma.classes.join(", ")}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mt-5">
          {kpis.map((item) => (
            <div key={item.label} className="bg-background/70 border border-border rounded p-3.5">
              <p className="text-[10px] font-mono-tabular text-muted-foreground tracking-wider">
                {item.label}
              </p>
              <p className="text-2xl font-mono-tabular font-semibold text-foreground mt-1">
                {item.value}
              </p>
              <p className="text-[11px] text-amber-400/90 mt-0.5">{item.sub}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="panel-surface rounded-lg p-4">
          <h3 className="font-display text-lg tracking-wider uppercase mb-3">
            Detection Accuracy Progression (mAP &amp; F1)
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={report.epoch_history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f252e" />
                <XAxis dataKey="epoch" stroke="#7b8794" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#7b8794" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0e1115",
                    border: "1px solid #242b35",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line type="monotone" dataKey="map50" name="mAP@50" stroke="#f59e0b" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="map50_95" name="mAP@50-95" stroke="#10b981" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="f1" name="F1" stroke="#38bdf8" dot={false} strokeWidth={1.75} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-surface rounded-lg p-4">
          <h3 className="font-display text-lg tracking-wider uppercase mb-3">
            Classification Loss Divergence (Overfitting Check)
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={report.epoch_history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f252e" />
                <XAxis dataKey="epoch" stroke="#7b8794" fontSize={11} />
                <YAxis stroke="#7b8794" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0e1115",
                    border: "1px solid #242b35",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line type="monotone" dataKey="train_cls_loss" name="Train Cls Loss" stroke="#10b981" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="val_cls_loss" name="Val Cls Loss" stroke="#ef4444" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="val_box_loss" name="Val Box Loss" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Confusion matrix + audited engineering findings */}
      <div className="grid grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)] gap-4">
        <div className="panel-surface rounded-lg p-5">
          <h3 className="font-display text-lg tracking-wider uppercase mb-1">
            Confusion Matrix Audit
          </h3>
          <p className="text-[11px] text-muted-foreground mb-4">
            Class: <span className="font-mono-tabular text-foreground">{cm.class_name}</span> ({cm.total_val_ground_truth} val instances)
          </p>

          <div className="grid grid-cols-2 gap-2.5 text-center font-mono-tabular">
            <div className="p-4 rounded bg-emerald-500/10 border border-emerald-500/30">
              <p className="text-[10px] text-emerald-300 uppercase">True Positive</p>
              <p className="text-3xl font-semibold text-emerald-400 mt-1">{cm.true_positives}</p>
            </div>
            <div className="p-4 rounded bg-amber-500/10 border border-amber-500/30">
              <p className="text-[10px] text-amber-300 uppercase">False Positive</p>
              <p className="text-3xl font-semibold text-amber-400 mt-1">{cm.false_positives_background}</p>
            </div>
            <div className="p-4 rounded bg-red-500/10 border border-red-500/30">
              <p className="text-[10px] text-red-300 uppercase">False Negative</p>
              <p className="text-3xl font-semibold text-red-400 mt-1">{cm.false_negatives}</p>
            </div>
            <div className="p-4 rounded bg-secondary border border-border">
              <p className="text-[10px] text-muted-foreground uppercase">Recall / Prec</p>
              <p className="text-lg font-semibold text-foreground mt-2">
                {(cm.recall_at_eval_conf * 100).toFixed(1)}%
              </p>
              <p className="text-[11px] text-muted-foreground">
                P: {(cm.precision_at_eval_conf * 100).toFixed(1)}%
              </p>
            </div>
          </div>
        </div>

        <div className="panel-surface rounded-lg p-5">
          <div className="flex items-center gap-2 mb-3">
            <Microscope className="w-4 h-4 text-amber-400" />
            <h3 className="font-display text-lg tracking-wider uppercase">
              Audited Engineering Gaps &amp; Remediations
            </h3>
          </div>
          <div className="space-y-2.5">
            {report.engineering_findings.map((finding) => (
              <div
                key={finding.title}
                className="p-3 rounded bg-background/70 border border-border flex items-start gap-3"
              >
                {finding.severity === "critical" ? (
                  <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                )}
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-xs font-semibold text-foreground">{finding.title}</span>
                    <span
                      className={`text-[9px] font-mono-tabular uppercase px-1.5 py-0.5 rounded border ${
                        finding.severity === "critical"
                          ? "bg-red-500/10 text-red-400 border-red-500/30"
                          : finding.severity === "high"
                            ? "bg-amber-500/10 text-amber-300 border-amber-500/30"
                            : "bg-sky-500/10 text-sky-300 border-sky-500/30"
                      }`}
                    >
                      {finding.severity}
                    </span>
                  </div>
                  <p className="text-xs text-muted-foreground mt-1 leading-relaxed">
                    {finding.detail}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
