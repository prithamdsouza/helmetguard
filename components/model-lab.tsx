"use client"

import { useState } from "react"
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts"
import { AlertCircle, CheckCircle2, ArrowUpRight } from "lucide-react"
import type { BaselineReport } from "@/lib/types"

interface ModelLabProps {
  report: BaselineReport
}

const ARTIFACT_GALLERY = [
  {
    id: "val",
    label: "Validation Mosaic",
    src: "/artifacts/val_batch0_pred.jpg",
    note: "Reveals stock product-photo domain bias on white backgrounds rather than crowded street scenes.",
  },
  {
    id: "cm",
    label: "Confusion Matrix",
    src: "/artifacts/confusion_matrix.png",
    note: "Raw counts over 41 ground-truth instances: 40 true positives, 9 background false positives, 1 miss.",
  },
  {
    id: "pr",
    label: "PR Curve",
    src: "/artifacts/BoxPR_curve.png",
    note: "Precision-recall envelope demonstrating strong recall prior to real-world domain shift.",
  },
  {
    id: "f1",
    label: "F1 vs Confidence",
    src: "/artifacts/BoxF1_curve.png",
    note: "Operating threshold sensitivity used to pick production confidence cutoffs.",
  },
  {
    id: "labels",
    label: "Label Distribution",
    src: "/artifacts/labels.jpg",
    note: "Bounding-box size and spatial anchor distribution of the baseline training split.",
  },
]

export default function ModelLab({ report }: ModelLabProps) {
  const [maxEpoch, setMaxEpoch] = useState(report.model_artifact.epochs_completed)
  const [selectedArtifact, setSelectedArtifact] = useState(ARTIFACT_GALLERY[0])

  const { summary_metrics: sm, confusion_matrix_audit: cm, model_artifact: ma } = report
  const slicedHistory = report.epoch_history.filter((pt) => pt.epoch <= maxEpoch)

  return (
    <div className="space-y-6 animate-enter">
      {/* Editorial Hero Strip */}
      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] gap-6 items-end">
        <div>
          <p className="text-[11px] tabular-mono uppercase tracking-widest text-[#1B56DB]">
            Verified Baseline Evaluation · {ma.weights_size_mb} MB Single-Class Artifact
          </p>
          <h2 className="font-editorial text-4xl sm:text-5xl tracking-tight mt-1.5 leading-[1.05]">
            Honest diagnostics from <span className="italic">actual training runs</span>.
          </h2>
          <p className="text-sm text-muted-foreground mt-3 max-w-xl leading-relaxed">
            Every chart, confusion count, and image below comes straight from the repository&apos;s real training CSV and validation plots—audited to expose domain shift and overfitting before deployment.
          </p>
        </div>

        <div className="grid grid-cols-2 gap-3">
          {[
            { label: "Peak mAP@50", value: `${(sm.best_map50.value * 100).toFixed(1)}%`, meta: `Epoch ${sm.best_map50.epoch}`, accent: "#E84C1E" },
            { label: "Peak mAP@50-95", value: `${(sm.best_map50_95.value * 100).toFixed(1)}%`, meta: `Epoch ${sm.best_map50_95.epoch}`, accent: "#0E7C55" },
            { label: "Best F1 Score", value: `${(sm.best_f1.value * 100).toFixed(1)}%`, meta: `Epoch ${sm.best_f1.epoch}`, accent: "#1B56DB" },
            { label: "Cls Loss Divergence", value: `${sm.cls_loss_overfit_ratio_final}×`, meta: `Val / Train @ Ep ${sm.final_epoch.epoch}`, accent: "#B45309" },
          ].map((stat) => (
            <div key={stat.label} className="porcelain-card rounded-2xl p-4">
              <p className="text-[10px] tabular-mono uppercase tracking-wider text-muted-foreground">
                {stat.label}
              </p>
              <p className="font-editorial text-4xl leading-none mt-1.5" style={{ color: stat.accent }}>
                {stat.value}
              </p>
              <p className="text-[11px] tabular-mono text-muted-foreground mt-1.5">{stat.meta}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Interactive Chart Scrubber */}
      <div className="porcelain-card rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className="text-xs font-semibold">Epoch Window</span>
          <span className="px-2.5 py-0.5 rounded-full bg-secondary tabular-mono text-xs">
            1 – {maxEpoch}
          </span>
        </div>
        <div className="flex-1 max-w-md flex items-center gap-3">
          <span className="text-[11px] tabular-mono text-muted-foreground">10</span>
          <input
            type="range"
            min={10}
            max={ma.epochs_completed}
            value={maxEpoch}
            onChange={(e) => setMaxEpoch(Number(e.target.value))}
            className="instrument-slider flex-1"
          />
          <span className="text-[11px] tabular-mono text-muted-foreground">{ma.epochs_completed}</span>
        </div>
        <p className="text-[11px] tabular-mono text-muted-foreground">
          Close-mosaic transition at epoch <span className="text-foreground font-semibold">{ma.close_mosaic_epoch}</span>
        </p>
      </div>

      {/* Learning Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="porcelain-card rounded-2xl p-5">
          <h3 className="text-sm font-semibold">Detection Quality Progression</h3>
          <p className="text-xs text-muted-foreground mb-4">mAP@50, mAP@50-95, and F1 across training epochs</p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={slicedHistory}>
                <defs>
                  <linearGradient id="mapGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#E84C1E" stopOpacity={0.18} />
                    <stop offset="95%" stopColor="#E84C1E" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#ECE8E0" />
                <XAxis dataKey="epoch" stroke="#7B8086" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#7B8086" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    border: "1px solid #DCD7CC",
                    borderRadius: "10px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Area type="monotone" dataKey="map50" name="mAP@50" stroke="#E84C1E" fill="url(#mapGrad)" strokeWidth={2} />
                <Line type="monotone" dataKey="map50_95" name="mAP@50-95" stroke="#0E7C55" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="f1" name="F1" stroke="#1B56DB" dot={false} strokeWidth={1.75} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="porcelain-card rounded-2xl p-5">
          <h3 className="text-sm font-semibold">Overfitting Signal (Train vs Val Cls Loss)</h3>
          <p className="text-xs text-muted-foreground mb-4">
            Validation classification loss bottoms at epoch {sm.lowest_val_cls_loss.epoch} ({sm.lowest_val_cls_loss.value})
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={slicedHistory}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ECE8E0" />
                <XAxis dataKey="epoch" stroke="#7B8086" fontSize={11} />
                <YAxis stroke="#7B8086" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    border: "1px solid #DCD7CC",
                    borderRadius: "10px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line type="monotone" dataKey="train_cls_loss" name="Train Cls" stroke="#0E7C55" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="val_cls_loss" name="Val Cls" stroke="#E84C1E" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="val_box_loss" name="Val Box" stroke="#1B56DB" dot={false} strokeWidth={1.5} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Real Artifact Gallery + Confusion Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] gap-5">
        <div className="porcelain-card rounded-2xl overflow-hidden">
          <div className="px-5 py-3.5 border-b border-border bg-[#FAF9F6] flex flex-wrap gap-1.5">
            {ARTIFACT_GALLERY.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setSelectedArtifact(item)}
                className={`px-3 py-1 rounded-full text-xs font-medium transition ${
                  selectedArtifact.id === item.id
                    ? "bg-[#111315] text-white"
                    : "bg-white border border-border text-muted-foreground hover:text-foreground"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
          <div className="bg-[#FAF9F6] p-4 flex items-center justify-center min-h-[340px]">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={selectedArtifact.src}
              alt={selectedArtifact.label}
              className="max-h-[360px] w-auto rounded-lg border border-border bg-white shadow-sm"
            />
          </div>
          <div className="px-5 py-3 border-t border-border flex items-center justify-between gap-4 text-xs">
            <p className="text-muted-foreground">{selectedArtifact.note}</p>
            <a
              href={selectedArtifact.src}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-[#1B56DB] font-medium shrink-0 hover:underline"
            >
              Open raw <ArrowUpRight className="w-3.5 h-3.5" />
            </a>
          </div>
        </div>

        {/* Confusion Counts + Audited Gaps */}
        <div className="space-y-4">
          <div className="porcelain-card rounded-2xl p-5">
            <h3 className="text-sm font-semibold">Confusion Matrix Audit</h3>
            <p className="text-xs text-muted-foreground mb-3">
              Class: <span className="tabular-mono text-foreground">{cm.class_name}</span> · {cm.total_val_ground_truth} val instances
            </p>
            <div className="grid grid-cols-3 gap-2.5 text-center">
              <div className="rounded-xl bg-[#ECFDF5] border border-[#0E7C55]/20 p-3">
                <p className="text-[10px] tabular-mono uppercase text-[#0E7C55]">TP</p>
                <p className="font-editorial text-4xl text-[#0E7C55] mt-1">{cm.true_positives}</p>
              </div>
              <div className="rounded-xl bg-[#FFF7ED] border border-[#B45309]/20 p-3">
                <p className="text-[10px] tabular-mono uppercase text-[#B45309]">FP (BG)</p>
                <p className="font-editorial text-4xl text-[#B45309] mt-1">{cm.false_positives_background}</p>
              </div>
              <div className="rounded-xl bg-[#FFF1EC] border border-[#E84C1E]/25 p-3">
                <p className="text-[10px] tabular-mono uppercase text-[#E84C1E]">FN</p>
                <p className="font-editorial text-4xl text-[#E84C1E] mt-1">{cm.false_negatives}</p>
              </div>
            </div>
            <div className="flex justify-between text-xs tabular-mono mt-3 pt-3 border-t border-border text-muted-foreground">
              <span>Precision <strong className="text-foreground">{(cm.precision_at_eval_conf * 100).toFixed(1)}%</strong></span>
              <span>Recall <strong className="text-foreground">{(cm.recall_at_eval_conf * 100).toFixed(1)}%</strong></span>
              <span>F1 <strong className="text-foreground">{(cm.f1_at_eval_conf * 100).toFixed(1)}%</strong></span>
            </div>
          </div>

          <div className="porcelain-card rounded-2xl p-5 space-y-2.5">
            <h3 className="text-sm font-semibold">Audited Gaps &amp; Remediations</h3>
            {report.engineering_findings.map((f) => (
              <div key={f.title} className="flex items-start gap-2.5 p-2.5 rounded-xl bg-input border border-border/70">
                {f.severity === "critical" ? (
                  <AlertCircle className="w-4 h-4 text-[#E84C1E] shrink-0 mt-0.5" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 text-[#0E7C55] shrink-0 mt-0.5" />
                )}
                <div>
                  <p className="text-xs font-semibold">{f.title}</p>
                  <p className="text-[11px] text-muted-foreground mt-0.5 leading-relaxed">{f.detail}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
