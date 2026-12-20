import React, { useRef, useState } from "react";
import {
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import {
  CheckCircle2,
  Download,
  FlaskConical,
  UploadCloud,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import { DfaGraph } from "../components/DfaGraph";
import { LiveStringTester } from "../components/LiveStringTester";
import type { BenchmarkResults, ExtractionShowcase } from "../types";
import { exportContainerPng, exportContainerSvg } from "../utils/exportPlot";

interface Props {
  benchmarks: BenchmarkResults | null;
  onBenchmarksUpdated: (data: BenchmarkResults) => void;
  darkMode: boolean;
}

const CLUSTER_COLORS = [
  "#6366f1",
  "#10b981",
  "#f59e0b",
  "#f43f5e",
  "#38bdf8",
  "#a855f7",
  "#ec4899",
  "#14b8a6",
  "#eab308",
  "#fb7185",
];

export const Module5ExtractionAnalysis: React.FC<Props> = ({
  benchmarks,
  onBenchmarksUpdated,
  darkMode,
}) => {
  const [liveShowcase, setLiveShowcase] = useState<ExtractionShowcase | null>(null);
  const [extracting, setExtracting] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [kOverride, setKOverride] = useState<string>("");

  const pcaPlotRef = useRef<HTMLDivElement>(null);
  const silPlotRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const showcase = liveShowcase || benchmarks?.sample_extraction || null;

  const handleUploadFile = async (file: File) => {
    setUploading(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.uploadBenchmarks(file);
      onBenchmarksUpdated(res.benchmarks);
      setLiveShowcase(null);
      setStatusMsg(
        `Uploaded ${res.filename} (${res.benchmarks.metadata.mode.toUpperCase()}, ${
          res.benchmarks.metadata.num_random_targets
        } targets). Dashboard refreshed!`
      );
    } catch (e: any) {
      setErrorMsg(e.message || "Failed to upload benchmark JSON");
    } finally {
      setUploading(false);
    }
  };

  const handleRunLiveExtraction = async () => {
    setExtracting(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const kVal = kOverride.trim() ? Number(kOverride) : null;
      const res = await api.runLiveExtraction({ epochs: 25, k: kVal, hidden_dim: 40 });
      setLiveShowcase(res);
      setStatusMsg(
        `Extracted ${res.extracted_dfa.num_states}-state DFA from trained RNN (k=${res.chosen_k}, fidelity ${(
          res.rnn_fidelity_standard * 100
        ).toFixed(1)}%).`
      );
    } catch (e: any) {
      setErrorMsg(e.message || "Live extraction failed");
    } finally {
      setExtracting(false);
    }
  };

  const cardClass = `rounded-xl border p-5 ${
    darkMode ? "border-slate-800 bg-slate-900/60" : "border-slate-200 bg-white shadow-sm"
  }`;

  const summary = benchmarks?.exact_recovery_summary;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
            Module 5 · Member 5
          </span>
          <h2 className="text-2xl font-bold tracking-tight mt-0.5">
            RNN-to-DFA Extraction, Equivalence & Final Analysis
          </h2>
          <p className={`text-sm mt-1 ${darkMode ? "text-slate-400" : "text-slate-600"}`}>
            Cluster RNN hidden states via K-Means, minimize the extracted DFA, verify exact product
            automaton equivalence, and import full 20-target Google Colab GPU results.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => exportContainerPng(pcaPlotRef.current, "hidden_state_clusters.png", darkMode)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium ${
              darkMode
                ? "border-slate-700 hover:bg-slate-800 text-slate-200"
                : "border-slate-300 hover:bg-slate-100 text-slate-700"
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            Download Plots (PNG)
          </button>
          <button
            type="button"
            onClick={() => exportContainerSvg(silPlotRef.current, "silhouette_sweep.svg")}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium ${
              darkMode
                ? "border-slate-700 hover:bg-slate-800 text-slate-200"
                : "border-slate-300 hover:bg-slate-100 text-slate-700"
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            Download Plots (SVG)
          </button>
        </div>
      </div>

      {/* Prominent Colab Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) handleUploadFile(f);
        }}
        className={`rounded-xl border-2 border-dashed p-5 transition ${
          dragOver
            ? "border-indigo-400 bg-indigo-500/10"
            : darkMode
            ? "border-slate-700 bg-slate-900/40"
            : "border-slate-300 bg-slate-50"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <div className="p-3 rounded-xl bg-indigo-500/15 text-indigo-400">
              <UploadCloud className="w-6 h-6" />
            </div>
            <div>
              <div className="text-sm font-semibold">
                Upload Colab GPU Results (.json)
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                Drag and drop <code>benchmark_results.json</code> from{" "}
                <code>colab/train_and_extract.ipynb</code> to replace local smoke data with the full
                20-target GPU evaluation.
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUploadFile(f);
              }}
            />
            <button
              type="button"
              disabled={uploading}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 px-4 py-2 text-xs font-semibold text-white"
            >
              <UploadCloud className="w-4 h-4" />
              {uploading ? "Uploading..." : "Upload Colab GPU Results (.json)"}
            </button>
          </div>
        </div>
        {statusMsg && (
          <div className="mt-3 rounded-lg bg-emerald-500/10 border border-emerald-500/30 px-3 py-2 text-xs text-emerald-400">
            {statusMsg}
          </div>
        )}
        {errorMsg && (
          <div className="mt-3 rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-400">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Exact Recovery Summary KPIs */}
      {summary && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className={cardClass}>
            <div className="text-xs text-slate-400">RPNI Exact Recovery</div>
            <div className="text-2xl font-bold font-mono mt-1 text-indigo-400">
              {(summary.rpni_exact_rate * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              Verified via product-automaton BFS
            </div>
          </div>
          <div className={cardClass}>
            <div className="text-xs text-slate-400">EDSM Exact Recovery</div>
            <div className="text-2xl font-bold font-mono mt-1 text-emerald-400">
              {(summary.edsm_exact_rate * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              Blue-fringe evidence scoring
            </div>
          </div>
          <div className={cardClass}>
            <div className="text-xs text-slate-400">Extracted DFA Closeness</div>
            <div className="text-2xl font-bold font-mono mt-1 text-amber-400">
              {(summary.avg_extracted_closeness_std * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              5× gen: {(summary.avg_extracted_closeness_5x * 100).toFixed(1)}% · Exact:{" "}
              {(summary.extracted_exact_rate * 100).toFixed(1)}%
            </div>
          </div>
          <div className={cardClass}>
            <div className="text-xs text-slate-400">RNN Fidelity & L* Bound</div>
            <div className="text-2xl font-bold font-mono mt-1 text-purple-400">
              {(summary.avg_extracted_fidelity * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              L* Exact Rate: {(summary.lstar_exact_rate * 100).toFixed(0)}%
            </div>
          </div>
        </div>
      )}

      {/* Live Extraction Bar */}
      <div className={cardClass}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold">
              Interactive RNN-to-DFA Extraction Inspector
            </h3>
            <p className="text-xs text-slate-400">
              Viewing{" "}
              <span className="text-indigo-400 font-mono">
                {liveShowcase ? "Live Module 1 Target" : "Benchmark Showcase Target"}
              </span>{" "}
              or train & extract from the active Module 1 dataset live.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <input
              type="number"
              min={2}
              max={30}
              value={kOverride}
              onChange={(e) => setKOverride(e.target.value)}
              placeholder="Auto k (silhouette)"
              className={`w-36 rounded-lg border px-2.5 py-1.5 text-xs font-mono outline-none ${
                darkMode
                  ? "border-slate-700 bg-slate-950 text-slate-100"
                  : "border-slate-300 bg-white text-slate-900"
              }`}
            />
            <button
              type="button"
              onClick={handleRunLiveExtraction}
              disabled={extracting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 px-3.5 py-2 text-xs font-semibold text-white"
            >
              <FlaskConical className="w-3.5 h-3.5" />
              {extracting ? "Training & Extracting..." : "Run Live RNN Extraction"}
            </button>
          </div>
        </div>
      </div>

      {/* Extraction Showcase */}
      {showcase && (
        <>
          {/* Verdict Banner */}
          <div
            className={`rounded-xl border p-4 flex flex-wrap items-center justify-between gap-4 ${
              showcase.exact_equivalent
                ? "border-emerald-500/40 bg-emerald-500/10"
                : "border-amber-500/40 bg-amber-500/10"
            }`}
          >
            <div className="flex items-center gap-3">
              {showcase.exact_equivalent ? (
                <CheckCircle2 className="w-6 h-6 text-emerald-400" />
              ) : (
                <XCircle className="w-6 h-6 text-amber-400" />
              )}
              <div>
                <div className="text-sm font-bold">
                  Exact Equivalence Check:{" "}
                  {showcase.exact_equivalent
                    ? "EQUIVALENT (100% Exact Target Recovery)"
                    : "NOT EQUIVALENT (Counterexample Found)"}
                </div>
                <div className="text-xs text-slate-300 font-mono mt-0.5">
                  Target: {showcase.target_dfa.num_states} states · Extracted:{" "}
                  {showcase.extracted_dfa.num_states} states (k={showcase.chosen_k}, silhouette=
                  {showcase.silhouette_score}) · Closeness:{" "}
                  {(showcase.acc_standard * 100).toFixed(1)}% std /{" "}
                  {(showcase.acc_5x * 100).toFixed(1)}% 5× · Fidelity:{" "}
                  {(showcase.rnn_fidelity_standard * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            {!showcase.exact_equivalent && showcase.counterexample !== null && (
              <div className="rounded-lg bg-slate-950/70 border border-amber-500/30 px-3 py-1.5 text-xs font-mono text-amber-300">
                Shortest Counterexample: "{showcase.counterexample === "" ? "ε" : showcase.counterexample}"
              </div>
            )}
          </div>

          {/* Side-by-Side DFAs */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            <DfaGraph
              title={`Target DFA (${showcase.target_name})`}
              nodes={showcase.target_dfa.nodes}
              edges={showcase.target_dfa.edges}
              height={360}
              darkMode={darkMode}
            />
            <DfaGraph
              title={`Extracted Minimal DFA (from RNN)`}
              nodes={showcase.extracted_dfa.nodes}
              edges={showcase.extracted_dfa.edges}
              height={360}
              darkMode={darkMode}
            />
          </div>

          {/* PCA Hidden State Clusters + Silhouette Sweep */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            <div ref={pcaPlotRef} className={cardClass}>
              <h3 className="text-sm font-semibold mb-3">
                RNN Hidden-State Clusters (2D PCA Projection, k={showcase.chosen_k})
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" stroke={darkMode ? "#1e293b" : "#e2e8f0"} />
                    <XAxis type="number" dataKey="x" name="PC1" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <YAxis type="number" dataKey="y" name="PC2" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <ZAxis range={[36, 36]} />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3" }}
                      contentStyle={{
                        backgroundColor: darkMode ? "#0f172a" : "#ffffff",
                        borderColor: darkMode ? "#334155" : "#cbd5e1",
                        fontSize: "12px",
                      }}
                    />
                    <Scatter name="Hidden States" data={showcase.cluster_points_2d}>
                      {showcase.cluster_points_2d.map((pt, idx) => (
                        <Cell
                          key={idx}
                          fill={CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]}
                        />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div ref={silPlotRef} className={cardClass}>
              <h3 className="text-sm font-semibold mb-3">
                K-Means Cluster Selection (Fidelity & Silhouette Sweep)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={showcase.k_sweep}>
                    <CartesianGrid strokeDasharray="3 3" stroke={darkMode ? "#1e293b" : "#e2e8f0"} />
                    <XAxis dataKey="k" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#94a3b8" }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: darkMode ? "#0f172a" : "#ffffff",
                        borderColor: darkMode ? "#334155" : "#cbd5e1",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Line
                      type="monotone"
                      dataKey="silhouette"
                      name="Silhouette Score"
                      stroke="#10b981"
                      strokeWidth={2.5}
                      dot={{ r: 3.5 }}
                    />
                    {showcase.k_sweep.some((pt) => pt.fidelity !== undefined) && (
                      <Line
                        type="monotone"
                        dataKey="fidelity"
                        name="RNN Fidelity"
                        stroke="#6366f1"
                        strokeWidth={2.5}
                        dot={{ r: 3.5 }}
                      />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Live Counterexample & Multi-Automata Tester */}
          <LiveStringTester
            darkMode={darkMode}
            counterexample={showcase.counterexample}
            title="Live Counterexample & Multi-Automata Trace Tester"
          />
        </>
      )}

      {/* Per-Target Evaluation Table */}
      {benchmarks && (
        <div className={cardClass}>
          <h3 className="text-sm font-semibold mb-3">
            Per-Target Evaluation Breakdown ({benchmarks.target_details.length} Targets @ Max
            Train Size)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left font-mono">
              <thead
                className={
                  darkMode
                    ? "text-slate-400 border-b border-slate-800"
                    : "text-slate-600 border-b border-slate-200"
                }
              >
                <tr>
                  <th className="py-2 pr-3">Target</th>
                  <th className="py-2 px-2">States</th>
                  <th className="py-2 px-2">RPNI Exact</th>
                  <th className="py-2 px-2">EDSM Exact</th>
                  <th className="py-2 px-2">RNN Std</th>
                  <th className="py-2 px-2">LSTM Std</th>
                  <th className="py-2 px-2">Trf Std</th>
                  <th className="py-2 px-2">Ext Closeness</th>
                  <th className="py-2 pl-2">L* MQ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {benchmarks.target_details.map((t) => (
                  <tr key={t.target_id}>
                    <td className="py-2 pr-3 font-sans font-medium">{t.name}</td>
                    <td className="py-2 px-2">{t.num_states}</td>
                    <td className="py-2 px-2">
                      {t.rpni_exact ? (
                        <span className="text-emerald-400">Yes ({t.rpni_states}s)</span>
                      ) : (
                        <span className="text-amber-400">
                          No ({(t.rpni_acc_std * 100).toFixed(0)}%)
                        </span>
                      )}
                    </td>
                    <td className="py-2 px-2">
                      {t.edsm_exact ? (
                        <span className="text-emerald-400">Yes ({t.edsm_states}s)</span>
                      ) : (
                        <span className="text-amber-400">
                          No ({(t.edsm_acc_std * 100).toFixed(0)}%)
                        </span>
                      )}
                    </td>
                    <td className="py-2 px-2">{(t.rnn_acc_std * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2">{(t.lstm_acc_std * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2">{(t.transformer_acc_std * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2 text-indigo-400">
                      {(t.extracted_acc_std * 100).toFixed(1)}% ({t.extracted_states}s)
                    </td>
                    <td className="py-2 pl-2 text-purple-400">{t.lstar_mq}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
