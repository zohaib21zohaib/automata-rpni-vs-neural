import React, { useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Cpu, Download, Image as ImageIcon, Layers, TrendingUp } from "lucide-react";
import type { BenchmarkResults } from "../types";
import { exportContainerPng, exportContainerSvg } from "../utils/exportPlot";

interface Props {
  benchmarks: BenchmarkResults | null;
  darkMode: boolean;
}

export const Module4NeuralBenchmarks: React.FC<Props> = ({ benchmarks, darkMode }) => {
  const [splitView, setSplitView] = useState<"std" | "2x" | "5x">("std");
  const scalingRef = useRef<HTMLDivElement>(null);
  const lengthRef = useRef<HTMLDivElement>(null);
  const parityRef = useRef<HTMLDivElement>(null);

  const cardClass = `rounded-xl border p-5 ${
    darkMode ? "border-slate-800 bg-slate-900/60" : "border-slate-200 bg-white shadow-sm"
  }`;

  if (!benchmarks) {
    return (
      <div className={cardClass}>
        <p className="text-sm text-slate-400">
          Loading benchmark data from <code>backend/data/benchmark_results.json</code>...
        </p>
      </div>
    );
  }

  const { metadata, scaling_curves, length_generalization_summary, parity_benchmarks } =
    benchmarks;

  const scalingChartData = scaling_curves.map((pt) => {
    const suffix = splitView === "std" ? "acc_std" : splitView === "2x" ? "acc_2x" : "acc_5x";
    return {
      train_size: pt.train_size,
      RPNI: +((pt as any)[`rpni_${suffix}`] * 100).toFixed(1),
      EDSM: +((pt as any)[`edsm_${suffix}`] * 100).toFixed(1),
      RNN: +((pt as any)[`rnn_${suffix}`] * 100).toFixed(1),
      LSTM: +((pt as any)[`lstm_${suffix}`] * 100).toFixed(1),
      Transformer: +((pt as any)[`transformer_${suffix}`] * 100).toFixed(1),
      "L* Oracle": +(pt.lstar_acc_std * 100).toFixed(1),
    };
  });

  const lengthChartData = length_generalization_summary.map((row) => ({
    model: row.model,
    Standard: +(row.standard * 100).toFixed(1),
    "2x Length": +(row.len_2x * 100).toFixed(1),
    "5x Length": +(row.len_5x * 100).toFixed(1),
  }));

  const parityChartData = parity_benchmarks.map((p) => ({
    name: p.name.replace(/\s*\(.*?\)/g, ""),
    RPNI_5x: +(p.rpni.acc_5x * 100).toFixed(1),
    EDSM_5x: +(p.edsm.acc_5x * 100).toFixed(1),
    RNN_5x: +(p.rnn.acc_5x * 100).toFixed(1),
    LSTM_5x: +(p.lstm.acc_5x * 100).toFixed(1),
    Transformer_5x: +(p.transformer.acc_5x * 100).toFixed(1),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
            Module 4 · Member 4
          </span>
          <h2 className="text-2xl font-bold tracking-tight mt-0.5">
            Neural Sequence Models & Length Generalization
          </h2>
          <p className={`text-sm mt-1 ${darkMode ? "text-slate-400" : "text-slate-600"}`}>
            PyTorch Vanilla RNN, LSTM, and Transformer Encoder evaluated on identical Abbadingo
            splits across {metadata.num_random_targets} targets ({metadata.state_range[0]}–
            {metadata.state_range[1]} states).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`px-3 py-1.5 rounded-full text-xs font-mono border ${
              metadata.mode === "full"
                ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
                : "bg-amber-500/15 text-amber-400 border-amber-500/30"
            }`}
          >
            {metadata.mode === "full" ? "FULL 20-TARGET GPU RUN" : "LOCAL SMOKE RUN"} ·{" "}
            {metadata.device.toUpperCase()} ({metadata.epochs} epochs)
          </span>
        </div>
      </div>

      {/* Scaling Curve Card */}
      <div ref={scalingRef} className={cardClass}>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-indigo-400" />
            <h3 className="text-sm font-semibold">
              Test Accuracy vs Training Size (5 Models + L* Upper Bound)
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-slate-700 p-0.5 text-xs">
              {[
                { id: "std", label: "Standard Test" },
                { id: "2x", label: "2× Length" },
                { id: "5x", label: "5× Length" },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setSplitView(tab.id as "std" | "2x" | "5x")}
                  className={`px-3 py-1 rounded-md font-medium transition ${
                    splitView === tab.id
                      ? "bg-indigo-600 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() =>
                exportContainerPng(scalingRef.current, `scaling_curve_${splitView}.png`, darkMode)
              }
              className="p-1.5 rounded-md border border-slate-700 hover:bg-slate-800 text-slate-400 hover:text-slate-200"
              title="Download PNG"
            >
              <ImageIcon className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() =>
                exportContainerSvg(scalingRef.current, `scaling_curve_${splitView}.svg`, darkMode)
              }
              className="p-1.5 rounded-md border border-slate-700 hover:bg-slate-800 text-slate-400 hover:text-slate-200"
              title="Download SVG"
            >
              <Download className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={scalingChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke={darkMode ? "#1e293b" : "#e2e8f0"} />
              <XAxis
                dataKey="train_size"
                tick={{ fontSize: 11, fill: "#94a3b8" }}
                label={{
                  value: "Training Set Size (# strings)",
                  position: "insideBottom",
                  offset: -2,
                  fill: "#94a3b8",
                  fontSize: 11,
                }}
              />
              <YAxis
                domain={[(dataMin: number) => Math.max(0, Math.floor((dataMin - 5) / 5) * 5), 102]}
                tick={{ fontSize: 11, fill: "#94a3b8" }}
                unit="%"
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: darkMode ? "#0f172a" : "#ffffff",
                  borderColor: darkMode ? "#334155" : "#cbd5e1",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
              <Line type="monotone" dataKey="RPNI" stroke="#6366f1" strokeWidth={2.5} dot={{ r: 4 }} />
              <Line type="monotone" dataKey="EDSM" stroke="#10b981" strokeWidth={2.5} dot={{ r: 4 }} />
              <Line type="monotone" dataKey="RNN" stroke="#f59e0b" strokeWidth={2} dot={{ r: 3.5 }} />
              <Line type="monotone" dataKey="LSTM" stroke="#38bdf8" strokeWidth={2} dot={{ r: 3.5 }} />
              <Line type="monotone" dataKey="Transformer" stroke="#f43f5e" strokeWidth={2} dot={{ r: 3.5 }} />
              <Line
                type="monotone"
                dataKey="L* Oracle"
                stroke="#a855f7"
                strokeDasharray="5 5"
                strokeWidth={1.8}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Length Generalization + Parity Failure */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div ref={lengthRef} className={cardClass}>
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-amber-400" />
              <h3 className="text-sm font-semibold">
                2× & 5× Length Generalization Breakdown (Max Train Size:{" "}
                {Math.max(...metadata.train_sizes)})
              </h3>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() =>
                  exportContainerPng(lengthRef.current, "length_generalization.png", darkMode)
                }
                className="p-1.5 rounded-md border border-slate-700 hover:bg-slate-800 text-slate-400 hover:text-slate-200"
                title="Download PNG"
              >
                <ImageIcon className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() =>
                  exportContainerSvg(lengthRef.current, "length_generalization.svg", darkMode)
                }
                className="p-1.5 rounded-md border border-slate-700 hover:bg-slate-800 text-slate-400 hover:text-slate-200"
                title="Download SVG"
              >
                <Download className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={lengthChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke={darkMode ? "#1e293b" : "#e2e8f0"} />
                <XAxis dataKey="model" tick={{ fontSize: 10, fill: "#94a3b8" }} />
                <YAxis domain={[0, 105]} tick={{ fontSize: 11, fill: "#94a3b8" }} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: darkMode ? "#0f172a" : "#ffffff",
                    borderColor: darkMode ? "#334155" : "#cbd5e1",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="Standard" fill="#6366f1" radius={[3, 3, 0, 0]} />
                <Bar dataKey="2x Length" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="5x Length" fill="#f43f5e" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div ref={parityRef} className={cardClass}>
          <div className="flex items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-rose-400" />
              <h3 className="text-sm font-semibold">
                Stretch Goal: Counting / Parity 5× Length Generalization (%)
              </h3>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() =>
                  exportContainerPng(parityRef.current, "parity_5x_generalization.png", darkMode)
                }
                className="p-1.5 rounded-md border border-slate-700 hover:bg-slate-800 text-slate-400 hover:text-slate-200"
                title="Download PNG"
              >
                <ImageIcon className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() =>
                  exportContainerSvg(parityRef.current, "parity_5x_generalization.svg", darkMode)
                }
                className="p-1.5 rounded-md border border-slate-700 hover:bg-slate-800 text-slate-400 hover:text-slate-200"
                title="Download SVG"
              >
                <Download className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={parityChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke={darkMode ? "#1e293b" : "#e2e8f0"} />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                <YAxis domain={[0, 105]} tick={{ fontSize: 11, fill: "#94a3b8" }} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: darkMode ? "#0f172a" : "#ffffff",
                    borderColor: darkMode ? "#334155" : "#cbd5e1",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="RPNI_5x" name="RPNI (5x)" fill="#6366f1" radius={[3, 3, 0, 0]} />
                <Bar dataKey="EDSM_5x" name="EDSM (5x)" fill="#10b981" radius={[3, 3, 0, 0]} />
                <Bar dataKey="RNN_5x" name="RNN (5x)" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="LSTM_5x" name="LSTM (5x)" fill="#38bdf8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Transformer_5x" name="Transformer (5x)" fill="#f43f5e" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Parity Detail Table */}
      <div className={cardClass}>
        <h3 className="text-sm font-semibold mb-3">
          Counting & Parity Target Comparison (Standard vs 2× vs 5×)
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left font-mono">
            <thead className={darkMode ? "text-slate-400 border-b border-slate-800" : "text-slate-600 border-b border-slate-200"}>
              <tr>
                <th className="py-2 pr-4">Target</th>
                <th className="py-2 px-3">RPNI (Std / 5×)</th>
                <th className="py-2 px-3">EDSM (Std / 5×)</th>
                <th className="py-2 px-3">RNN (Std / 5×)</th>
                <th className="py-2 px-3">LSTM (Std / 5×)</th>
                <th className="py-2 px-3">Transformer (Std / 5×)</th>
                <th className="py-2 pl-3">L* Queries</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {parity_benchmarks.map((row) => (
                <tr key={row.variant}>
                  <td className="py-2.5 pr-4 font-semibold font-sans">{row.name}</td>
                  <td className="py-2.5 px-3 text-indigo-400">
                    {(row.rpni.acc_std * 100).toFixed(1)}% / {(row.rpni.acc_5x * 100).toFixed(1)}%
                    {row.rpni.exact ? " ✓" : ""}
                  </td>
                  <td className="py-2.5 px-3 text-emerald-400">
                    {(row.edsm.acc_std * 100).toFixed(1)}% / {(row.edsm.acc_5x * 100).toFixed(1)}%
                    {row.edsm.exact ? " ✓" : ""}
                  </td>
                  <td className="py-2.5 px-3 text-amber-400">
                    {(row.rnn.acc_std * 100).toFixed(1)}% / {(row.rnn.acc_5x * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-3 text-sky-400">
                    {(row.lstm.acc_std * 100).toFixed(1)}% / {(row.lstm.acc_5x * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-3 text-rose-400">
                    {(row.transformer.acc_std * 100).toFixed(1)}% /{" "}
                    {(row.transformer.acc_5x * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 pl-3 text-purple-400">
                    {row.lstar.membership_queries} MQ (100%)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
