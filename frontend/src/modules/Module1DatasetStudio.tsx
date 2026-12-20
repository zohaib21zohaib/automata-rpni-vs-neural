import React, { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Database, RefreshCw, Sparkles } from "lucide-react";
import { api } from "../api";
import { DfaGraph } from "../components/DfaGraph";
import type { GenerateDatasetResponse } from "../types";

interface Props {
  datasetState: GenerateDatasetResponse | null;
  onDatasetGenerated: (data: GenerateDatasetResponse) => void;
  darkMode: boolean;
}

export const Module1DatasetStudio: React.FC<Props> = ({
  datasetState,
  onDatasetGenerated,
  darkMode,
}) => {
  const [targetType, setTargetType] = useState<string>("random");
  const [numStates, setNumStates] = useState<number>(8);
  const [trainSize, setTrainSize] = useState<number>(150);
  const [seed, setSeed] = useState<number>(42);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const handleGenerate = async (customSeed?: number) => {
    setLoading(true);
    setError(null);
    try {
      const s = customSeed ?? seed;
      const res = await api.generateDataset({
        target_type: targetType,
        num_states: numStates,
        train_size: trainSize,
        test_size: 300,
        seed: s,
      });
      onDatasetGenerated(res);
    } catch (e: any) {
      setError(e.message || "Failed to generate dataset");
    } finally {
      setLoading(false);
    }
  };

  const cardClass = `rounded-xl border p-5 ${
    darkMode ? "border-slate-800 bg-slate-900/60" : "border-slate-200 bg-white shadow-sm"
  }`;

  const stats = datasetState?.dataset_stats;
  const dfa = datasetState?.target_dfa;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
            Module 1 · Member 1
          </span>
          <h2 className="text-2xl font-bold tracking-tight mt-0.5">
            Dataset Studio & Target DFA Generator
          </h2>
          <p className={`text-sm mt-1 ${darkMode ? "text-slate-400" : "text-slate-600"}`}>
            Generate connected minimal DFAs (5–50 states) or counting/parity targets with disjoint
            Abbadingo training sets and 2× / 5× length-generalization test suites.
          </p>
        </div>
      </div>

      {/* Controls */}
      <div className={cardClass}>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1.5">
              Target Automaton Type
            </label>
            <select
              value={targetType}
              onChange={(e) => setTargetType(e.target.value)}
              className={`w-full rounded-lg border px-3 py-2 text-sm outline-none ${
                darkMode
                  ? "border-slate-700 bg-slate-950 text-slate-100"
                  : "border-slate-300 bg-white text-slate-900"
              }`}
            >
              <option value="random">Random Minimal DFA (5–50)</option>
              <option value="parity-2">Parity-2 (Even 1s)</option>
              <option value="mod-3">Mod-3 Counting (1s % 3 == 0)</option>
              <option value="mod-5">Mod-5 Counting (1s % 5 == 0)</option>
              <option value="even-0-odd-1">Even-0s & Odd-1s (4-state)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1.5">
              DFA States:{" "}
              <span className="text-indigo-400 font-mono">
                {targetType === "random"
                  ? numStates
                  : targetType === "parity-2"
                  ? "2 (fixed)"
                  : targetType === "mod-3"
                  ? "3 (fixed)"
                  : targetType === "mod-5"
                  ? "5 (fixed)"
                  : "4 (fixed)"}
              </span>
            </label>
            <input
              type="range"
              min={5}
              max={50}
              value={numStates}
              disabled={targetType !== "random"}
              onChange={(e) => setNumStates(Number(e.target.value))}
              className="w-full accent-indigo-500 disabled:opacity-40"
            />
            <div className="flex justify-between text-[10px] text-slate-500 font-mono">
              <span>5</span>
              <span>25</span>
              <span>50</span>
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1.5">
              Abbadingo Train Size: <span className="text-emerald-400 font-mono">{trainSize}</span>
            </label>
            <select
              value={trainSize}
              onChange={(e) => setTrainSize(Number(e.target.value))}
              className={`w-full rounded-lg border px-3 py-2 text-sm outline-none ${
                darkMode
                  ? "border-slate-700 bg-slate-950 text-slate-100"
                  : "border-slate-300 bg-white text-slate-900"
              }`}
            >
              <option value={50}>50 strings</option>
              <option value={100}>100 strings</option>
              <option value={150}>150 strings</option>
              <option value={250}>250 strings</option>
              <option value={500}>500 strings</option>
              <option value={1000}>1000 strings</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1.5">
              Random Seed
            </label>
            <div className="flex gap-2">
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className={`w-full rounded-lg border px-3 py-2 text-sm font-mono outline-none ${
                  darkMode
                    ? "border-slate-700 bg-slate-950 text-slate-100"
                    : "border-slate-300 bg-white text-slate-900"
                }`}
              />
              <button
                type="button"
                onClick={() => {
                  const next = Math.floor(Math.random() * 9000) + 100;
                  setSeed(next);
                  handleGenerate(next);
                }}
                className={`px-2.5 rounded-lg border text-xs ${
                  darkMode
                    ? "border-slate-700 hover:bg-slate-800 text-slate-300"
                    : "border-slate-300 hover:bg-slate-100 text-slate-700"
                }`}
                title="Randomize seed and generate"
              >
                <RefreshCw className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div>
            <button
              type="button"
              onClick={() => handleGenerate()}
              disabled={loading}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 px-4 py-2.5 text-sm font-semibold text-white transition"
            >
              <Sparkles className="w-4 h-4" />
              {loading ? "Generating..." : "Generate Target & Split"}
            </button>
          </div>
        </div>
        {error && (
          <div className="mt-3 rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-400">
            {error}
          </div>
        )}
      </div>

      {/* Stats KPIs */}
      {stats && dfa && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className={cardClass}>
              <div className="text-xs text-slate-400">Target Minimal States</div>
              <div className="text-2xl font-bold font-mono mt-1 text-indigo-400">
                {dfa.num_states}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                {dfa.accept_states.length} accepting · alphabet {"{0,1}"}
              </div>
            </div>
            <div className={cardClass}>
              <div className="text-xs text-slate-400">Abbadingo Train Set</div>
              <div className="text-2xl font-bold font-mono mt-1 text-emerald-400">
                {stats.train.total}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                +{stats.train.positive} (
                {stats.train.total
                  ? Math.round((stats.train.positive / stats.train.total) * 100)
                  : 0}
                %) / -{stats.train.negative} · len ≤ {stats.max_train_len}
              </div>
            </div>
            <div className={cardClass}>
              <div className="text-xs text-slate-400">2× Length Test Split</div>
              <div className="text-2xl font-bold font-mono mt-1 text-amber-400">
                {stats.test_2x.total}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                len {stats.test_2x.min_len}–{stats.test_2x.max_len} (≥ 2× train max)
              </div>
            </div>
            <div className={cardClass}>
              <div className="text-xs text-slate-400">5× Length Test Split</div>
              <div className="text-2xl font-bold font-mono mt-1 text-rose-400">
                {stats.test_5x.total}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                len {stats.test_5x.min_len}–{stats.test_5x.max_len} (≥ 5× train max)
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-7">
              <DfaGraph
                title={`Target DFA: ${dfa.name}`}
                nodes={dfa.nodes}
                edges={dfa.edges}
                height={400}
                darkMode={darkMode}
              />
            </div>

            <div className="xl:col-span-5 space-y-6">
              <div className={cardClass}>
                <div className="flex items-center gap-2 mb-3">
                  <Database className="w-4 h-4 text-indigo-400" />
                  <h3 className="text-sm font-semibold">
                    String Length Distribution (Train vs 2× vs 5×)
                  </h3>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={stats.length_histogram}>
                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke={darkMode ? "#1e293b" : "#e2e8f0"}
                      />
                      <XAxis
                        dataKey="length"
                        tick={{ fontSize: 11, fill: "#94a3b8" }}
                      />
                      <YAxis tick={{ fontSize: 11, fill: "#94a3b8" }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: darkMode ? "#0f172a" : "#ffffff",
                          borderColor: darkMode ? "#334155" : "#cbd5e1",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="train" name="Train" fill="#6366f1" />
                      <Bar dataKey="test_standard" name="Test Std" fill="#10b981" />
                      <Bar dataKey="test_2x" name="Test 2x" fill="#f59e0b" />
                      <Bar dataKey="test_5x" name="Test 5x" fill="#f43f5e" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className={cardClass}>
                <h3 className="text-sm font-semibold mb-3">Sample Labelled Training Strings</h3>
                <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                  <div>
                    <div className="text-emerald-400 font-semibold mb-1.5">
                      Positive (S+)
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {stats.sample_positive.map((s, idx) => (
                        <span
                          key={idx}
                          className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                        >
                          {s === "" ? "ε" : s}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div>
                    <div className="text-rose-400 font-semibold mb-1.5">
                      Negative (S−)
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {stats.sample_negative.map((s, idx) => (
                        <span
                          key={idx}
                          className="px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/30"
                        >
                          {s === "" ? "ε" : s}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
