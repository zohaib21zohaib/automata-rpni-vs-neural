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
import { CheckCircle2, GitCompare, Play, XCircle } from "lucide-react";
import { api } from "../api";
import { DfaGraph } from "../components/DfaGraph";
import { LiveStringTester } from "../components/LiveStringTester";
import type { EDSMResponse } from "../types";

interface Props {
  edsmState: EDSMResponse | null;
  onEdsmComplete: (res: EDSMResponse) => void;
  darkMode: boolean;
}

export const Module3EdsmComparison: React.FC<Props> = ({
  edsmState,
  onEdsmComplete,
  darkMode,
}) => {
  const [includeLstar, setIncludeLstar] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [graphTab, setGraphTab] = useState<"edsm" | "rpni" | "target" | "step">("edsm");
  const [selectedStepIdx, setSelectedStepIdx] = useState(0);

  const handleRunEdsm = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.runEDSM(includeLstar);
      onEdsmComplete(res);
      setSelectedStepIdx(Math.max(0, (res.edsm.trace?.length || 1) - 1));
      setGraphTab("edsm");
    } catch (e: any) {
      setError(e.message || "Failed to execute EDSM");
    } finally {
      setLoading(false);
    }
  };

  const cardClass = `rounded-xl border p-5 ${
    darkMode ? "border-slate-800 bg-slate-900/60" : "border-slate-200 bg-white shadow-sm"
  }`;

  const chartData = edsmState
    ? [
        {
          split: "Standard Test",
          RPNI: +(edsmState.rpni.acc_standard * 100).toFixed(1),
          EDSM: +(edsmState.edsm.acc_standard * 100).toFixed(1),
          ...(edsmState.lstar ? { "L* Oracle": 100 } : {}),
        },
        {
          split: "2x Length",
          RPNI: +(edsmState.rpni.acc_2x * 100).toFixed(1),
          EDSM: +(edsmState.edsm.acc_2x * 100).toFixed(1),
          ...(edsmState.lstar ? { "L* Oracle": 100 } : {}),
        },
        {
          split: "5x Length",
          RPNI: +(edsmState.rpni.acc_5x * 100).toFixed(1),
          EDSM: +(edsmState.edsm.acc_5x * 100).toFixed(1),
          ...(edsmState.lstar ? { "L* Oracle": 100 } : {}),
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
            Module 3 · Member 3
          </span>
          <h2 className="text-2xl font-bold tracking-tight mt-0.5">
            EDSM (Blue-Fringe) vs RPNI Comparison
          </h2>
          <p className={`text-sm mt-1 ${darkMode ? "text-slate-400" : "text-slate-600"}`}>
            Evidence-Driven State Merging scores every candidate Red–Blue merge by matched labelled
            overlap, beating canonical RPNI order on larger DFAs.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <label className="inline-flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
            <input
              type="checkbox"
              checked={includeLstar}
              onChange={(e) => setIncludeLstar(e.target.checked)}
              className="accent-indigo-500 rounded"
            />
            Include Angluin L* Upper Bound
          </label>
          <button
            type="button"
            onClick={handleRunEdsm}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 px-4 py-2.5 text-sm font-semibold text-white transition"
          >
            <Play className="w-4 h-4" />
            {loading ? "Running EDSM..." : "Run EDSM vs RPNI"}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-4 py-3 text-sm text-rose-400">
          {error}
        </div>
      )}

      {!edsmState && (
        <div className={`${cardClass} text-center py-12`}>
          <p className="text-slate-400 text-sm">
            Click <strong>Run EDSM vs RPNI</strong> to compare Blue-Fringe evidence merging against
            canonical RPNI on the active Module 1 dataset.
          </p>
        </div>
      )}

      {edsmState && (
        <>
          {/* Side-by-side comparison cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className={cardClass}>
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Canonical RPNI
                </span>
                {edsmState.rpni.exact_equivalent ? (
                  <span className="inline-flex items-center gap-1 text-xs text-emerald-400 font-semibold">
                    <CheckCircle2 className="w-3.5 h-3.5" /> Exact Match
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-xs text-amber-400 font-semibold">
                    <XCircle className="w-3.5 h-3.5" /> Non-Exact
                  </span>
                )}
              </div>
              <div className="mt-3 grid grid-cols-2 gap-2 text-xs font-mono">
                <div>
                  <div className="text-slate-500">Learned States</div>
                  <div className="text-lg font-bold">
                    {edsmState.rpni.states}{" "}
                    <span className="text-xs text-slate-500">
                      / {edsmState.rpni.target_states}
                    </span>
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Std Accuracy</div>
                  <div className="text-lg font-bold text-indigo-400">
                    {(edsmState.rpni.acc_standard * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Merges / Tried</div>
                  <div>
                    {edsmState.rpni.merges_accepted} / {edsmState.rpni.merge_attempts}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Runtime</div>
                  <div>{edsmState.rpni.runtime_ms} ms</div>
                </div>
              </div>
              {!edsmState.rpni.exact_equivalent && edsmState.rpni.counterexample !== null && (
                <div className="mt-2 text-[11px] font-mono text-amber-400">
                  CE: "{edsmState.rpni.counterexample || "ε"}"
                </div>
              )}
            </div>

            <div className={cardClass}>
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                  Blue-Fringe EDSM
                </span>
                {edsmState.edsm.exact_equivalent ? (
                  <span className="inline-flex items-center gap-1 text-xs text-emerald-400 font-semibold">
                    <CheckCircle2 className="w-3.5 h-3.5" /> Exact Match
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-xs text-amber-400 font-semibold">
                    <XCircle className="w-3.5 h-3.5" /> Non-Exact
                  </span>
                )}
              </div>
              <div className="mt-3 grid grid-cols-2 gap-2 text-xs font-mono">
                <div>
                  <div className="text-slate-500">Learned States</div>
                  <div className="text-lg font-bold">
                    {edsmState.edsm.states}{" "}
                    <span className="text-xs text-slate-500">
                      / {edsmState.edsm.target_states}
                    </span>
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Std Accuracy</div>
                  <div className="text-lg font-bold text-emerald-400">
                    {(edsmState.edsm.acc_standard * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Merges / Tried</div>
                  <div>
                    {edsmState.edsm.merges_accepted} / {edsmState.edsm.merge_attempts}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Runtime</div>
                  <div>{edsmState.edsm.runtime_ms} ms</div>
                </div>
              </div>
              {!edsmState.edsm.exact_equivalent && edsmState.edsm.counterexample !== null && (
                <div className="mt-2 text-[11px] font-mono text-amber-400">
                  CE: "{edsmState.edsm.counterexample || "ε"}"
                </div>
              )}
            </div>

            <div className={cardClass}>
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-amber-400">
                  Angluin L* (Active Upper Bound)
                </span>
                {edsmState.lstar?.exact_equivalent && (
                  <span className="inline-flex items-center gap-1 text-xs text-emerald-400 font-semibold">
                    <CheckCircle2 className="w-3.5 h-3.5" /> 100% Oracle
                  </span>
                )}
              </div>
              {edsmState.lstar ? (
                <div className="mt-3 grid grid-cols-2 gap-2 text-xs font-mono">
                  <div>
                    <div className="text-slate-500">States</div>
                    <div className="text-lg font-bold text-amber-400">
                      {edsmState.lstar.states}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Membership Qs</div>
                    <div className="text-lg font-bold">
                      {edsmState.lstar.membership_queries}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Equiv Queries</div>
                    <div>{edsmState.lstar.equivalence_queries}</div>
                  </div>
                  <div>
                    <div className="text-slate-500">Runtime</div>
                    <div>{edsmState.lstar.runtime_ms} ms</div>
                  </div>
                </div>
              ) : (
                <div className="text-xs text-slate-500 mt-4">
                  Enable "Include Angluin L* Upper Bound" and re-run to inspect oracle query counts.
                </div>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-5 space-y-6">
              <div className={cardClass}>
                <div className="flex items-center gap-2 mb-3">
                  <GitCompare className="w-4 h-4 text-emerald-400" />
                  <h3 className="text-sm font-semibold">
                    RPNI vs EDSM Accuracy Across Splits (%)
                  </h3>
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData}>
                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke={darkMode ? "#1e293b" : "#e2e8f0"}
                      />
                      <XAxis dataKey="split" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#94a3b8" }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: darkMode ? "#0f172a" : "#ffffff",
                          borderColor: darkMode ? "#334155" : "#cbd5e1",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="RPNI" fill="#6366f1" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="EDSM" fill="#10b981" radius={[4, 4, 0, 0]} />
                      {edsmState.lstar && (
                        <Bar dataKey="L* Oracle" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                      )}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className={cardClass}>
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-sm font-semibold">Blue-Fringe Evidence Score Log</h3>
                  <span className="text-[10px] text-slate-500">Click step to inspect</span>
                </div>
                <div className="max-h-60 overflow-y-auto space-y-2 pr-1 text-xs font-mono">
                  {(edsmState.edsm.trace || []).map((step, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() => {
                        setSelectedStepIdx(i);
                        setGraphTab("step");
                      }}
                      className={`w-full text-left rounded-lg p-2.5 border transition ${
                        graphTab === "step" && selectedStepIdx === i
                          ? "border-emerald-500 bg-emerald-500/10"
                          : darkMode
                          ? "border-slate-800 bg-slate-950/60 hover:bg-slate-800/60"
                          : "border-slate-200 bg-slate-50 hover:bg-slate-100"
                      }`}
                    >
                      <div className="flex justify-between text-[11px]">
                        <span
                          className={
                            step.action === "merge_accepted"
                              ? "text-emerald-400 font-semibold"
                              : step.action === "promote"
                              ? "text-sky-400 font-semibold"
                              : "text-slate-400"
                          }
                        >
                          Step {step.step}: {step.action}
                        </span>
                        {step.best_score !== null && (
                          <span className="text-amber-400">evidence={step.best_score}</span>
                        )}
                      </div>
                      <div className="text-slate-400 mt-1 text-[11px]">{step.message}</div>
                      {step.top_candidates && step.top_candidates.length > 1 && (
                        <div className="mt-1.5 flex flex-wrap gap-1">
                          {step.top_candidates.slice(0, 4).map((c, idx) => (
                            <span
                              key={idx}
                              className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] text-slate-300"
                            >
                              (q{c.red},q{c.blue}):{c.evidence}
                            </span>
                          ))}
                        </div>
                      )}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="xl:col-span-7 space-y-6">
              <div className="inline-flex flex-wrap rounded-lg border border-slate-700 p-0.5 text-xs">
                {[
                  { id: "edsm", label: `EDSM Final (${edsmState.edsm.states}s)` },
                  { id: "rpni", label: `RPNI Final (${edsmState.rpni.states}s)` },
                  { id: "target", label: `Target (${edsmState.target_dfa.num_states}s)` },
                  { id: "step", label: `EDSM Merge Step #${(edsmState.edsm.trace?.[selectedStepIdx]?.step ?? 0)}` },
                ].map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setGraphTab(t.id as "edsm" | "rpni" | "target" | "step")}
                    className={`px-3 py-1 rounded-md font-medium transition ${
                      graphTab === t.id
                        ? "bg-indigo-600 text-white"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {graphTab === "edsm" && (
                <DfaGraph
                  title={`Learned EDSM Minimal DFA (${edsmState.edsm.states} states)`}
                  nodes={edsmState.edsm.dfa.nodes}
                  edges={edsmState.edsm.dfa.edges}
                  height={420}
                  darkMode={darkMode}
                />
              )}
              {graphTab === "rpni" && (
                <DfaGraph
                  title={`Learned RPNI Minimal DFA (${edsmState.rpni.states} states)`}
                  nodes={edsmState.rpni.dfa.nodes}
                  edges={edsmState.rpni.dfa.edges}
                  height={420}
                  darkMode={darkMode}
                />
              )}
              {graphTab === "target" && (
                <DfaGraph
                  title={`Target DFA (${edsmState.target_dfa.name})`}
                  nodes={edsmState.target_dfa.nodes}
                  edges={edsmState.target_dfa.edges}
                  height={420}
                  darkMode={darkMode}
                />
              )}
              {graphTab === "step" && edsmState.edsm.trace?.[selectedStepIdx] && (
                <DfaGraph
                  title={`EDSM Merge Snapshot (Step ${edsmState.edsm.trace[selectedStepIdx].step})`}
                  nodes={edsmState.edsm.trace[selectedStepIdx].snapshot.nodes}
                  edges={edsmState.edsm.trace[selectedStepIdx].snapshot.edges}
                  truncated={edsmState.edsm.trace[selectedStepIdx].snapshot.truncated}
                  totalActiveStates={edsmState.edsm.trace[selectedStepIdx].snapshot.total_active_states}
                  highlightPair={{
                    red: edsmState.edsm.trace[selectedStepIdx].red_state,
                    blue: edsmState.edsm.trace[selectedStepIdx].blue_state,
                  }}
                  height={420}
                  darkMode={darkMode}
                />
              )}

              <LiveStringTester
                darkMode={darkMode}
                counterexample={edsmState.edsm.counterexample ?? edsmState.rpni.counterexample}
                title="Live String Comparison (Target vs RPNI vs EDSM)"
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
};
