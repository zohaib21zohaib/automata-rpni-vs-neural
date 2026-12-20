import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Flag,
  Pause,
  Play,
  RotateCcw,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import { DfaGraph } from "../components/DfaGraph";
import { LiveStringTester } from "../components/LiveStringTester";
import type { GenerateDatasetResponse, RPNIResponse, TestStringResponse } from "../types";

interface Props {
  datasetState: GenerateDatasetResponse | null;
  rpniState: RPNIResponse | null;
  onRpniComplete: (res: RPNIResponse) => void;
  darkMode: boolean;
}

export const Module2RpniLab: React.FC<Props> = ({
  datasetState,
  rpniState,
  onRpniComplete,
  darkMode,
}) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stepIdx, setStepIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [activeTrace, setActiveTrace] = useState<TestStringResponse | null>(null);

  const handleRunRpni = async () => {
    setLoading(true);
    setError(null);
    setPlaying(false);
    setActiveTrace(null);
    try {
      const res = await api.runRPNI();
      onRpniComplete(res);
      setStepIdx(0);
    } catch (e: any) {
      setError(e.message || "Failed to execute RPNI");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!playing || !rpniState) return;
    if (stepIdx >= rpniState.trace.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => {
      setStepIdx((prev) => Math.min(rpniState.trace.length - 1, prev + 1));
    }, 650);
    return () => clearTimeout(timer);
  }, [playing, stepIdx, rpniState]);

  const cardClass = `rounded-xl border p-5 ${
    darkMode ? "border-slate-800 bg-slate-900/60" : "border-slate-200 bg-white shadow-sm"
  }`;

  const activeStep = rpniState?.trace[stepIdx] ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
            Module 2 · Member 2
          </span>
          <h2 className="text-2xl font-bold tracking-tight mt-0.5">
            RPNI Algorithm & Merge Playback Lab
          </h2>
          <p className={`text-sm mt-1 ${darkMode ? "text-slate-400" : "text-slate-600"}`}>
            Build the Prefix Tree Acceptor (PTA) and step through canonical Red-Blue state merging
            with strict negative-example consistency verification.
          </p>
        </div>

        <button
          type="button"
          onClick={handleRunRpni}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 px-4 py-2.5 text-sm font-semibold text-white transition"
        >
          <Play className="w-4 h-4" />
          {loading ? "Running RPNI..." : "Run RPNI on Active Dataset"}
        </button>
      </div>

      {datasetState && (
        <div className="text-xs text-slate-400 font-mono">
          Active Target: <span className="text-indigo-400">{datasetState.target_dfa.name}</span> ·{" "}
          {datasetState.dataset_stats.train.total} training strings (
          +{datasetState.dataset_stats.train.positive} / -{datasetState.dataset_stats.train.negative})
        </div>
      )}

      {error && (
        <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-4 py-3 text-sm text-rose-400">
          {error}
        </div>
      )}

      {!rpniState && (
        <div className={`${cardClass} text-center py-12`}>
          <p className="text-slate-400 text-sm">
            Click <strong>Run RPNI on Active Dataset</strong> to build the PTA and record the
            step-by-step Red/Blue merge trace.
          </p>
        </div>
      )}

      {rpniState && activeStep && (
        <>
          {/* Summary KPIs */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
            <div className={cardClass}>
              <div className="text-xs text-slate-400">PTA → Learned States</div>
              <div className="text-xl font-bold font-mono mt-1">
                {rpniState.pta_initial_states} →{" "}
                <span className="text-indigo-400">{rpniState.dfa.num_states}</span>
              </div>
              <div className="text-[11px] text-slate-500 mt-1">
                Target: {rpniState.target_dfa.num_states} states
              </div>
            </div>

            <div className={cardClass}>
              <div className="text-xs text-slate-400">Exact Target Recovery</div>
              <div className="mt-1 flex items-center gap-1.5 text-lg font-bold">
                {rpniState.exact_equivalent ? (
                  <>
                    <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                    <span className="text-emerald-400">EQUIVALENT</span>
                  </>
                ) : (
                  <>
                    <XCircle className="w-5 h-5 text-amber-400" />
                    <span className="text-amber-400">APPROXIMATE</span>
                  </>
                )}
              </div>
              {rpniState.counterexample !== null && (
                <div className="text-[11px] text-amber-400 font-mono mt-1">
                  CE: "{rpniState.counterexample || "ε"}"
                </div>
              )}
            </div>

            <div className={cardClass}>
              <div className="text-xs text-slate-400">Standard Test Acc</div>
              <div className="text-2xl font-bold font-mono mt-1 text-emerald-400">
                {(rpniState.acc_standard * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-1">
                Train fit: {(rpniState.acc_train * 100).toFixed(1)}%
              </div>
            </div>

            <div className={cardClass}>
              <div className="text-xs text-slate-400">2× / 5× Generalization</div>
              <div className="text-lg font-bold font-mono mt-1 text-amber-400">
                {(rpniState.acc_2x * 100).toFixed(1)}% / {(rpniState.acc_5x * 100).toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-1">Length generalization</div>
            </div>

            <div className={cardClass}>
              <div className="text-xs text-slate-400">Merge Operations</div>
              <div className="text-lg font-bold font-mono mt-1">
                <span className="text-emerald-400">{rpniState.merges_accepted}</span> ok ·{" "}
                <span className="text-rose-400">{rpniState.merges_rejected}</span> rej
              </div>
              <div className="text-[11px] text-slate-500 mt-1">
                {rpniState.promotions} promotions · {rpniState.runtime_ms} ms
              </div>
            </div>
          </div>

          {/* Playback Controls */}
          <div className={cardClass}>
            <div className="flex flex-wrap items-center justify-between gap-4 mb-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setStepIdx(0);
                  }}
                  className="p-2 rounded-lg border border-slate-700 hover:bg-slate-800"
                  title="Reset"
                >
                  <RotateCcw className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setStepIdx((s) => Math.max(0, s - 1));
                  }}
                  className="p-2 rounded-lg border border-slate-700 hover:bg-slate-800"
                  title="Previous step"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setPlaying((p) => !p)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 px-3 py-2 text-xs font-semibold text-white"
                >
                  {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {playing ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setStepIdx((s) => Math.min(rpniState.trace.length - 1, s + 1));
                  }}
                  className="p-2 rounded-lg border border-slate-700 hover:bg-slate-800"
                  title="Next step"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setStepIdx(rpniState.trace.length - 1);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 hover:bg-slate-800 px-2.5 py-2 text-xs font-medium"
                  title="Jump to final minimized DFA"
                >
                  <Flag className="w-3.5 h-3.5 text-emerald-400" />
                  Final DFA
                </button>
              </div>

              <div className="flex-1 min-w-[200px]">
                <input
                  type="range"
                  min={0}
                  max={rpniState.trace.length - 1}
                  value={stepIdx}
                  onChange={(e) => {
                    setPlaying(false);
                    setStepIdx(Number(e.target.value));
                  }}
                  className="w-full accent-indigo-500"
                />
              </div>

              <div className="text-xs font-mono text-slate-400">
                Frame {stepIdx + 1} / {rpniState.trace.length}
                {rpniState.trace_truncated && rpniState.total_steps
                  ? ` (of ${rpniState.total_steps} steps)`
                  : ""}
              </div>
            </div>

            <div
              className={`rounded-lg px-3.5 py-2.5 text-xs font-mono border ${
                activeStep.action === "merge_rejected"
                  ? "bg-rose-500/10 border-rose-500/30 text-rose-300"
                  : activeStep.action === "merge_accepted"
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-slate-800/70 border-slate-700 text-slate-300"
              }`}
            >
              [{activeStep.action.toUpperCase()}] {activeStep.message}
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-8">
              <DfaGraph
                title={`RPNI Automaton Snapshot (Step ${activeStep.step})`}
                nodes={activeStep.snapshot.nodes}
                edges={activeStep.snapshot.edges}
                truncated={activeStep.snapshot.truncated}
                totalActiveStates={activeStep.snapshot.total_active_states}
                activeState={
                  activeStep.action === "complete" ? activeTrace?.rpni?.final_state ?? null : null
                }
                highlightPair={{
                  red: activeStep.red_state,
                  blue: activeStep.blue_state,
                }}
                height={420}
                darkMode={darkMode}
              />
            </div>

            <div className="xl:col-span-4 space-y-6">
              {/* Consistency Log */}
              <div className={cardClass}>
                <h3 className="text-sm font-semibold mb-3">Merge & Consistency Log</h3>
                <div className="max-h-56 overflow-y-auto space-y-1.5 pr-1">
                  {rpniState.trace.map((item, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() => {
                        setPlaying(false);
                        setStepIdx(i);
                      }}
                      className={`w-full text-left rounded-lg px-2.5 py-1.5 text-[11px] font-mono border transition ${
                        i === stepIdx
                          ? "border-indigo-500 bg-indigo-500/15"
                          : darkMode
                          ? "border-slate-800 hover:bg-slate-800/60"
                          : "border-slate-200 hover:bg-slate-100"
                      }`}
                    >
                      <span
                        className={
                          item.action === "merge_rejected"
                            ? "text-rose-400"
                            : item.action === "merge_accepted"
                            ? "text-emerald-400"
                            : item.action === "promote"
                            ? "text-sky-400"
                            : "text-slate-400"
                        }
                      >
                        #{item.step} {item.action}
                      </span>{" "}
                      <span className="text-slate-400">({item.state_count}s)</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Live String Tester */}
              <LiveStringTester
                darkMode={darkMode}
                counterexample={rpniState.counterexample}
                onTraceChange={setActiveTrace}
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
};
