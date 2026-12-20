import React, { useEffect, useState } from "react";
import { Terminal } from "lucide-react";
import { api } from "../api";
import type { TestStringResponse } from "../types";

interface Props {
  darkMode: boolean;
  initialString?: string;
  counterexample?: string | null;
  onTraceChange?: (trace: TestStringResponse | null) => void;
  title?: string;
}

export const LiveStringTester: React.FC<Props> = ({
  darkMode,
  initialString = "0101",
  counterexample = null,
  onTraceChange,
  title = "Live Binary String Tester",
}) => {
  const [input, setInput] = useState(initialString);
  const [result, setResult] = useState<TestStringResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setResult(null);
    onTraceChange?.(null);
  }, [counterexample]);

  const runTrace = async (str: string) => {
    setError(null);
    setLoading(true);
    try {
      const res = await api.testString(str);
      setResult(res);
      onTraceChange?.(res);
    } catch (e: any) {
      setError(e.message || "Invalid binary string");
    } finally {
      setLoading(false);
    }
  };

  const cardClass = `rounded-xl border p-5 ${
    darkMode ? "border-slate-800 bg-slate-900/60" : "border-slate-200 bg-white shadow-sm"
  }`;

  const models = result
    ? [
        { key: "target", label: "Target DFA", trace: result.target },
        { key: "rpni", label: "RPNI DFA", trace: result.rpni },
        { key: "edsm", label: "EDSM DFA", trace: result.edsm },
        { key: "extracted", label: "Extracted DFA", trace: result.extracted },
      ].filter((m) => m.trace !== null)
    : [];

  return (
    <div className={cardClass}>
      <div className="flex items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4 text-emerald-400" />
          <h3 className="text-sm font-semibold">{title}</h3>
        </div>
        <span className="text-[10px] font-mono text-slate-500">empty = ε</span>
      </div>

      <div className="flex gap-2">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") runTrace(input);
          }}
          placeholder="e.g. 010110 (leave blank for ε)"
          className={`flex-1 rounded-lg border px-3 py-2 text-sm font-mono outline-none ${
            darkMode
              ? "border-slate-700 bg-slate-950 text-slate-100"
              : "border-slate-300 bg-white text-slate-900"
          }`}
        />
        <button
          type="button"
          disabled={loading}
          onClick={() => runTrace(input)}
          className="rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 px-3.5 py-2 text-xs font-semibold text-white"
        >
          {loading ? "..." : "Trace"}
        </button>
      </div>

      <div className="flex flex-wrap gap-1.5 mt-2">
        {["", "0101", "11001"].map((preset) => (
          <button
            key={preset === "" ? "eps" : preset}
            type="button"
            onClick={() => {
              setInput(preset);
              runTrace(preset);
            }}
            className={`px-2 py-0.5 rounded text-[10px] font-mono border transition ${
              darkMode
                ? "border-slate-700 bg-slate-800/60 hover:bg-slate-700 text-slate-300"
                : "border-slate-300 bg-slate-100 hover:bg-slate-200 text-slate-700"
            }`}
          >
            {preset === "" ? "ε" : preset}
          </button>
        ))}
        {counterexample !== null && counterexample !== undefined && (
          <button
            type="button"
            onClick={() => {
              setInput(counterexample);
              runTrace(counterexample);
            }}
            className="px-2 py-0.5 rounded text-[10px] font-mono border border-amber-500/40 bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 transition"
          >
            Test CE: "{counterexample === "" ? "ε" : counterexample}"
          </button>
        )}
      </div>

      {error && <div className="text-xs text-rose-400 mt-2">{error}</div>}

      {result && models.length > 0 && (
        <div className="mt-3 space-y-2 text-xs font-mono">
          {models.map((row) => {
            const tr = row.trace!;
            const isTarget = row.key === "target";
            const matchesTarget = isTarget || tr.accepted === result.target.accepted;
            return (
              <div
                key={row.key}
                className={`rounded-lg p-2.5 border ${
                  !matchesTarget
                    ? "border-amber-500/50 bg-amber-500/10"
                    : darkMode
                    ? "border-slate-800 bg-slate-950/70"
                    : "border-slate-200 bg-slate-50"
                }`}
              >
                <div className="flex justify-between items-center mb-1 gap-2">
                  <span className="font-semibold flex items-center gap-1.5">
                    {row.label}
                    {!isTarget && (
                      <span
                        className={`text-[10px] px-1.5 py-0.2 rounded ${
                          matchesTarget
                            ? "bg-emerald-500/15 text-emerald-400"
                            : "bg-amber-500/20 text-amber-300"
                        }`}
                      >
                        {matchesTarget ? "Match" : "Differs"}
                      </span>
                    )}
                  </span>
                  <span className={tr.accepted ? "text-emerald-400" : "text-rose-400"}>
                    {tr.accepted ? "ACCEPT" : "REJECT"} (q{tr.final_state})
                  </span>
                </div>
                <div className="text-[11px] text-slate-400 break-all">
                  {tr.steps
                    .map((st) =>
                      st.symbol === null ? `q${st.to_state}` : `--${st.symbol}--> q${st.to_state}`
                    )
                    .join(" ")}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
