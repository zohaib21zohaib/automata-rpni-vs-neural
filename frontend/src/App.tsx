import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  GitBranch,
  GitCompare,
  Moon,
  Sun,
} from "lucide-react";
import { api } from "./api";
import { Module1DatasetStudio } from "./modules/Module1DatasetStudio";
import { Module2RpniLab } from "./modules/Module2RpniLab";
import { Module3EdsmComparison } from "./modules/Module3EdsmComparison";
import { Module4NeuralBenchmarks } from "./modules/Module4NeuralBenchmarks";
import { Module5ExtractionAnalysis } from "./modules/Module5ExtractionAnalysis";
import type {
  BenchmarkResults,
  EDSMResponse,
  GenerateDatasetResponse,
  RPNIResponse,
} from "./types";

type ModuleId = 1 | 2 | 3 | 4 | 5;

const MODULES: Array<{
  id: ModuleId;
  title: string;
  subtitle: string;
  icon: React.FC<{ className?: string }>;
}> = [
  {
    id: 1,
    title: "Module 1: Dataset Studio",
    subtitle: "Target DFAs & Abbadingo Splits",
    icon: Database,
  },
  {
    id: 2,
    title: "Module 2: RPNI Lab",
    subtitle: "PTA & Stepwise State Merging",
    icon: GitBranch,
  },
  {
    id: 3,
    title: "Module 3: EDSM (Blue-Fringe)",
    subtitle: "Evidence Scoring vs RPNI & L*",
    icon: GitCompare,
  },
  {
    id: 4,
    title: "Module 4: Neural Benchmarks",
    subtitle: "RNN, LSTM, Transformer & 2x/5x",
    icon: Cpu,
  },
  {
    id: 5,
    title: "Module 5: Extraction & Analysis",
    subtitle: "RNN Clustering, Equiv & Colab",
    icon: BarChart3,
  },
];

export default function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>(1);
  const [darkMode, setDarkMode] = useState(true);

  const [datasetState, setDatasetState] = useState<GenerateDatasetResponse | null>(null);
  const [rpniState, setRpniState] = useState<RPNIResponse | null>(null);
  const [edsmState, setEdsmState] = useState<EDSMResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkResults | null>(null);
  const [backendStatus, setBackendStatus] = useState<"connecting" | "online" | "offline">(
    "connecting"
  );

  useEffect(() => {
    const html = document.documentElement;
    if (darkMode) {
      html.classList.add("dark");
    } else {
      html.classList.remove("dark");
    }
  }, [darkMode]);

  const connectAndLoad = useCallback(async () => {
    setBackendStatus((prev) => (prev === "online" ? "online" : "connecting"));
    const [dsRes, bmRes] = await Promise.allSettled([
      api.generateDataset({
        target_type: "random",
        num_states: 8,
        train_size: 150,
        test_size: 300,
        seed: 42,
      }),
      api.getBenchmarks(),
    ]);
    let ok = false;
    if (dsRes.status === "fulfilled") {
      setDatasetState(dsRes.value);
      ok = true;
    }
    if (bmRes.status === "fulfilled") {
      setBenchmarks(bmRes.value);
      ok = true;
    }
    setBackendStatus(ok ? "online" : "offline");
  }, []);

  useEffect(() => {
    connectAndLoad();
  }, [connectAndLoad]);

  useEffect(() => {
    if (backendStatus === "online") return;
    const timer = setInterval(() => {
      connectAndLoad();
    }, 2500);
    return () => clearInterval(timer);
  }, [backendStatus, connectAndLoad]);

  return (
    <div
      className={`min-h-screen flex flex-col lg:flex-row transition-colors ${
        darkMode ? "bg-slate-950 text-slate-100" : "bg-slate-50 text-slate-900"
      }`}
    >
      {/* Persistent Left Sidebar */}
      <aside
        className={`w-full lg:w-72 shrink-0 border-b lg:border-b-0 lg:border-r flex flex-col ${
          darkMode
            ? "border-slate-800/90 bg-slate-900/70"
            : "border-slate-200 bg-white"
        }`}
      >
        <div className="p-5 border-b border-slate-800/60">
          <div className="flex items-center gap-2 text-indigo-400 text-xs font-semibold uppercase tracking-wider">
            <Activity className="w-4 h-4" />
            Theory of Automata
          </div>
          <h1 className="text-base font-bold tracking-tight mt-1 leading-snug">
            Learning Automata from Examples
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            RPNI vs Neural Networks Lab
          </p>
        </div>

        {/* Exact 5 Module Tabs */}
        <nav className="p-3 space-y-1.5 flex-1">
          {MODULES.map((m) => {
            const Icon = m.icon;
            const active = activeModule === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => setActiveModule(m.id)}
                className={`w-full text-left rounded-xl px-3.5 py-2.5 flex items-start gap-3 transition ${
                  active
                    ? "bg-indigo-600 text-white shadow-sm shadow-indigo-600/30"
                    : darkMode
                    ? "text-slate-300 hover:bg-slate-800/70"
                    : "text-slate-700 hover:bg-slate-100"
                }`}
              >
                <Icon
                  className={`w-4 h-4 mt-0.5 shrink-0 ${
                    active ? "text-white" : "text-indigo-400"
                  }`}
                />
                <div className="min-w-0">
                  <div className="text-xs font-semibold truncate">{m.title}</div>
                  <div
                    className={`text-[11px] truncate ${
                      active ? "text-indigo-100" : "text-slate-400"
                    }`}
                  >
                    {m.subtitle}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>

        {/* Footer Controls */}
        <div
          className={`p-4 border-t text-xs space-y-3 ${
            darkMode ? "border-slate-800/80" : "border-slate-200"
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-400">API Backend</span>
            <div className="flex items-center gap-1.5">
              <span
                className={`inline-flex items-center gap-1.5 font-mono ${
                  backendStatus === "online"
                    ? "text-emerald-400"
                    : backendStatus === "connecting"
                    ? "text-amber-400"
                    : "text-rose-400"
                }`}
              >
                <span
                  className={`w-2 h-2 rounded-full ${
                    backendStatus === "online"
                      ? "bg-emerald-400"
                      : backendStatus === "connecting"
                      ? "bg-amber-400 animate-pulse"
                      : "bg-rose-400"
                  }`}
                />
                {backendStatus}
              </span>
              {backendStatus === "offline" && (
                <button
                  type="button"
                  onClick={() => connectAndLoad()}
                  className="px-1.5 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/30 text-rose-300 text-[10px] font-semibold"
                >
                  Retry
                </button>
              )}
            </div>
          </div>

          {benchmarks && (
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Benchmark Mode</span>
              <span className="font-mono text-indigo-400 uppercase">
                {benchmarks.metadata.mode} ({benchmarks.metadata.num_random_targets}T)
              </span>
            </div>
          )}

          <button
            type="button"
            onClick={() => setDarkMode((d) => !d)}
            className={`w-full flex items-center justify-center gap-2 rounded-lg border px-3 py-2 font-medium transition ${
              darkMode
                ? "border-slate-700 hover:bg-slate-800 text-slate-200"
                : "border-slate-300 hover:bg-slate-100 text-slate-700"
            }`}
          >
            {darkMode ? <Sun className="w-3.5 h-3.5 text-amber-400" /> : <Moon className="w-3.5 h-3.5 text-indigo-600" />}
            {darkMode ? "Switch to Light Mode" : "Switch to Dark Mode"}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-5 lg:p-8 overflow-y-auto max-w-[1600px]">
        {activeModule === 1 && (
          <Module1DatasetStudio
            datasetState={datasetState}
            onDatasetGenerated={(res) => {
              setDatasetState(res);
              setRpniState(null);
              setEdsmState(null);
            }}
            darkMode={darkMode}
          />
        )}
        {activeModule === 2 && (
          <Module2RpniLab
            datasetState={datasetState}
            rpniState={rpniState}
            onRpniComplete={setRpniState}
            darkMode={darkMode}
          />
        )}
        {activeModule === 3 && (
          <Module3EdsmComparison
            edsmState={edsmState}
            onEdsmComplete={setEdsmState}
            darkMode={darkMode}
          />
        )}
        {activeModule === 4 && (
          <Module4NeuralBenchmarks benchmarks={benchmarks} darkMode={darkMode} />
        )}
        {activeModule === 5 && (
          <Module5ExtractionAnalysis
            benchmarks={benchmarks}
            onBenchmarksUpdated={setBenchmarks}
            darkMode={darkMode}
          />
        )}
      </main>
    </div>
  );
}
