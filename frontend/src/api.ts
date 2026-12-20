import type {
  BenchmarkResults,
  EDSMResponse,
  ExtractionShowcase,
  GenerateDatasetResponse,
  RPNIResponse,
  TestStringResponse,
} from "./types";

const envBase = (import.meta as any).env?.VITE_API_BASE as string | undefined;
const API_BASE = envBase ? envBase.replace(/\/+$/, "") : "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  generateDataset(params: {
    target_type: string;
    num_states: number;
    train_size: number;
    test_size?: number;
    max_train_len?: number | null;
    seed?: number | null;
  }): Promise<GenerateDatasetResponse> {
    return request<GenerateDatasetResponse>("/generate-dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
  },

  runRPNI(): Promise<RPNIResponse> {
    return request<RPNIResponse>("/run-rpni", { method: "POST" });
  },

  runEDSM(include_lstar = true): Promise<EDSMResponse> {
    return request<EDSMResponse>("/run-edsm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_lstar }),
    });
  },

  runLiveExtraction(params: {
    epochs?: number;
    k?: number | null;
    hidden_dim?: number;
  }): Promise<ExtractionShowcase> {
    return request<ExtractionShowcase>("/run-live-extraction", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
  },

  getBenchmarks(): Promise<BenchmarkResults> {
    return request<BenchmarkResults>("/benchmarks");
  },

  uploadBenchmarks(file: File): Promise<{ status: string; filename: string; benchmarks: BenchmarkResults }> {
    const form = new FormData();
    form.append("file", file);
    return request("/upload-benchmarks", {
      method: "POST",
      body: form,
    });
  },

  testString(input_string: string): Promise<TestStringResponse> {
    return request<TestStringResponse>("/test-string", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input_string }),
    });
  },
};
