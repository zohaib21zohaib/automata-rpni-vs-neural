"""FastAPI REST server for Learning Automata from Examples: RPNI vs Neural Networks."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core.data_gen import DatasetBundle, generate_abbadingo_dataset
from .core.dfa import DFA, are_equivalent, generate_parity_dfa, generate_random_dfa
from .core.edsm import compare_rpni_edsm
from .core.lstar import run_lstar
from .core.rpni import run_rpni

BENCHMARK_PATH = Path(__file__).resolve().parent / "data" / "benchmark_results.json"


def _warm_import_ml() -> None:
    """Background warm-import of PyTorch and scikit-learn so port 8000 binds immediately."""
    try:
        import importlib

        importlib.import_module("backend.core.neural_models")
        importlib.import_module("backend.core.extraction")
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("SKIP_ML_WARMUP", "0") != "1":
        t = threading.Thread(target=_warm_import_ml, daemon=True)
        t.start()
    yield


app = FastAPI(
    title="Learning Automata from Examples: RPNI vs Neural Networks",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WorkspaceState:
    """Active experiment state for interactive Modules 1, 2, 3, and 5."""

    def __init__(self) -> None:
        self.bundle: Optional[DatasetBundle] = None
        self.rpni_dfa: Optional[DFA] = None
        self.edsm_dfa: Optional[DFA] = None
        self.extracted_dfa: Optional[DFA] = None

    def ensure_dataset(self) -> DatasetBundle:
        if self.bundle is None:
            dfa = generate_random_dfa(num_states=6, seed=42)
            dfa.name = "Target-6s (Default)"
            self.bundle = generate_abbadingo_dataset(
                dfa, train_size=150, test_size=300, seed=42
            )
        return self.bundle


state = WorkspaceState()


class GenerateDatasetRequest(BaseModel):
    target_type: str = Field(
        default="random",
        description="random | parity-2 | mod-3 | mod-5 | even-0-odd-1",
    )
    num_states: int = Field(default=8, ge=2, le=50)
    train_size: int = Field(default=150, ge=20, le=2000)
    test_size: int = Field(default=300, ge=50, le=1000)
    max_train_len: Optional[int] = Field(default=None, ge=4, le=24)
    seed: Optional[int] = Field(default=None)


class RunEDSMRequest(BaseModel):
    include_lstar: bool = True


class RunLiveExtractionRequest(BaseModel):
    epochs: int = Field(default=25, ge=5, le=100)
    k: Optional[int] = Field(default=None, ge=2, le=30)
    hidden_dim: int = Field(default=40, ge=16, le=128)


class TestStringRequest(BaseModel):
    input_string: str = Field(default="")


def _validate_benchmark_payload(data: Dict[str, Any]) -> None:
    required_keys = {
        "metadata",
        "scaling_curves",
        "length_generalization_summary",
        "exact_recovery_summary",
        "parity_benchmarks",
        "target_details",
    }
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"Missing required benchmark keys: {missing}")
    if not isinstance(data["scaling_curves"], list) or len(data["scaling_curves"]) == 0:
        raise ValueError("scaling_curves must be a non-empty list")
    if not isinstance(data["metadata"], dict):
        raise ValueError("metadata must be an object")


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "benchmark_loaded": BENCHMARK_PATH.exists(),
        "active_target_states": len(state.bundle.dfa.states) if state.bundle else None,
    }


@app.post("/api/generate-dataset")
def api_generate_dataset(req: GenerateDatasetRequest) -> Dict[str, Any]:
    seed = req.seed if req.seed is not None else 42
    if req.target_type == "random":
        if req.num_states < 5 or req.num_states > 50:
            raise HTTPException(
                status_code=400, detail="Random DFA num_states must be between 5 and 50."
            )
        dfa = generate_random_dfa(num_states=req.num_states, seed=seed)
        dfa.name = f"Random-{len(dfa.states)}s"
    else:
        try:
            dfa = generate_parity_dfa(req.target_type)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    bundle = generate_abbadingo_dataset(
        dfa=dfa,
        train_size=req.train_size,
        test_size=req.test_size,
        max_train_len=req.max_train_len,
        seed=seed,
    )
    state.bundle = bundle
    state.rpni_dfa = None
    state.edsm_dfa = None
    state.extracted_dfa = None

    return {
        "target_dfa": dfa.to_dict(),
        "dataset_stats": bundle.stats(),
    }


@app.post("/api/run-rpni")
def api_run_rpni() -> Dict[str, Any]:
    bundle = state.ensure_dataset()
    res = run_rpni(
        bundle.train_pos,
        bundle.train_neg,
        record_trace=True,
        max_trace_steps=160,
    )
    learned_dfa: DFA = res["dfa"]
    state.rpni_dfa = learned_dfa

    eq, ce = are_equivalent(learned_dfa, bundle.dfa)
    return {
        "target_dfa": bundle.dfa.to_dict(),
        "dfa": learned_dfa.to_dict(),
        "exact_equivalent": eq,
        "counterexample": ce,
        "acc_train": round(learned_dfa.evaluate_accuracy(bundle.train), 4),
        "acc_standard": round(learned_dfa.evaluate_accuracy(bundle.test_standard), 4),
        "acc_2x": round(learned_dfa.evaluate_accuracy(bundle.test_2x), 4),
        "acc_5x": round(learned_dfa.evaluate_accuracy(bundle.test_5x), 4),
        "pta_initial_states": res["pta_initial_states"],
        "merge_attempts": res["merge_attempts"],
        "merges_accepted": res["merges_accepted"],
        "merges_rejected": res["merges_rejected"],
        "promotions": res["promotions"],
        "runtime_ms": res["runtime_ms"],
        "total_steps": res["total_steps"],
        "trace_truncated": res["trace_truncated"],
        "trace": res["trace"],
    }


@app.post("/api/run-edsm")
def api_run_edsm(req: RunEDSMRequest = RunEDSMRequest()) -> Dict[str, Any]:
    bundle = state.ensure_dataset()
    cmp_res = compare_rpni_edsm(
        target_dfa=bundle.dfa,
        train_data=bundle.train,
        test_standard=bundle.test_standard,
        test_2x=bundle.test_2x,
        test_5x=bundle.test_5x,
    )
    state.rpni_dfa = DFA.from_dict(cmp_res["rpni"]["dfa"])
    state.edsm_dfa = DFA.from_dict(cmp_res["edsm"]["dfa"])

    lstar_payload: Optional[Dict[str, Any]] = None
    if req.include_lstar:
        lstar_res = run_lstar(bundle.dfa)
        lstar_payload = {
            "states": lstar_res["states"],
            "exact_equivalent": lstar_res["exact_equivalent"],
            "membership_queries": lstar_res["membership_queries"],
            "equivalence_queries": lstar_res["equivalence_queries"],
            "runtime_ms": lstar_res["runtime_ms"],
            "rounds": lstar_res["rounds"],
        }

    return {
        "target_dfa": bundle.dfa.to_dict(),
        "rpni": cmp_res["rpni"],
        "edsm": cmp_res["edsm"],
        "lstar": lstar_payload,
    }


@app.post("/api/run-live-extraction")
def api_run_live_extraction(req: RunLiveExtractionRequest = RunLiveExtractionRequest()) -> Dict[str, Any]:
    from .core.extraction import extract_dfa_from_rnn
    from .core.neural_models import train_and_evaluate_neural

    bundle = state.ensure_dataset()
    rnn_res = train_and_evaluate_neural(
        "rnn",
        bundle.train,
        bundle.test_standard,
        bundle.test_2x,
        bundle.test_5x,
        epochs=req.epochs,
        hidden_dim=req.hidden_dim,
        seed=42,
    )
    ext_res = extract_dfa_from_rnn(
        rnn_res["model"],
        bundle.dfa,
        sample_strings=[s for s, _ in bundle.train],
        test_standard=bundle.test_standard,
        test_2x=bundle.test_2x,
        test_5x=bundle.test_5x,
        k=req.k,
        seed=42,
    )
    state.extracted_dfa = ext_res["dfa"]
    return {
        "target_name": bundle.dfa.name,
        "target_dfa": bundle.dfa.to_dict(),
        "extracted_dfa": ext_res["dfa"].to_dict(),
        "exact_equivalent": ext_res["exact_equivalent"],
        "counterexample": ext_res["counterexample"],
        "chosen_k": ext_res["chosen_k"],
        "silhouette_score": ext_res["silhouette_score"],
        "k_sweep": ext_res["k_sweep"],
        "cluster_points_2d": ext_res["cluster_points_2d"],
        "acc_standard": ext_res["acc_standard"],
        "acc_2x": ext_res["acc_2x"],
        "acc_5x": ext_res["acc_5x"],
        "rnn_acc_standard": rnn_res["acc_standard"],
        "rnn_fidelity_standard": ext_res["rnn_fidelity_standard"],
        "runtime_ms": round(rnn_res["runtime_ms"] + ext_res["runtime_ms"], 2),
    }


@app.get("/api/benchmarks")
def api_get_benchmarks() -> Dict[str, Any]:
    if not BENCHMARK_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="benchmark_results.json not found. Run benchmark_runner.py --mode smoke or upload Colab results.",
        )
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/upload-benchmarks")
async def api_upload_benchmarks(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    try:
        data = json.loads(raw.decode("utf-8"))
        _validate_benchmark_payload(data)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid benchmark JSON file: {exc}"
        ) from exc

    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return {
        "status": "saved",
        "filename": file.filename,
        "benchmarks": data,
    }


@app.post("/api/test-string")
def api_test_string(req: TestStringRequest) -> Dict[str, Any]:
    s = req.input_string.strip()
    if any(ch not in ("0", "1") for ch in s):
        raise HTTPException(
            status_code=400, detail="Input string must only contain binary symbols '0' and '1'."
        )
    bundle = state.ensure_dataset()
    result: Dict[str, Any] = {
        "input_string": s,
        "target": bundle.dfa.run_trace(s),
        "rpni": state.rpni_dfa.run_trace(s) if state.rpni_dfa else None,
        "edsm": state.edsm_dfa.run_trace(s) if state.edsm_dfa else None,
        "extracted": state.extracted_dfa.run_trace(s) if state.extracted_dfa else None,
    }
    return result


# ---------------------------------------------------------------------------
# Unified Full-Stack Serving (for Docker / Render / Hugging Face Spaces)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
GUIDE_HTML = PROJECT_ROOT / "PROJECT_GUIDE_ROMAN_URDU.html"


@app.get("/guide", include_in_schema=False)
def serve_guide():
    if GUIDE_HTML.is_file():
        return FileResponse(GUIDE_HTML)
    raise HTTPException(status_code=404, detail="Guide HTML not found")


if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    _dist_resolved = FRONTEND_DIST.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        if full_path:
            candidate = (FRONTEND_DIST / full_path).resolve()
            if _dist_resolved in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
        index_file = FRONTEND_DIST / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="Frontend build not found")
