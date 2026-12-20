"""End-to-end benchmark runner supporting --mode smoke (fast CPU) and --mode full (20-target GPU)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from backend.core.data_gen import generate_abbadingo_dataset
    from backend.core.dfa import DFA, are_equivalent, generate_parity_dfa, generate_random_dfa
    from backend.core.edsm import run_edsm
    from backend.core.extraction import extract_dfa_from_rnn
    from backend.core.lstar import run_lstar
    from backend.core.neural_models import VanillaRNNClassifier, get_device, train_and_evaluate_neural
    from backend.core.rpni import run_rpni
else:
    from .data_gen import generate_abbadingo_dataset
    from .dfa import DFA, are_equivalent, generate_parity_dfa, generate_random_dfa
    from .edsm import run_edsm
    from .extraction import extract_dfa_from_rnn
    from .lstar import run_lstar
    from .neural_models import VanillaRNNClassifier, get_device, train_and_evaluate_neural
    from .rpni import run_rpni

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmark_results.json"


def _mean(vals: List[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def run_benchmark(
    mode: str = "smoke",
    output_path: Path = DEFAULT_OUTPUT_PATH,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    device = get_device()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None

    if mode == "smoke":
        target_state_counts = [5, 8, 12]
        train_sizes = [50, 150, 300]
        test_size = 200
        epochs = 14
        hidden_dim = 36
        parity_variants = ["parity-2", "mod-3"]
        parity_train_size = 200
    elif mode == "full":
        # 20 random targets spanning 5 to 50 states
        target_state_counts = [
            5, 6, 8, 10, 12,
            14, 16, 18, 20, 22,
            25, 28, 30, 32, 35,
            38, 40, 44, 47, 50,
        ]
        train_sizes = [50, 100, 250, 500, 1000]
        test_size = 400
        epochs = 40 if device.type == "cuda" else 22
        hidden_dim = 64 if device.type == "cuda" else 48
        parity_variants = ["parity-2", "mod-3", "mod-5"]
        parity_train_size = 500
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'smoke' or 'full'")

    if verbose:
        print(f"[Benchmark] mode={mode}, device={device}, targets={len(target_state_counts)}, train_sizes={train_sizes}")

    # Generate targets
    targets: List[DFA] = []
    for idx, n_states in enumerate(target_state_counts):
        dfa = generate_random_dfa(num_states=n_states, seed=seed + idx * 17)
        dfa.name = f"Target-{idx+1} ({len(dfa.states)}s)"
        targets.append(dfa)

    # Storage per train_size
    by_size: Dict[int, List[Dict[str, Any]]] = {sz: [] for sz in train_sizes}
    target_details: List[Dict[str, Any]] = []
    sample_extraction: Optional[Dict[str, Any]] = None

    for t_idx, target in enumerate(targets):
        if verbose:
            print(f"  -> Target {t_idx+1}/{len(targets)}: {target.name}")
        lstar_res = run_lstar(target)

        # Generate largest dataset first, then prefix-slice smaller training sizes on same target test sets
        max_sz = max(train_sizes)
        full_bundle = generate_abbadingo_dataset(
            target,
            train_size=max_sz,
            test_size=test_size,
            seed=seed + 1000 + t_idx,
        )

        last_row_for_target: Optional[Dict[str, Any]] = None

        for sz in train_sizes:
            sub_train = full_bundle.train[:sz]
            pos = [s for s, y in sub_train if y == 1]
            neg = [s for s, y in sub_train if y == 0]

            rpni_res = run_rpni(pos, neg, record_trace=False)
            edsm_res = run_edsm(pos, neg, record_trace=False)

            rpni_dfa: DFA = rpni_res["dfa"]
            edsm_dfa: DFA = edsm_res["dfa"]
            rpni_eq, _ = are_equivalent(rpni_dfa, target)
            edsm_eq, _ = are_equivalent(edsm_dfa, target)

            rnn_res = train_and_evaluate_neural(
                "rnn",
                sub_train,
                full_bundle.test_standard,
                full_bundle.test_2x,
                full_bundle.test_5x,
                epochs=epochs,
                hidden_dim=hidden_dim,
                seed=seed + sz + t_idx,
                device=device,
            )
            lstm_res = train_and_evaluate_neural(
                "lstm",
                sub_train,
                full_bundle.test_standard,
                full_bundle.test_2x,
                full_bundle.test_5x,
                epochs=epochs,
                hidden_dim=hidden_dim,
                seed=seed + sz + t_idx,
                device=device,
            )
            trf_res = train_and_evaluate_neural(
                "transformer",
                sub_train,
                full_bundle.test_standard,
                full_bundle.test_2x,
                full_bundle.test_5x,
                epochs=epochs,
                hidden_dim=hidden_dim,
                seed=seed + sz + t_idx,
                device=device,
            )

            rnn_model: VanillaRNNClassifier = rnn_res["model"]
            ext_res = extract_dfa_from_rnn(
                rnn_model,
                target,
                sample_strings=[s for s, _ in sub_train],
                test_standard=full_bundle.test_standard,
                test_2x=full_bundle.test_2x,
                test_5x=full_bundle.test_5x,
                seed=seed + sz + t_idx,
                device=device,
            )

            row = {
                "target_id": t_idx + 1,
                "target_states": len(target.states),
                "train_size": sz,
                "rpni_acc_std": rpni_dfa.evaluate_accuracy(full_bundle.test_standard),
                "rpni_acc_2x": rpni_dfa.evaluate_accuracy(full_bundle.test_2x),
                "rpni_acc_5x": rpni_dfa.evaluate_accuracy(full_bundle.test_5x),
                "rpni_exact": float(rpni_eq),
                "rpni_states": len(rpni_dfa.states),
                "edsm_acc_std": edsm_dfa.evaluate_accuracy(full_bundle.test_standard),
                "edsm_acc_2x": edsm_dfa.evaluate_accuracy(full_bundle.test_2x),
                "edsm_acc_5x": edsm_dfa.evaluate_accuracy(full_bundle.test_5x),
                "edsm_exact": float(edsm_eq),
                "edsm_states": len(edsm_dfa.states),
                "rnn_acc_std": rnn_res["acc_standard"],
                "rnn_acc_2x": rnn_res["acc_2x"],
                "rnn_acc_5x": rnn_res["acc_5x"],
                "lstm_acc_std": lstm_res["acc_standard"],
                "lstm_acc_2x": lstm_res["acc_2x"],
                "lstm_acc_5x": lstm_res["acc_5x"],
                "transformer_acc_std": trf_res["acc_standard"],
                "transformer_acc_2x": trf_res["acc_2x"],
                "transformer_acc_5x": trf_res["acc_5x"],
                "extracted_acc_std": ext_res["acc_standard"],
                "extracted_acc_2x": ext_res["acc_2x"],
                "extracted_acc_5x": ext_res["acc_5x"],
                "extracted_exact": float(ext_res["exact_equivalent"]),
                "extracted_fidelity": ext_res["rnn_fidelity_standard"],
                "extracted_states": len(ext_res["dfa"].states),
                "extracted_counterexample": ext_res["counterexample"],
                "lstar_acc_std": 1.0,
                "lstar_exact": 1.0 if lstar_res["exact_equivalent"] else 0.0,
            }
            by_size[sz].append(row)
            last_row_for_target = row

            # Save a representative extraction showcase (first target at largest train size)
            if t_idx == 0 and sz == max_sz:
                sample_extraction = {
                    "target_name": target.name,
                    "target_dfa": target.to_dict(),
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
                    "rnn_fidelity_standard": ext_res["rnn_fidelity_standard"],
                }

        assert last_row_for_target is not None
        target_details.append(
            {
                "target_id": t_idx + 1,
                "name": target.name,
                "num_states": len(target.states),
                "max_train_len": full_bundle.max_train_len,
                "largest_train_size": max_sz,
                "rpni_exact": bool(last_row_for_target["rpni_exact"]),
                "edsm_exact": bool(last_row_for_target["edsm_exact"]),
                "rpni_states": last_row_for_target["rpni_states"],
                "edsm_states": last_row_for_target["edsm_states"],
                "extracted_states": last_row_for_target["extracted_states"],
                "extracted_exact": bool(last_row_for_target["extracted_exact"]),
                "extracted_counterexample": last_row_for_target["extracted_counterexample"],
                "extracted_acc_std": round(last_row_for_target["extracted_acc_std"], 4),
                "extracted_fidelity": round(last_row_for_target["extracted_fidelity"], 4),
                "rpni_acc_std": round(last_row_for_target["rpni_acc_std"], 4),
                "edsm_acc_std": round(last_row_for_target["edsm_acc_std"], 4),
                "rnn_acc_std": round(last_row_for_target["rnn_acc_std"], 4),
                "lstm_acc_std": round(last_row_for_target["lstm_acc_std"], 4),
                "transformer_acc_std": round(last_row_for_target["transformer_acc_std"], 4),
                "lstar_mq": lstar_res["membership_queries"],
            }
        )

    # Aggregate scaling curves
    scaling_curves: List[Dict[str, Any]] = []
    for sz in train_sizes:
        rows = by_size[sz]
        scaling_curves.append(
            {
                "train_size": sz,
                "rpni_acc_std": _mean([r["rpni_acc_std"] for r in rows]),
                "rpni_acc_2x": _mean([r["rpni_acc_2x"] for r in rows]),
                "rpni_acc_5x": _mean([r["rpni_acc_5x"] for r in rows]),
                "rpni_exact_rate": _mean([r["rpni_exact"] for r in rows]),
                "edsm_acc_std": _mean([r["edsm_acc_std"] for r in rows]),
                "edsm_acc_2x": _mean([r["edsm_acc_2x"] for r in rows]),
                "edsm_acc_5x": _mean([r["edsm_acc_5x"] for r in rows]),
                "edsm_exact_rate": _mean([r["edsm_exact"] for r in rows]),
                "rnn_acc_std": _mean([r["rnn_acc_std"] for r in rows]),
                "rnn_acc_2x": _mean([r["rnn_acc_2x"] for r in rows]),
                "rnn_acc_5x": _mean([r["rnn_acc_5x"] for r in rows]),
                "lstm_acc_std": _mean([r["lstm_acc_std"] for r in rows]),
                "lstm_acc_2x": _mean([r["lstm_acc_2x"] for r in rows]),
                "lstm_acc_5x": _mean([r["lstm_acc_5x"] for r in rows]),
                "transformer_acc_std": _mean([r["transformer_acc_std"] for r in rows]),
                "transformer_acc_2x": _mean([r["transformer_acc_2x"] for r in rows]),
                "transformer_acc_5x": _mean([r["transformer_acc_5x"] for r in rows]),
                "extracted_acc_std": _mean([r["extracted_acc_std"] for r in rows]),
                "extracted_acc_2x": _mean([r["extracted_acc_2x"] for r in rows]),
                "extracted_acc_5x": _mean([r["extracted_acc_5x"] for r in rows]),
                "extracted_exact_rate": _mean([r["extracted_exact"] for r in rows]),
                "extracted_fidelity": _mean([r["extracted_fidelity"] for r in rows]),
                "lstar_acc_std": 1.0,
                "lstar_exact_rate": _mean([r["lstar_exact"] for r in rows]),
            }
        )

    largest_curve = scaling_curves[-1]
    length_generalization_summary = [
        {
            "model": "RPNI",
            "standard": largest_curve["rpni_acc_std"],
            "len_2x": largest_curve["rpni_acc_2x"],
            "len_5x": largest_curve["rpni_acc_5x"],
        },
        {
            "model": "EDSM",
            "standard": largest_curve["edsm_acc_std"],
            "len_2x": largest_curve["edsm_acc_2x"],
            "len_5x": largest_curve["edsm_acc_5x"],
        },
        {
            "model": "RNN",
            "standard": largest_curve["rnn_acc_std"],
            "len_2x": largest_curve["rnn_acc_2x"],
            "len_5x": largest_curve["rnn_acc_5x"],
        },
        {
            "model": "LSTM",
            "standard": largest_curve["lstm_acc_std"],
            "len_2x": largest_curve["lstm_acc_2x"],
            "len_5x": largest_curve["lstm_acc_5x"],
        },
        {
            "model": "Transformer",
            "standard": largest_curve["transformer_acc_std"],
            "len_2x": largest_curve["transformer_acc_2x"],
            "len_5x": largest_curve["transformer_acc_5x"],
        },
        {
            "model": "Extracted DFA",
            "standard": largest_curve["extracted_acc_std"],
            "len_2x": largest_curve["extracted_acc_2x"],
            "len_5x": largest_curve["extracted_acc_5x"],
        },
        {
            "model": "L* (Oracle)",
            "standard": 1.0,
            "len_2x": 1.0,
            "len_5x": 1.0,
        },
    ]

    exact_recovery_summary = {
        "train_size": max(train_sizes),
        "rpni_exact_rate": largest_curve["rpni_exact_rate"],
        "edsm_exact_rate": largest_curve["edsm_exact_rate"],
        "extracted_exact_rate": largest_curve["extracted_exact_rate"],
        "lstar_exact_rate": largest_curve["lstar_exact_rate"],
        "avg_extracted_closeness_std": largest_curve["extracted_acc_std"],
        "avg_extracted_closeness_2x": largest_curve["extracted_acc_2x"],
        "avg_extracted_closeness_5x": largest_curve["extracted_acc_5x"],
        "avg_extracted_fidelity": largest_curve["extracted_fidelity"],
    }

    # Counting / Parity stretch-goal benchmarks
    parity_benchmarks: List[Dict[str, Any]] = []
    for p_idx, variant in enumerate(parity_variants):
        if verbose:
            print(f"  -> Parity target: {variant}")
        p_dfa = generate_parity_dfa(variant)
        p_bundle = generate_abbadingo_dataset(
            p_dfa,
            train_size=parity_train_size,
            test_size=test_size,
            max_train_len=10,
            seed=seed + 5000 + p_idx,
        )
        p_pos = p_bundle.train_pos
        p_neg = p_bundle.train_neg
        p_rpni = run_rpni(p_pos, p_neg, record_trace=False)
        p_edsm = run_edsm(p_pos, p_neg, record_trace=False)
        p_lstar = run_lstar(p_dfa)

        p_rpni_eq, _ = are_equivalent(p_rpni["dfa"], p_dfa)
        p_edsm_eq, _ = are_equivalent(p_edsm["dfa"], p_dfa)

        p_rnn = train_and_evaluate_neural(
            "rnn",
            p_bundle.train,
            p_bundle.test_standard,
            p_bundle.test_2x,
            p_bundle.test_5x,
            epochs=epochs,
            hidden_dim=hidden_dim,
            seed=seed + 6000 + p_idx,
            device=device,
        )
        p_lstm = train_and_evaluate_neural(
            "lstm",
            p_bundle.train,
            p_bundle.test_standard,
            p_bundle.test_2x,
            p_bundle.test_5x,
            epochs=epochs,
            hidden_dim=hidden_dim,
            seed=seed + 6100 + p_idx,
            device=device,
        )
        p_trf = train_and_evaluate_neural(
            "transformer",
            p_bundle.train,
            p_bundle.test_standard,
            p_bundle.test_2x,
            p_bundle.test_5x,
            epochs=epochs,
            hidden_dim=hidden_dim,
            seed=seed + 6200 + p_idx,
            device=device,
        )
        p_ext = extract_dfa_from_rnn(
            p_rnn["model"],
            p_dfa,
            sample_strings=[s for s, _ in p_bundle.train],
            test_standard=p_bundle.test_standard,
            test_2x=p_bundle.test_2x,
            test_5x=p_bundle.test_5x,
            seed=seed + 6300 + p_idx,
            device=device,
        )

        parity_benchmarks.append(
            {
                "name": p_dfa.name,
                "variant": variant,
                "num_states": len(p_dfa.states),
                "train_size": parity_train_size,
                "rpni": {
                    "acc_std": round(p_rpni["dfa"].evaluate_accuracy(p_bundle.test_standard), 4),
                    "acc_2x": round(p_rpni["dfa"].evaluate_accuracy(p_bundle.test_2x), 4),
                    "acc_5x": round(p_rpni["dfa"].evaluate_accuracy(p_bundle.test_5x), 4),
                    "exact": p_rpni_eq,
                },
                "edsm": {
                    "acc_std": round(p_edsm["dfa"].evaluate_accuracy(p_bundle.test_standard), 4),
                    "acc_2x": round(p_edsm["dfa"].evaluate_accuracy(p_bundle.test_2x), 4),
                    "acc_5x": round(p_edsm["dfa"].evaluate_accuracy(p_bundle.test_5x), 4),
                    "exact": p_edsm_eq,
                },
                "rnn": {
                    "acc_std": p_rnn["acc_standard"],
                    "acc_2x": p_rnn["acc_2x"],
                    "acc_5x": p_rnn["acc_5x"],
                },
                "lstm": {
                    "acc_std": p_lstm["acc_standard"],
                    "acc_2x": p_lstm["acc_2x"],
                    "acc_5x": p_lstm["acc_5x"],
                },
                "transformer": {
                    "acc_std": p_trf["acc_standard"],
                    "acc_2x": p_trf["acc_2x"],
                    "acc_5x": p_trf["acc_5x"],
                },
                "extracted": {
                    "acc_std": p_ext["acc_standard"],
                    "acc_2x": p_ext["acc_2x"],
                    "acc_5x": p_ext["acc_5x"],
                    "exact": p_ext["exact_equivalent"],
                    "fidelity": p_ext["rnn_fidelity_standard"],
                },
                "lstar": {
                    "acc_std": 1.0,
                    "exact": p_lstar["exact_equivalent"],
                    "membership_queries": p_lstar["membership_queries"],
                },
            }
        )

    total_sec = round(time.perf_counter() - t_start, 2)
    result = {
        "schema_version": "1.0",
        "metadata": {
            "mode": mode,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "gpu_name": gpu_name,
            "num_random_targets": len(targets),
            "state_range": [min(target_state_counts), max(target_state_counts)],
            "train_sizes": train_sizes,
            "epochs": epochs,
            "total_runtime_sec": total_sec,
        },
        "scaling_curves": scaling_curves,
        "length_generalization_summary": length_generalization_summary,
        "exact_recovery_summary": exact_recovery_summary,
        "parity_benchmarks": parity_benchmarks,
        "target_details": target_details,
        "sample_extraction": sample_extraction,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if verbose:
        print(f"[Benchmark] Completed in {total_sec}s -> {output_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Automata RPNI vs Neural Benchmarks")
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="smoke: fast local CPU check; full: 20-target evaluation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSON path",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run_benchmark(mode=args.mode, output_path=args.output, seed=args.seed)


if __name__ == "__main__":
    main()
