"""Unit tests verifying DFA generation, equivalence, RPNI, EDSM, L*, neural training, and extraction."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.data_gen import generate_abbadingo_dataset
from backend.core.dfa import (
    DFA,
    are_equivalent,
    generate_parity_dfa,
    generate_random_dfa,
    minimize_dfa,
)
from backend.core.edsm import run_edsm
from backend.core.extraction import extract_dfa_from_rnn
from backend.core.lstar import run_lstar
from backend.core.neural_models import train_and_evaluate_neural
from backend.core.rpni import run_rpni


def test_random_dfa_and_minimization() -> None:
    for n in (5, 12, 25):
        dfa = generate_random_dfa(num_states=n, seed=100 + n)
        dfa.validate()
        assert len(dfa.states) == n
        assert len(dfa.accept_states) >= 1
        assert len(dfa.accept_states) < n
        eq, ce = are_equivalent(dfa, minimize_dfa(dfa))
        assert eq is True
        assert ce is None

        # Verify empirical class balance on both standard and 5x strings
        b = generate_abbadingo_dataset(dfa, train_size=200, test_size=200, seed=500 + n)
        std_pos = sum(1 for _, y in b.test_standard if y == 1) / len(b.test_standard)
        pos_5x = sum(1 for _, y in b.test_5x if y == 1) / len(b.test_5x)
        assert 0.20 <= std_pos <= 0.80, f"Skewed std split for {n}s: {std_pos}"
        assert 0.20 <= pos_5x <= 0.80, f"Skewed 5x split for {n}s: {pos_5x}"


def test_dataset_no_starvation_small_target() -> None:
    target = generate_parity_dfa("parity-2")
    bundle = generate_abbadingo_dataset(target, train_size=1000, test_size=300, seed=99)
    assert len(bundle.train) == 1000
    assert len(bundle.test_standard) == 300
    assert len(bundle.test_2x) == 300
    assert len(bundle.test_5x) == 300
    # Verify root prefixes are preserved near the front for prefix slicing
    lead_set = {s for s, _ in bundle.train[:50]}
    assert "" in lead_set and "0" in lead_set and "1" in lead_set


def test_equivalence_counterexample() -> None:
    d1 = generate_parity_dfa("parity-2")
    d2 = generate_parity_dfa("mod-3")
    eq, ce = are_equivalent(d1, d2)
    assert eq is False
    assert ce is not None
    assert d1.accepts(ce) != d2.accepts(ce)


def test_milestone1_rpni_and_edsm_exact_recovery_small_targets() -> None:
    # Parity-2 and a 5-state random DFA with sufficient Abbadingo samples must recover 100% exactly
    targets = [
        generate_parity_dfa("parity-2"),
        generate_parity_dfa("mod-3"),
        generate_random_dfa(num_states=5, seed=7),
        generate_random_dfa(num_states=6, seed=13),
    ]
    for idx, target in enumerate(targets):
        bundle = generate_abbadingo_dataset(
            target, train_size=300, test_size=200, max_train_len=9, seed=42 + idx
        )
        # Ensure zero train/test overlap
        train_set = {s for s, _ in bundle.train}
        assert train_set.isdisjoint({s for s, _ in bundle.test_standard})
        assert train_set.isdisjoint({s for s, _ in bundle.test_2x})
        assert train_set.isdisjoint({s for s, _ in bundle.test_5x})

        # Verify 2x and 5x lengths strictly exceed 2*max_train_len and 5*max_train_len
        assert all(len(s) >= 2 * bundle.max_train_len for s, _ in bundle.test_2x)
        assert all(len(s) >= 5 * bundle.max_train_len for s, _ in bundle.test_5x)

        rpni_res = run_rpni(bundle.train_pos, bundle.train_neg, record_trace=True)
        edsm_res = run_edsm(bundle.train_pos, bundle.train_neg, record_trace=True)

        assert rpni_res["dfa"].evaluate_accuracy(bundle.train) == 1.0
        assert edsm_res["dfa"].evaluate_accuracy(bundle.train) == 1.0

        rpni_eq, _ = are_equivalent(rpni_res["dfa"], target)
        edsm_eq, _ = are_equivalent(edsm_res["dfa"], target)
        assert rpni_eq is True, f"RPNI failed exact recovery on {target.name}"
        assert edsm_eq is True, f"EDSM failed exact recovery on {target.name}"
        assert len(rpni_res["trace"]) >= 2
        assert len(edsm_res["trace"]) >= 2
        assert rpni_res["trace"][-1]["action"] == "complete"
        assert edsm_res["trace"][-1]["action"] == "complete"


def test_lstar_upper_bound() -> None:
    for target in (generate_parity_dfa("mod-5"), generate_random_dfa(15, seed=99)):
        res = run_lstar(target)
        assert res["exact_equivalent"] is True
        assert res["states"] == len(target.states)


def test_neural_training_and_partitioned_extraction() -> None:
    import torch

    # Use a balanced 6-state random DFA where Vanilla RNN, LSTM, and fixed Transformer all learn reliably
    target = generate_random_dfa(num_states=6, seed=101)
    bundle = generate_abbadingo_dataset(
        target, train_size=300, test_size=150, seed=101
    )
    rnn_res = train_and_evaluate_neural(
        "rnn",
        bundle.train,
        bundle.test_standard,
        bundle.test_2x,
        bundle.test_5x,
        epochs=25,
        hidden_dim=48,
        seed=11,
    )
    lstm_res = train_and_evaluate_neural(
        "lstm",
        bundle.train,
        bundle.test_standard,
        bundle.test_2x,
        bundle.test_5x,
        epochs=25,
        hidden_dim=48,
        seed=11,
    )
    trf_res = train_and_evaluate_neural(
        "transformer",
        bundle.train,
        bundle.test_standard,
        bundle.test_2x,
        bundle.test_5x,
        epochs=25,
        hidden_dim=48,
        seed=11,
    )
    assert rnn_res["acc_standard"] >= 0.75, f"RNN underperformed: {rnn_res['acc_standard']}"
    assert lstm_res["acc_standard"] >= 0.75, f"LSTM underperformed: {lstm_res['acc_standard']}"
    assert trf_res["acc_standard"] >= 0.75, f"Transformer underperformed: {trf_res['acc_standard']}"

    ext_res = extract_dfa_from_rnn(
        rnn_res["model"],
        target,
        sample_strings=[s for s, _ in bundle.train],
        test_standard=bundle.test_standard,
        test_2x=bundle.test_2x,
        test_5x=bundle.test_5x,
        seed=11,
    )
    ext_dfa: DFA = ext_res["dfa"]
    assert isinstance(ext_dfa, DFA)
    assert 0.0 <= ext_res["rnn_fidelity_standard"] <= 1.0

    # Partitioned extraction must strictly preserve the RNN's decision on empty string ''
    dev = torch.device("cpu")
    _bos_h, bos_p = rnn_res["model"].get_sequence_hidden_states([""], dev)[0][1:]
    rnn_accepts_eps = bool(float(bos_p[0]) >= 0.5)
    assert ext_dfa.accepts("") == rnn_accepts_eps
    assert len(ext_dfa.states) >= 2


def test_fastapi_handlers_end_to_end() -> None:
    from backend.main import (
        GenerateDatasetRequest,
        RunEDSMRequest,
        RunLiveExtractionRequest,
        TestStringRequest,
        api_generate_dataset,
        api_run_edsm,
        api_run_live_extraction,
        api_run_rpni,
        api_test_string,
        health_check,
    )

    assert health_check()["status"] == "ok"
    ds = api_generate_dataset(
        GenerateDatasetRequest(target_type="random", num_states=6, train_size=150, seed=77)
    )
    assert ds["target_dfa"]["num_states"] == 6
    rpni = api_run_rpni()
    assert "total_steps" in rpni and "trace_truncated" in rpni
    assert rpni["trace"][-1]["action"] == "complete"
    edsm = api_run_edsm(RunEDSMRequest(include_lstar=True))
    assert edsm["lstar"]["exact_equivalent"] is True
    assert edsm["rpni"]["acc_train"] == 1.0
    assert edsm["edsm"]["acc_train"] == 1.0
    ext = api_run_live_extraction(RunLiveExtractionRequest(epochs=10, hidden_dim=24))
    assert ext["extracted_dfa"]["num_states"] >= 1
    tr = api_test_string(TestStringRequest(input_string="0101"))
    assert tr["rpni"] is not None and tr["edsm"] is not None and tr["extracted"] is not None
