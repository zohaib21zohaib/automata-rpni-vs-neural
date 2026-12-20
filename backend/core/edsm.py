"""Evidence-Driven State Merging (EDSM) with Blue-Fringe strategy."""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .dfa import DFA, are_equivalent
from .rpni import PTA, run_rpni


def run_edsm(
    pos_strings: Iterable[str],
    neg_strings: Iterable[str],
    record_trace: bool = True,
    max_trace_steps: int = 160,
) -> Dict[str, Any]:
    """
    Execute Blue-Fringe Evidence-Driven State Merging (EDSM) over a PTA.
    At each step:
      1. Evaluate all (r in RED, b in BLUE) candidate merges.
      2. If any BLUE state `b` has zero valid merges with RED, promote `b` to RED immediately.
      3. Otherwise select the valid merge (r, b) with the highest evidence score
         (number of matched labelled state pairs during determinization folding).
    """
    t0 = time.perf_counter()
    pta = PTA.from_samples(pos_strings, neg_strings)
    initial_states = len(pta.active_states)

    red: List[int] = [0]
    red_set: Set[int] = {0}
    blue: List[int] = pta.compute_blue_fringe(red_set)

    trace: List[Dict[str, Any]] = []
    if record_trace:
        trace.append(
            {
                "step": 0,
                "action": "init_pta",
                "red_state": 0,
                "blue_state": None,
                "best_score": None,
                "candidates_evaluated": 0,
                "state_count": len(pta.active_states),
                "red_count": len(red),
                "blue_count": len(blue),
                "message": f"Built PTA with {initial_states} states for Blue-Fringe EDSM.",
                "snapshot": pta.to_snapshot(red_set, set(blue)),
            }
        )

    merge_attempts = 0
    merges_accepted = 0
    merges_rejected = 0
    promotions = 0
    step_idx = 0

    while blue:
        best_score: Tuple[int, int, int, int] = (-1, -1, 0, 0)
        best_pair: Optional[Tuple[int, int]] = None
        best_res = None
        promoted_state: Optional[int] = None
        step_candidates = 0
        top_candidates: List[Dict[str, Any]] = []

        for b in blue:
            b_has_valid = False
            for r in red:
                merge_attempts += 1
                step_candidates += 1
                res = pta.try_merge(r, b, red_set)
                if res is not None:
                    b_has_valid = True
                    evidence, m_cnt, parent_map, label_map, trans_map = res
                    top_candidates.append(
                        {"red": r, "blue": b, "evidence": evidence, "folded": m_cnt}
                    )
                    # Higher evidence first, then larger fold, then smaller IDs deterministically
                    score_key = (evidence, m_cnt, -r, -b)
                    if best_pair is None or score_key > best_score:
                        best_score = score_key
                        best_pair = (r, b)
                        best_res = res
                else:
                    merges_rejected += 1

            if not b_has_valid:
                promoted_state = b
                break

        step_idx += 1
        if promoted_state is not None:
            red.append(promoted_state)
            red_set.add(promoted_state)
            blue = pta.compute_blue_fringe(red_set)
            promotions += 1
            if record_trace and len(trace) < max_trace_steps:
                trace.append(
                    {
                        "step": step_idx,
                        "action": "promote",
                        "red_state": promoted_state,
                        "blue_state": promoted_state,
                        "best_score": None,
                        "candidates_evaluated": step_candidates,
                        "state_count": len(pta.active_states),
                        "red_count": len(red),
                        "blue_count": len(blue),
                        "message": f"Promoted BLUE q{promoted_state} to RED (0 valid merges across {len(red)-1} RED states).",
                        "snapshot": pta.to_snapshot(red_set, set(blue)),
                    }
                )
        elif best_pair is not None and best_res is not None:
            r, b = best_pair
            evidence, m_cnt, parent_map, label_map, trans_map = best_res
            pta.apply_merge(parent_map, label_map, trans_map)
            red = [s for s in red if s in pta.active_states]
            red_set = set(red)
            blue = pta.compute_blue_fringe(red_set)
            merges_accepted += 1
            top_candidates.sort(key=lambda c: (-c["evidence"], -c["folded"]))
            if record_trace and len(trace) < max_trace_steps:
                trace.append(
                    {
                        "step": step_idx,
                        "action": "merge_accepted",
                        "red_state": r,
                        "blue_state": b,
                        "best_score": evidence,
                        "folded_states": m_cnt,
                        "candidates_evaluated": step_candidates,
                        "top_candidates": top_candidates[:5],
                        "state_count": len(pta.active_states),
                        "red_count": len(red),
                        "blue_count": len(blue),
                        "message": f"Selected highest-evidence merge (q{r}, q{b}) with score={evidence} (folded {m_cnt} states out of {step_candidates} tested).",
                        "snapshot": pta.to_snapshot(red_set, set(blue)),
                    }
                )

    learned_dfa = pta.to_dfa(name="EDSM-DFA", minimize=True)
    if record_trace:
        trace.append(
            {
                "step": step_idx + 1,
                "action": "complete",
                "red_state": None,
                "blue_state": None,
                "best_score": None,
                "candidates_evaluated": 0,
                "state_count": len(learned_dfa.states),
                "red_count": len(red),
                "blue_count": 0,
                "message": f"EDSM converged & minimized to {len(learned_dfa.states)} states.",
                "snapshot": {
                    "total_active_states": len(learned_dfa.states),
                    "truncated": False,
                    "nodes": [
                        {
                            **n,
                            "role": "red",
                            "is_reject": not n["is_accept"],
                        }
                        for n in learned_dfa.to_dict()["nodes"]
                    ],
                    "edges": learned_dfa.to_dict()["edges"],
                },
            }
        )

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    total_steps = step_idx + 1
    return {
        "dfa": learned_dfa,
        "pta_initial_states": initial_states,
        "final_unminimized_states": len(pta.active_states),
        "merge_attempts": merge_attempts,
        "merges_accepted": merges_accepted,
        "merges_rejected": merges_rejected,
        "promotions": promotions,
        "runtime_ms": round(runtime_ms, 2),
        "total_steps": total_steps,
        "trace_truncated": record_trace and len(trace) < (total_steps + 1),
        "trace": trace,
    }


def compare_rpni_edsm(
    target_dfa: DFA,
    train_data: List[Tuple[str, int]],
    test_standard: List[Tuple[str, int]],
    test_2x: List[Tuple[str, int]],
    test_5x: List[Tuple[str, int]],
) -> Dict[str, Any]:
    """Run both RPNI and EDSM on identical data and compute side-by-side comparison metrics."""
    pos = [s for s, y in train_data if y == 1]
    neg = [s for s, y in train_data if y == 0]

    rpni_res = run_rpni(pos, neg, record_trace=False)
    edsm_res = run_edsm(pos, neg, record_trace=True)

    rpni_dfa: DFA = rpni_res["dfa"]
    edsm_dfa: DFA = edsm_res["dfa"]

    rpni_eq, rpni_ce = are_equivalent(rpni_dfa, target_dfa)
    edsm_eq, edsm_ce = are_equivalent(edsm_dfa, target_dfa)

    return {
        "rpni": {
            "states": len(rpni_dfa.states),
            "target_states": len(target_dfa.states),
            "pta_initial_states": rpni_res["pta_initial_states"],
            "exact_equivalent": rpni_eq,
            "counterexample": rpni_ce,
            "acc_train": round(rpni_dfa.evaluate_accuracy(train_data), 4),
            "acc_standard": round(rpni_dfa.evaluate_accuracy(test_standard), 4),
            "acc_2x": round(rpni_dfa.evaluate_accuracy(test_2x), 4),
            "acc_5x": round(rpni_dfa.evaluate_accuracy(test_5x), 4),
            "merge_attempts": rpni_res["merge_attempts"],
            "merges_accepted": rpni_res["merges_accepted"],
            "merges_rejected": rpni_res["merges_rejected"],
            "promotions": rpni_res["promotions"],
            "runtime_ms": rpni_res["runtime_ms"],
            "dfa": rpni_dfa.to_dict(),
        },
        "edsm": {
            "states": len(edsm_dfa.states),
            "target_states": len(target_dfa.states),
            "pta_initial_states": edsm_res["pta_initial_states"],
            "exact_equivalent": edsm_eq,
            "counterexample": edsm_ce,
            "acc_train": round(edsm_dfa.evaluate_accuracy(train_data), 4),
            "acc_standard": round(edsm_dfa.evaluate_accuracy(test_standard), 4),
            "acc_2x": round(edsm_dfa.evaluate_accuracy(test_2x), 4),
            "acc_5x": round(edsm_dfa.evaluate_accuracy(test_5x), 4),
            "merge_attempts": edsm_res["merge_attempts"],
            "merges_accepted": edsm_res["merges_accepted"],
            "merges_rejected": edsm_res["merges_rejected"],
            "promotions": edsm_res["promotions"],
            "runtime_ms": edsm_res["runtime_ms"],
            "total_steps": edsm_res["total_steps"],
            "trace_truncated": edsm_res["trace_truncated"],
            "dfa": edsm_dfa.to_dict(),
            "trace": edsm_res["trace"],
        },
    }
