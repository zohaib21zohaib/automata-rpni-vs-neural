"""Angluin's L* Active Learning Algorithm (Upper-Bound Reference with Exact Equivalence Oracle)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

from .dfa import ALPHABET, DFA, are_equivalent, minimize_dfa


def run_lstar(target_dfa: DFA, max_rounds: int = 200) -> Dict[str, Any]:
    """
    Execute Angluin's L* algorithm using `target_dfa` for membership and exact equivalence queries.
    Serves as an active-learning upper bound (guaranteed 100% exact target recovery).
    """
    t0 = time.perf_counter()
    S: List[str] = [""]
    S_set: Set[str] = {""}
    E: List[str] = [""]
    E_set: Set[str] = {""}

    cache: Dict[str, int] = {}
    membership_queries = 0
    equivalence_queries = 0

    def mq(w: str) -> int:
        nonlocal membership_queries
        if w not in cache:
            membership_queries += 1
            cache[w] = 1 if target_dfa.accepts(w) else 0
        return cache[w]

    def row(s: str) -> Tuple[int, ...]:
        return tuple(mq(s + e) for e in E)

    def sa_list() -> List[str]:
        res: List[str] = []
        for s in S:
            for a in ALPHABET:
                cand = s + a
                if cand not in S_set:
                    res.append(cand)
        return res

    rounds_history: List[Dict[str, Any]] = []
    conjecture: Optional[DFA] = None

    for round_idx in range(1, max_rounds + 1):
        # 1. Close and make consistent
        changed = True
        while changed:
            changed = False
            s_rows = {row(s): s for s in S}

            # Check closedness
            for sa in sa_list():
                r_sa = row(sa)
                if r_sa not in s_rows:
                    S.append(sa)
                    S_set.add(sa)
                    changed = True
                    break
            if changed:
                continue

            # Check consistency
            by_row: Dict[Tuple[int, ...], List[str]] = {}
            for s in S:
                by_row.setdefault(row(s), []).append(s)

            for same_rows in by_row.values():
                if len(same_rows) < 2:
                    continue
                s1 = same_rows[0]
                for s2 in same_rows[1:]:
                    for a in ALPHABET:
                        r1 = row(s1 + a)
                        r2 = row(s2 + a)
                        if r1 != r2:
                            for idx, e in enumerate(E):
                                if r1[idx] != r2[idx]:
                                    new_e = a + e
                                    if new_e not in E_set:
                                        E.append(new_e)
                                        E_set.add(new_e)
                                        changed = True
                                        break
                            if changed:
                                break
                    if changed:
                        break
                if changed:
                    break

        # 2. Build conjecture DFA from unique rows in S
        unique_rows: Dict[Tuple[int, ...], int] = {}
        rep_str: Dict[int, str] = {}
        for s in S:
            r = row(s)
            if r not in unique_rows:
                state_id = len(unique_rows)
                unique_rows[r] = state_id
                rep_str[state_id] = s

        start_state = unique_rows[row("")]
        accept_states = {
            sid for sid, s in rep_str.items() if mq(s) == 1
        }
        transitions: Dict[int, Dict[str, int]] = {}
        for sid, s in rep_str.items():
            transitions[sid] = {
                a: unique_rows[row(s + a)] for a in ALPHABET
            }

        conjecture = minimize_dfa(
            DFA(
                states=list(rep_str.keys()),
                transitions=transitions,
                start_state=start_state,
                accept_states=accept_states,
                name="L*-DFA",
            )
        )

        # 3. Equivalence query
        equivalence_queries += 1
        eq, ce = are_equivalent(conjecture, target_dfa)
        rounds_history.append(
            {
                "round": round_idx,
                "states": len(conjecture.states),
                "membership_queries": membership_queries,
                "equivalent": eq,
                "counterexample": ce,
            }
        )
        if eq:
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "dfa": conjecture,
                "exact_equivalent": True,
                "membership_queries": membership_queries,
                "equivalence_queries": equivalence_queries,
                "states": len(conjecture.states),
                "runtime_ms": round(runtime_ms, 2),
                "rounds": rounds_history,
            }

        # Add all prefixes of counterexample to S
        assert ce is not None
        for i in range(1, len(ce) + 1):
            pref = ce[:i]
            if pref not in S_set:
                S.append(pref)
                S_set.add(pref)

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    assert conjecture is not None
    eq, _ = are_equivalent(conjecture, target_dfa)
    return {
        "dfa": conjecture,
        "exact_equivalent": eq,
        "membership_queries": membership_queries,
        "equivalence_queries": equivalence_queries,
        "states": len(conjecture.states),
        "runtime_ms": round(runtime_ms, 2),
        "rounds": rounds_history,
    }
