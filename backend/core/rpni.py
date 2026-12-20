"""Prefix Tree Acceptor (PTA) and RPNI (Regular Positive and Negative Inference) algorithm."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .dfa import ALPHABET, DFA, minimize_dfa

UNLABELLED = -1
REJECT = 0
ACCEPT = 1


@dataclass
class PTA:
    """Mutable Prefix Tree Acceptor / partially merged deterministic automaton."""

    active_states: Set[int]
    transitions: Dict[int, Dict[str, int]]
    labels: Dict[int, int]
    start_state: int = 0
    alphabet: Tuple[str, ...] = ALPHABET

    @classmethod
    def from_samples(
        cls, pos_strings: Iterable[str], neg_strings: Iterable[str]
    ) -> "PTA":
        """Build a Prefix Tree Acceptor from positive and negative training strings."""
        transitions: Dict[int, Dict[str, int]] = {0: {}}
        labels: Dict[int, int] = {0: UNLABELLED}
        active_states: Set[int] = {0}
        next_id = 1

        def _insert(s: str, label: int) -> None:
            nonlocal next_id
            curr = 0
            for ch in s:
                if ch not in ALPHABET:
                    raise ValueError(f"Invalid symbol {ch!r}")
                if ch not in transitions[curr]:
                    new_state = next_id
                    next_id += 1
                    transitions[curr][ch] = new_state
                    transitions[new_state] = {}
                    labels[new_state] = UNLABELLED
                    active_states.add(new_state)
                curr = transitions[curr][ch]
            if labels[curr] != UNLABELLED and labels[curr] != label:
                raise ValueError(f"Conflicting training labels for string {s!r}")
            labels[curr] = label

        for s in pos_strings:
            _insert(s, ACCEPT)
        for s in neg_strings:
            _insert(s, REJECT)

        # Renumber in canonical BFS (length-lexicographical) order
        bfs_map: Dict[int, int] = {0: 0}
        queue: deque[int] = deque([0])
        while queue:
            u = queue.popleft()
            for sym in ALPHABET:
                if sym in transitions[u]:
                    v = transitions[u][sym]
                    if v not in bfs_map:
                        bfs_map[v] = len(bfs_map)
                        queue.append(v)

        new_states = set(bfs_map.values())
        new_trans: Dict[int, Dict[str, int]] = {bfs_map[u]: {} for u in bfs_map}
        new_labels: Dict[int, int] = {bfs_map[u]: labels[u] for u in bfs_map}
        for u, u_new in bfs_map.items():
            for sym, v in transitions[u].items():
                new_trans[u_new][sym] = bfs_map[v]

        return cls(
            active_states=new_states,
            transitions=new_trans,
            labels=new_labels,
            start_state=0,
        )

    def clone(self) -> "PTA":
        return PTA(
            active_states=set(self.active_states),
            transitions={u: dict(t) for u, t in self.transitions.items()},
            labels=dict(self.labels),
            start_state=self.start_state,
            alphabet=self.alphabet,
        )

    def try_merge(
        self, r: int, b: int, red_set: Set[int]
    ) -> Optional[Tuple[int, int, Dict[int, int], Dict[int, int], Dict[int, Dict[str, int]]]]:
        """
        Attempt to merge state `b` into state `r` with recursive determinization folding.
        Returns None if an ACCEPT/REJECT conflict occurs.
        Otherwise returns (evidence_score, merges_count, parent_map, label_map, trans_map).
        """
        parent_map: Dict[int, int] = {}
        label_map: Dict[int, int] = {}
        trans_map: Dict[int, Dict[str, int]] = {}

        def find(x: int) -> int:
            while x in parent_map:
                x = parent_map[x]
            return x

        def get_label(x: int) -> int:
            return label_map[x] if x in label_map else self.labels[x]

        def get_trans(x: int, sym: str) -> Optional[int]:
            if x in trans_map and sym in trans_map[x]:
                return find(trans_map[x][sym])
            t = self.transitions.get(x)
            if t is not None and sym in t:
                return find(t[sym])
            return None

        evidence = 0
        merges_count = 0
        queue: deque[Tuple[int, int]] = deque([(r, b)])

        while queue:
            u_raw, v_raw = queue.popleft()
            u = find(u_raw)
            v = find(v_raw)
            if u == v:
                continue

            # Distinct already-promoted RED states must never be merged together
            if u in red_set and v in red_set:
                return None

            # Keep RED state (or lower canonical ID) as representative
            if v in red_set and u not in red_set:
                u, v = v, u
            elif (u in red_set) == (v in red_set) and v < u:
                u, v = v, u

            lu = get_label(u)
            lv = get_label(v)
            if lu != UNLABELLED and lv != UNLABELLED:
                if lu != lv:
                    return None
                evidence += 1

            merged_label = lu if lu != UNLABELLED else lv
            parent_map[v] = u
            label_map[u] = merged_label
            merges_count += 1

            # Ensure trans_map[u] starts from u's current transitions
            if u not in trans_map:
                trans_map[u] = dict(self.transitions.get(u, {}))

            for sym in self.alphabet:
                tu = get_trans(u, sym)
                tv = get_trans(v, sym)
                if tu is not None and tv is not None:
                    if tu != tv:
                        queue.append((tu, tv))
                elif tv is not None:
                    trans_map[u][sym] = tv

        return evidence, merges_count, parent_map, label_map, trans_map

    def apply_merge(
        self,
        parent_map: Dict[int, int],
        label_map: Dict[int, int],
        trans_map: Dict[int, Dict[str, int]],
    ) -> None:
        """Commit an accepted merge result in-place and prune unreachable absorbed states."""

        def find(x: int) -> int:
            while x in parent_map:
                x = parent_map[x]
            return x

        for u, lbl in label_map.items():
            self.labels[u] = lbl
        for u, trans in trans_map.items():
            self.transitions[u] = trans

        absorbed = set(parent_map.keys())
        self.active_states -= absorbed
        for s in list(self.active_states):
            t = self.transitions[s]
            for sym in list(t.keys()):
                t[sym] = find(t[sym])

        # Clean up absorbed dictionaries and prune any unreachable nodes
        reachable: Set[int] = {self.start_state}
        q: deque[int] = deque([self.start_state])
        while q:
            curr = q.popleft()
            for sym in self.alphabet:
                if sym in self.transitions.get(curr, {}):
                    nxt = self.transitions[curr][sym]
                    if nxt not in reachable:
                        reachable.add(nxt)
                        q.append(nxt)

        for dead in list(self.transitions.keys()):
            if dead not in reachable:
                del self.transitions[dead]
                self.labels.pop(dead, None)
        self.active_states = reachable

    def compute_blue_fringe(self, red_set: Set[int]) -> List[int]:
        """Return sorted list of BLUE states: direct children of RED not in RED."""
        blue: Set[int] = set()
        for r in red_set:
            if r not in self.active_states:
                continue
            for sym in self.alphabet:
                if sym in self.transitions.get(r, {}):
                    dst = self.transitions[r][sym]
                    if dst not in red_set:
                        blue.add(dst)
        return sorted(blue)

    def to_dfa(self, name: str = "Learned-DFA", minimize: bool = True) -> DFA:
        """Convert current PTA (completing any missing transitions via non-trapping self-loops) into a DFA."""
        states = sorted(self.active_states)
        transitions: Dict[int, Dict[str, int]] = {}

        for s in states:
            transitions[s] = {}
            for sym in self.alphabet:
                if sym in self.transitions.get(s, {}):
                    transitions[s][sym] = self.transitions[s][sym]
                else:
                    # Self-loop completion avoids introducing a spurious absorbing reject sink
                    transitions[s][sym] = s

        accept_states = {s for s in self.active_states if self.labels.get(s) == ACCEPT}
        dfa = DFA(
            states=states,
            transitions=transitions,
            start_state=self.start_state,
            accept_states=accept_states,
            alphabet=self.alphabet,
            name=name,
        )
        return minimize_dfa(dfa, name=name) if minimize else dfa

    def to_snapshot(
        self, red_set: Set[int], blue_set: Set[int], max_nodes: int = 120
    ) -> Dict[str, Any]:
        """Serialize current PTA state (truncated cleanly if huge) for step-by-step UI playback."""
        # BFS order up to max_nodes so UI always shows root + red + blue + immediate frontier
        ordered: List[int] = []
        seen: Set[int] = {self.start_state}
        q: deque[int] = deque([self.start_state])
        while q and len(ordered) < max_nodes:
            u = q.popleft()
            ordered.append(u)
            for sym in self.alphabet:
                if sym in self.transitions.get(u, {}):
                    v = self.transitions[u][sym]
                    if v not in seen:
                        seen.add(v)
                        q.append(v)

        # Ensure all red and blue states are included if within reasonable cap
        included = set(ordered)
        for s in sorted(red_set | blue_set):
            if s in self.active_states and s not in included and len(ordered) < max_nodes + 40:
                ordered.append(s)
                included.add(s)

        nodes = []
        for s in ordered:
            lbl = self.labels.get(s, UNLABELLED)
            role = "red" if s in red_set else ("blue" if s in blue_set else "white")
            nodes.append(
                {
                    "id": str(s),
                    "state": s,
                    "label": f"q{s}",
                    "role": role,
                    "is_start": s == self.start_state,
                    "is_accept": lbl == ACCEPT,
                    "is_reject": lbl == REJECT,
                }
            )

        edges: List[Dict[str, Any]] = []
        for src in ordered:
            grouped: Dict[int, List[str]] = {}
            for sym in self.alphabet:
                if sym in self.transitions.get(src, {}):
                    dst = self.transitions[src][sym]
                    if dst in included:
                        grouped.setdefault(dst, []).append(sym)
            for dst, syms in grouped.items():
                edges.append(
                    {
                        "id": f"e_{src}_{dst}",
                        "source": str(src),
                        "target": str(dst),
                        "symbols": syms,
                        "label": ",".join(syms),
                    }
                )

        return {
            "total_active_states": len(self.active_states),
            "truncated": len(self.active_states) > len(ordered),
            "nodes": nodes,
            "edges": edges,
        }


def run_rpni(
    pos_strings: Iterable[str],
    neg_strings: Iterable[str],
    record_trace: bool = True,
    max_trace_steps: int = 160,
) -> Dict[str, Any]:
    """
    Execute canonical RPNI state-merging algorithm on positive & negative examples.
    Returns dict with:
      - 'dfa': learned minimal DFA
      - 'pta_initial_states': initial PTA size
      - 'merge_attempts': total candidate merges tested
      - 'merges_accepted': number of accepted merges
      - 'merges_rejected': number of rejected merges
      - 'promotions': number of promoted blue states
      - 'runtime_ms': elapsed time in ms
      - 'trace': list of step-by-step visualization frames (if record_trace=True)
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
                "consistent": True,
                "state_count": len(pta.active_states),
                "red_count": len(red),
                "blue_count": len(blue),
                "message": f"Built PTA with {initial_states} states. Initial RED={{q0}}, BLUE={{{', '.join(f'q{b}' for b in blue)}}}.",
                "snapshot": pta.to_snapshot(red_set, set(blue)),
            }
        )

    merge_attempts = 0
    merges_accepted = 0
    merges_rejected = 0
    promotions = 0
    step_idx = 0
    frame_budget = max(2, max_trace_steps - 1)  # Reserve 1 slot for final 'complete' frame
    cap_rejects_per_blue = initial_states > 35

    while blue:
        b = blue[0]  # Canonical length-lex lowest BLUE state
        merged = False
        rejected_logged_for_blue = 0

        for r in red:
            merge_attempts += 1
            res = pta.try_merge(r, b, red_set)
            if res is not None:
                evidence, m_cnt, parent_map, label_map, trans_map = res
                pta.apply_merge(parent_map, label_map, trans_map)
                # Keep red list aligned with active states
                red = [s for s in red if s in pta.active_states]
                red_set = set(red)
                blue = pta.compute_blue_fringe(red_set)
                merges_accepted += 1
                merged = True
                step_idx += 1
                if record_trace and len(trace) < frame_budget:
                    trace.append(
                        {
                            "step": step_idx,
                            "action": "merge_accepted",
                            "red_state": r,
                            "blue_state": b,
                            "consistent": True,
                            "evidence": evidence,
                            "folded_states": m_cnt,
                            "state_count": len(pta.active_states),
                            "red_count": len(red),
                            "blue_count": len(blue),
                            "message": f"Merged BLUE q{b} into RED q{r} (folded {m_cnt} states, evidence={evidence}). Active states: {len(pta.active_states)}.",
                            "snapshot": pta.to_snapshot(red_set, set(blue)),
                        }
                    )
                break
            else:
                merges_rejected += 1
                step_idx += 1
                should_log_reject = (
                    record_trace
                    and len(trace) < frame_budget
                    and (not cap_rejects_per_blue or rejected_logged_for_blue < 2)
                )
                if should_log_reject:
                    rejected_logged_for_blue += 1
                    trace.append(
                        {
                            "step": step_idx,
                            "action": "merge_rejected",
                            "red_state": r,
                            "blue_state": b,
                            "consistent": False,
                            "state_count": len(pta.active_states),
                            "red_count": len(red),
                            "blue_count": len(blue),
                            "message": f"Rejected merge (q{r}, q{b}): negative-example consistency conflict.",
                            "snapshot": pta.to_snapshot(red_set, set(blue)),
                        }
                    )

        if not merged:
            red.append(b)
            red_set.add(b)
            blue = pta.compute_blue_fringe(red_set)
            promotions += 1
            step_idx += 1
            if record_trace and len(trace) < frame_budget:
                trace.append(
                    {
                        "step": step_idx,
                        "action": "promote",
                        "red_state": b,
                        "blue_state": b,
                        "consistent": True,
                        "state_count": len(pta.active_states),
                        "red_count": len(red),
                        "blue_count": len(blue),
                        "message": f"Promoted BLUE q{b} to RED (no consistent merge found). RED count: {len(red)}.",
                        "snapshot": pta.to_snapshot(red_set, set(blue)),
                    }
                )

    learned_dfa = pta.to_dfa(name="RPNI-DFA", minimize=True)
    if record_trace:
        trace.append(
            {
                "step": step_idx + 1,
                "action": "complete",
                "red_state": None,
                "blue_state": None,
                "consistent": True,
                "state_count": len(learned_dfa.states),
                "red_count": len(red),
                "blue_count": 0,
                "message": f"RPNI converged & minimized to {len(learned_dfa.states)} states.",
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
