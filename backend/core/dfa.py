"""Deterministic Finite Automaton (DFA) representation, minimization, equivalence, and generators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import random
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

ALPHABET: Tuple[str, str] = ("0", "1")


@dataclass
class DFA:
    """Minimal DFA representation over binary alphabet {'0', '1'}."""

    states: List[int]
    transitions: Dict[int, Dict[str, int]]
    start_state: int
    accept_states: Set[int]
    alphabet: Tuple[str, ...] = ALPHABET
    name: str = "DFA"

    def accepts(self, s: str) -> bool:
        """Return True iff binary string `s` is accepted by this DFA."""
        state = self.start_state
        for ch in s:
            if ch not in self.alphabet:
                raise ValueError(f"Invalid symbol {ch!r}; expected one of {self.alphabet}")
            state = self.transitions[state][ch]
        return state in self.accept_states

    def run_trace(self, s: str) -> Dict[str, Any]:
        """Execute string `s` step-by-step and return transition trace and verdict."""
        state = self.start_state
        steps: List[Dict[str, Any]] = [
            {
                "step": 0,
                "symbol": None,
                "from_state": None,
                "to_state": state,
                "is_accepting": state in self.accept_states,
            }
        ]
        for idx, ch in enumerate(s, start=1):
            if ch not in self.alphabet:
                raise ValueError(f"Invalid symbol {ch!r}; expected one of {self.alphabet}")
            next_state = self.transitions[state][ch]
            steps.append(
                {
                    "step": idx,
                    "symbol": ch,
                    "from_state": state,
                    "to_state": next_state,
                    "is_accepting": next_state in self.accept_states,
                }
            )
            state = next_state
        return {
            "string": s,
            "accepted": state in self.accept_states,
            "final_state": state,
            "steps": steps,
        }

    def evaluate_accuracy(self, dataset: Iterable[Tuple[str, int]]) -> float:
        """Compute classification accuracy on a labelled dataset of (string, label)."""
        total = 0
        correct = 0
        for s, label in dataset:
            total += 1
            if int(self.accepts(s)) == int(label):
                correct += 1
        return (correct / total) if total > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize DFA into JSON-friendly dictionary including graph nodes/edges."""
        nodes = [
            {
                "id": str(q),
                "state": q,
                "label": f"q{q}",
                "is_start": q == self.start_state,
                "is_accept": q in self.accept_states,
            }
            for q in sorted(self.states)
        ]
        edges: List[Dict[str, Any]] = []
        for src in sorted(self.states):
            grouped: Dict[int, List[str]] = {}
            for sym in self.alphabet:
                dst = self.transitions[src][sym]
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
            "name": self.name,
            "num_states": len(self.states),
            "states": sorted(self.states),
            "alphabet": list(self.alphabet),
            "start_state": self.start_state,
            "accept_states": sorted(self.accept_states),
            "transitions": {
                str(src): {sym: dst for sym, dst in trans.items()}
                for src, trans in self.transitions.items()
            },
            "nodes": nodes,
            "edges": edges,
        }

    def validate(self) -> None:
        """Validate internal structural integrity of this DFA."""
        state_set = set(self.states)
        if not state_set:
            raise ValueError("DFA must have at least one state.")
        if self.start_state not in state_set:
            raise ValueError(
                f"start_state {self.start_state!r} is not in states {sorted(state_set)}"
            )
        invalid_accept = set(self.accept_states) - state_set
        if invalid_accept:
            raise ValueError(f"accept_states contain unknown states: {sorted(invalid_accept)}")
        for q in state_set:
            if q not in self.transitions:
                raise ValueError(f"Missing transition dict for state {q!r}")
            trans = self.transitions[q]
            for sym in self.alphabet:
                if sym not in trans:
                    raise ValueError(f"Missing transition for state {q!r} on symbol {sym!r}")
                dst = trans[sym]
                if dst not in state_set:
                    raise ValueError(
                        f"Transition ({q!r}, {sym!r}) -> {dst!r} points outside states"
                    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DFA":
        """Deserialize and validate a DFA from dictionary representation."""
        states = [int(s) for s in data["states"]]
        transitions = {
            int(src): {str(sym): int(dst) for sym, dst in trans.items()}
            for src, trans in data["transitions"].items()
        }
        dfa = cls(
            states=states,
            transitions=transitions,
            start_state=int(data["start_state"]),
            accept_states={int(s) for s in data["accept_states"]},
            alphabet=tuple(data.get("alphabet", ALPHABET)),
            name=str(data.get("name", "DFA")),
        )
        dfa.validate()
        return dfa


def _reachable_states(dfa: DFA) -> List[int]:
    """Return states reachable from start_state in BFS order."""
    visited: Set[int] = {dfa.start_state}
    order: List[int] = [dfa.start_state]
    queue: deque[int] = deque([dfa.start_state])
    while queue:
        u = queue.popleft()
        for sym in dfa.alphabet:
            v = dfa.transitions[u][sym]
            if v not in visited:
                visited.add(v)
                order.append(v)
                queue.append(v)
    return order


def minimize_dfa(dfa: DFA, name: Optional[str] = None) -> DFA:
    """Minimize a DFA via reachability pruning + Hopcroft partition refinement + canonical BFS numbering."""
    reachable = _reachable_states(dfa)
    reachable_set = set(reachable)
    accept = {q for q in reachable if q in dfa.accept_states}
    non_accept = [q for q in reachable if q not in accept]

    if not accept or not non_accept:
        # All reachable states have identical acceptance -> 1-state minimal DFA
        is_acc = bool(accept)
        return DFA(
            states=[0],
            transitions={0: {sym: 0 for sym in dfa.alphabet}},
            start_state=0,
            accept_states={0} if is_acc else set(),
            alphabet=dfa.alphabet,
            name=name or dfa.name,
        )

    # Hopcroft partition refinement
    partitions: List[Set[int]] = [set(accept), set(non_accept)]
    worklist: deque[Set[int]] = deque([min(partitions, key=len)])

    # Precompute inverse transition map: inv[target][sym] -> set of sources
    inv: Dict[int, Dict[str, Set[int]]] = {
        q: {sym: set() for sym in dfa.alphabet} for q in reachable_set
    }
    for u in reachable:
        for sym in dfa.alphabet:
            v = dfa.transitions[u][sym]
            inv[v][sym].add(u)

    while worklist:
        splitter = worklist.popleft()
        for sym in dfa.alphabet:
            predecessors: Set[int] = set()
            for q in splitter:
                predecessors.update(inv[q][sym])
            if not predecessors:
                continue
            new_partitions: List[Set[int]] = []
            for block in partitions:
                inter = block & predecessors
                diff = block - predecessors
                if inter and diff:
                    new_partitions.append(inter)
                    new_partitions.append(diff)
                    if block in worklist:
                        worklist.remove(block)
                        worklist.append(inter)
                        worklist.append(diff)
                    else:
                        worklist.append(inter if len(inter) <= len(diff) else diff)
                else:
                    new_partitions.append(block)
            partitions = new_partitions

    # Map each old state to its partition index
    state_to_block: Dict[int, int] = {}
    for idx, block in enumerate(partitions):
        for q in block:
            state_to_block[q] = idx

    # Canonical BFS renumbering from start_state's block
    start_block = state_to_block[dfa.start_state]
    block_to_canonical: Dict[int, int] = {start_block: 0}
    bfs_queue: deque[int] = deque([start_block])
    block_reps: Dict[int, int] = {
        idx: next(iter(block)) for idx, block in enumerate(partitions)
    }

    while bfs_queue:
        b = bfs_queue.popleft()
        rep = block_reps[b]
        for sym in dfa.alphabet:
            nb = state_to_block[dfa.transitions[rep][sym]]
            if nb not in block_to_canonical:
                block_to_canonical[nb] = len(block_to_canonical)
                bfs_queue.append(nb)

    new_states = list(range(len(block_to_canonical)))
    new_transitions: Dict[int, Dict[str, int]] = {}
    new_accept: Set[int] = set()
    for b, canon_id in block_to_canonical.items():
        rep = block_reps[b]
        if rep in accept:
            new_accept.add(canon_id)
        new_transitions[canon_id] = {
            sym: block_to_canonical[state_to_block[dfa.transitions[rep][sym]]]
            for sym in dfa.alphabet
        }

    return DFA(
        states=new_states,
        transitions=new_transitions,
        start_state=0,
        accept_states=new_accept,
        alphabet=dfa.alphabet,
        name=name or dfa.name,
    )


def are_equivalent(dfa1: DFA, dfa2: DFA) -> Tuple[bool, Optional[str]]:
    """
    Exact DFA equivalence test via BFS over the product automaton.
    Returns (True, None) if L(dfa1) == L(dfa2), else (False, shortest_counterexample).
    """
    start_pair = (dfa1.start_state, dfa2.start_state)
    visited: Set[Tuple[int, int]] = {start_pair}
    queue: deque[Tuple[int, int, str]] = deque([(start_pair[0], start_pair[1], "")])

    while queue:
        q1, q2, prefix = queue.popleft()
        acc1 = q1 in dfa1.accept_states
        acc2 = q2 in dfa2.accept_states
        if acc1 != acc2:
            return False, prefix
        for sym in dfa1.alphabet:
            nq1 = dfa1.transitions[q1][sym]
            nq2 = dfa2.transitions[q2][sym]
            pair = (nq1, nq2)
            if pair not in visited:
                visited.add(pair)
                queue.append((nq1, nq2, prefix + sym))

    return True, None


def generate_random_dfa(
    num_states: int = 10,
    seed: Optional[int] = None,
    accept_prob: float = 0.5,
    max_attempts: int = 150,
) -> DFA:
    """
    Generate a random connected, minimal DFA with `num_states` states (clamped to 2..60).
    Uses a random spanning tree backbone to guarantee connectivity and rejection-samples
    until Hopcroft minimization yields the requested exact state count with balanced
    empirical acceptance on both short and long strings.
    """
    if num_states < 2 or num_states > 60:
        raise ValueError("num_states must be between 2 and 60")

    rng = random.Random(seed)
    check_balance = 0.3 <= accept_prob <= 0.7
    best_dfa: Optional[DFA] = None
    best_score: Optional[Tuple[int, float]] = None

    def _empirical_pos_rate(dfa: DFA, lo: int, hi: int, n_samples: int = 40) -> float:
        acc = 0
        for _ in range(n_samples):
            L = rng.randint(lo, hi)
            s = "".join(rng.choice(ALPHABET) for _ in range(L))
            if dfa.accepts(s):
                acc += 1
        return acc / n_samples

    for _attempt in range(max_attempts):
        states = list(range(num_states))
        transitions: Dict[int, Dict[str, int]] = {q: {} for q in states}

        # Build random spanning tree from state 0 to ensure full reachability
        order = list(range(1, num_states))
        rng.shuffle(order)
        connected = [0]
        for node in order:
            parent = rng.choice(connected)
            free_syms = [s for s in ALPHABET if s not in transitions[parent]]
            if free_syms:
                sym = rng.choice(free_syms)
                transitions[parent][sym] = node
            else:
                # Pick another connected node that still has a free outgoing symbol
                candidates = [
                    c for c in connected if len(transitions[c]) < len(ALPHABET)
                ]
                parent = rng.choice(candidates)
                free_syms = [s for s in ALPHABET if s not in transitions[parent]]
                transitions[parent][rng.choice(free_syms)] = node
            connected.append(node)

        # Fill all remaining transitions randomly
        for q in states:
            for sym in ALPHABET:
                if sym not in transitions[q]:
                    transitions[q][sym] = rng.randrange(num_states)

        # Sample balanced accept states (with slight jitter for larger DFAs)
        k_acc = int(round(num_states * accept_prob))
        if num_states >= 8:
            k_acc += rng.choice([-1, 0, 1])
        k_acc = max(1, min(num_states - 1, k_acc))
        accept_states = set(rng.sample(states, k_acc))

        candidate = minimize_dfa(
            DFA(
                states=states,
                transitions=transitions,
                start_state=0,
                accept_states=accept_states,
                name=f"Target-{num_states}s",
            )
        )
        size_diff = abs(len(candidate.states) - num_states)
        balance_penalty = 0.0
        balanced_ok = True
        if check_balance:
            short_rate = _empirical_pos_rate(candidate, 1, 12, 40)
            long_rate = _empirical_pos_rate(candidate, 25, 50, 40)
            short_ok = 0.25 <= short_rate <= 0.75
            long_ok = 0.25 <= long_rate <= 0.75
            balanced_ok = short_ok and long_ok
            balance_penalty = abs(short_rate - accept_prob) + abs(long_rate - accept_prob)

        score = (size_diff, balance_penalty)
        if best_score is None or score < best_score:
            best_score = score
            best_dfa = candidate

        if size_diff == 0 and balanced_ok:
            return candidate

    assert best_dfa is not None
    return best_dfa


def generate_parity_dfa(variant: str = "parity-2") -> DFA:
    """
    Generate counting / parity stretch-goal DFAs over {'0', '1'}:
    - 'parity-2': accepts strings with an even number of '1's (2 states)
    - 'mod-3': accepts strings where count('1') % 3 == 0 (3 states)
    - 'mod-5': accepts strings where count('1') % 5 == 0 (5 states)
    - 'even-0-odd-1': accepts strings with even # of '0's AND odd # of '1's (4 states)
    """
    key = variant.lower().strip()
    if key in ("parity-2", "parity", "mod-2"):
        return DFA(
            states=[0, 1],
            transitions={0: {"0": 0, "1": 1}, 1: {"0": 1, "1": 0}},
            start_state=0,
            accept_states={0},
            name="Parity-2 (Even 1s)",
        )
    if key == "mod-3":
        return DFA(
            states=[0, 1, 2],
            transitions={
                0: {"0": 0, "1": 1},
                1: {"0": 1, "1": 2},
                2: {"0": 2, "1": 0},
            },
            start_state=0,
            accept_states={0},
            name="Mod-3 Counting (1s mod 3 == 0)",
        )
    if key == "mod-5":
        return DFA(
            states=[0, 1, 2, 3, 4],
            transitions={
                i: {"0": i, "1": (i + 1) % 5} for i in range(5)
            },
            start_state=0,
            accept_states={0},
            name="Mod-5 Counting (1s mod 5 == 0)",
        )
    if key == "even-0-odd-1":
        # state = (parity_0 << 1) | parity_1 -> accept when parity_0==0 and parity_1==1 -> state 1
        transitions = {}
        for s in range(4):
            p0, p1 = (s >> 1) & 1, s & 1
            transitions[s] = {
                "0": ((p0 ^ 1) << 1) | p1,
                "1": (p0 << 1) | (p1 ^ 1),
            }
        return DFA(
            states=[0, 1, 2, 3],
            transitions=transitions,
            start_state=0,
            accept_states={1},
            name="Even-0s & Odd-1s (4-state Parity)",
        )
    raise ValueError(f"Unknown parity variant: {variant!r}")
