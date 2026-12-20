"""Decision-boundary-partitioned hidden-state clustering DFA extraction from a trained Vanilla RNN."""

from __future__ import annotations

from collections import Counter, defaultdict
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import torch

from .dfa import ALPHABET, DFA, are_equivalent, minimize_dfa
from .neural_models import VanillaRNNClassifier, collate_batch, get_device


def _short_prefix_probes(max_len: int = 4) -> List[str]:
    """Generate exhaustive binary prefixes up to `max_len` (31 strings for max_len=4)."""
    probes: List[str] = [""]
    for length in range(1, max_len + 1):
        for i in range(1 << length):
            probes.append(format(i, f"0{length}b"))
    return probes


def extract_dfa_from_rnn(
    rnn: VanillaRNNClassifier,
    target_dfa: DFA,
    sample_strings: List[str],
    test_standard: List[Tuple[str, int]],
    test_2x: List[Tuple[str, int]],
    test_5x: List[Tuple[str, int]],
    k: Optional[int] = None,
    max_k: int = 24,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Extract a minimal DFA from a trained VanillaRNNClassifier via decision-boundary-partitioned
    K-Means clustering:
      1. Augment `sample_strings` with exhaustive binary prefixes up to length 4 (unlabelled probes
         queried strictly against the RNN) so root transitions are always represented.
      2. Partition collected hidden states into ACCEPT (p >= 0.5) and REJECT (p < 0.5) subsets so
         opposite-label states can never merge into a single cluster (eliminating 1-state collapses
         and empty-string start-state flips).
      3. Fit separate K-Means models inside ACCEPT and REJECT partitions (`k_pos + k_neg = k`),
         selecting `k` by fidelity-then-silhouette over a compact candidate grid unless `k` is given.
      4. Build transitions via trajectory majority vote with single-step RNN centroid fallback
         (preserving the RNN's predicted acceptance partition on fallback steps).
      5. Minimize via Hopcroft and evaluate exact equivalence + closeness + RNN fidelity.
    """
    t0 = time.perf_counter()
    dev = device or get_device()
    rnn.to(dev)
    rnn.eval()

    # Build deduplicated trajectory string list with short prefix probes first
    seen_s: Set[str] = set()
    subset_strings: List[str] = []
    for s in _short_prefix_probes(4) + list(sample_strings):
        if s not in seen_s:
            seen_s.add(s)
            subset_strings.append(s)
            if len(subset_strings) >= 600:
                break

    trajectories = rnn.get_sequence_hidden_states(subset_strings, dev)

    all_vectors: List[np.ndarray] = []
    all_probs: List[float] = []
    traj_indices: List[Tuple[str, int, int]] = []  # (string, start_offset, length)
    bos_vector: Optional[np.ndarray] = None
    bos_prob = 0.0

    for s, h_seq, p_seq in trajectories:
        start_offset = len(all_vectors)
        for step_idx in range(h_seq.shape[0]):
            all_vectors.append(h_seq[step_idx])
            all_probs.append(float(p_seq[step_idx]))
        if s == "" and bos_vector is None:
            bos_vector = h_seq[0]
            bos_prob = float(p_seq[0])
        traj_indices.append((s, start_offset, h_seq.shape[0]))

    if bos_vector is None:
        bos_vector = all_vectors[0]
        bos_prob = all_probs[0]

    X = np.vstack(all_vectors).astype(np.float64)
    probs_arr = np.asarray(all_probs, dtype=np.float64)
    is_pos = probs_arr >= 0.5

    # Ground-truth RNN final prediction on each probed string (for leak-free fidelity k selection)
    probe_rnn_preds = [
        1 if all_probs[offset + seq_len - 1] >= 0.5 else 0
        for _s, offset, seq_len in traj_indices
    ]

    # Constant-RNN edge case: RNN predicts only a single class across all prefixes
    if bool(np.all(is_pos)) or not bool(np.any(is_pos)):
        ext_dfa = DFA(
            states=[0],
            transitions={0: {"0": 0, "1": 0}},
            start_state=0,
            accept_states={0} if bos_prob >= 0.5 else set(),
            name="Extracted-RNN-DFA",
        )
        eq, ce = are_equivalent(ext_dfa, target_dfa)
        return {
            "dfa": ext_dfa,
            "raw_clusters": 1,
            "chosen_k": 1,
            "minimized_states": 1,
            "silhouette_score": 0.0,
            "k_sweep": [],
            "exact_equivalent": eq,
            "counterexample": ce,
            "acc_standard": round(ext_dfa.evaluate_accuracy(test_standard), 4),
            "acc_2x": round(ext_dfa.evaluate_accuracy(test_2x), 4),
            "acc_5x": round(ext_dfa.evaluate_accuracy(test_5x), 4),
            "rnn_fidelity_standard": round(
                _agreement_with_rnn(ext_dfa, rnn, test_standard, dev), 4
            ),
            "cluster_points_2d": [],
            "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Deduplicate near-identical vectors separately within each decision partition
    def _unique_rows(arr: np.ndarray, max_fit: int = 750) -> np.ndarray:
        rounded = np.round(arr, decimals=4)
        _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
        uniq = arr[np.sort(uniq_idx)]
        if len(uniq) > max_fit:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(uniq), size=max_fit, replace=False)
            return uniq[np.sort(sel)]
        return uniq

    X_pos_fit = _unique_rows(X[is_pos])
    X_neg_fit = _unique_rows(X[~is_pos])
    n_pos_u = len(X_pos_fit)
    n_neg_u = len(X_neg_fit)
    total_u = n_pos_u + n_neg_u

    def _fit_partitioned(
        cand_k: int, n_init: int = 3
    ) -> Tuple[DFA, np.ndarray, KMeans, KMeans, int, int, float, float, float]:
        # Proportional split across ACCEPT / REJECT with at least 1 cluster in each partition
        ideal_pos = int(round(cand_k * (n_pos_u / max(1, total_u))))
        k_pos = max(1, min(n_pos_u, ideal_pos))
        k_neg = max(1, min(n_neg_u, cand_k - k_pos))
        # Re-balance remainder if one partition hit its sample cap
        rem = cand_k - (k_pos + k_neg)
        if rem > 0 and k_pos < n_pos_u:
            add = min(rem, n_pos_u - k_pos)
            k_pos += add
            rem -= add
        if rem > 0 and k_neg < n_neg_u:
            add = min(rem, n_neg_u - k_neg)
            k_neg += add

        km_pos = KMeans(n_clusters=k_pos, n_init=n_init, random_state=seed).fit(X_pos_fit)
        km_neg = KMeans(n_clusters=k_neg, n_init=n_init, random_state=seed).fit(X_neg_fit)

        # Assign every hidden vector strictly inside its own RNN decision partition
        cluster_ids = np.empty(len(X), dtype=np.int64)
        cluster_ids[is_pos] = km_pos.predict(X[is_pos])
        cluster_ids[~is_pos] = km_neg.predict(X[~is_pos]) + k_pos

        centroids = np.vstack([km_pos.cluster_centers_, km_neg.cluster_centers_]).astype(np.float64)
        total_clusters = k_pos + k_neg

        bos_vec = bos_vector.reshape(1, -1).astype(np.float64)
        if bos_prob >= 0.5:
            bos_cluster = int(km_pos.predict(bos_vec)[0])
        else:
            bos_cluster = int(km_neg.predict(bos_vec)[0]) + k_pos

        # Tally empirical transitions across trajectories
        trans_votes: Dict[Tuple[int, str], Counter] = defaultdict(Counter)
        for s, offset, _seq_len in traj_indices:
            for i, ch in enumerate(s):
                u_c = int(cluster_ids[offset + i])
                v_c = int(cluster_ids[offset + i + 1])
                trans_votes[(u_c, ch)][v_c] += 1

        # Build transition table; fallback uses one RNN step from centroid within its predicted partition
        transitions: Dict[int, Dict[str, int]] = {c: {} for c in range(total_clusters)}
        for sym in ALPHABET:
            next_h = rnn.step_hidden_from_vectors(centroids, sym, dev).astype(np.float64)
            next_probs = rnn.predict_from_hidden(next_h, dev)
            fb_pos = km_pos.predict(next_h)
            fb_neg = km_neg.predict(next_h) + k_pos
            for c in range(total_clusters):
                votes = trans_votes.get((c, sym))
                if votes:
                    transitions[c][sym] = int(votes.most_common(1)[0][0])
                else:
                    transitions[c][sym] = int(fb_pos[c] if float(next_probs[c]) >= 0.5 else fb_neg[c])

        accept_states: Set[int] = set(range(k_pos))
        raw_dfa = DFA(
            states=list(range(total_clusters)),
            transitions=transitions,
            start_state=bos_cluster,
            accept_states=accept_states,
            name="Extracted-RNN-Raw",
        )
        ext_dfa = minimize_dfa(raw_dfa, name="Extracted-RNN-DFA")

        # Leak-free fidelity against the RNN on the probed strings
        matches = 0
        for (s, _offset, _seq_len), r_pred in zip(traj_indices, probe_rnn_preds):
            if int(ext_dfa.accepts(s)) == r_pred:
                matches += 1
        train_fidelity = matches / max(1, len(traj_indices))

        # Silhouette over the combined unique fit matrix
        X_fit_comb = np.vstack([X_pos_fit, X_neg_fit])
        lbls_comb = np.concatenate([km_pos.labels_, km_neg.labels_ + k_pos])
        if 2 <= len(set(lbls_comb)) < len(X_fit_comb):
            sil = float(
                silhouette_score(
                    X_fit_comb,
                    lbls_comb,
                    sample_size=min(600, len(X_fit_comb)),
                    random_state=seed,
                )
            )
        else:
            sil = 0.0

        inertia = float(km_pos.inertia_ + km_neg.inertia_)
        return ext_dfa, centroids, km_pos, km_neg, k_pos, total_clusters, sil, train_fidelity, inertia

    k_sweep: List[Dict[str, Any]] = []
    if k is not None:
        chosen_k = max(2, min(k, total_u))
        ext_dfa, _centroids, km_pos, km_neg, k_pos, actual_k, sil, train_fid, inertia = (
            _fit_partitioned(chosen_k, n_init=8)
        )
        k_sweep.append(
            {
                "k": actual_k,
                "silhouette": round(sil, 4),
                "fidelity": round(train_fid, 4),
                "inertia": round(inertia, 3),
            }
        )
        chosen_k = actual_k
    else:
        upper_k = min(max_k, max(6, len(target_dfa.states) + 4), total_u)
        upper_k = max(2, upper_k)
        # Concise grid: every integer from 2..min(16, upper_k), then step by 2 up to upper_k
        cand_list = list(range(2, min(16, upper_k) + 1))
        if upper_k > 16:
            cand_list.extend(range(18, upper_k + 1, 2))
            if cand_list[-1] != upper_k:
                cand_list.append(upper_k)

        best_key: Optional[Tuple[float, float, int]] = None
        best_tuple = None
        for cand_k in cand_list:
            tup = _fit_partitioned(cand_k, n_init=3)
            _dfa_c, _cen, _kmp, _kmn, _kp, actual_k, sil_c, fid_c, inertia_c = tup
            k_sweep.append(
                {
                    "k": actual_k,
                    "silhouette": round(sil_c, 4),
                    "fidelity": round(fid_c, 4),
                    "inertia": round(inertia_c, 3),
                }
            )
            score_key = (round(fid_c, 3), round(sil_c, 3), -actual_k)
            if best_key is None or score_key > best_key:
                best_key = score_key
                best_tuple = tup

        assert best_tuple is not None
        ext_dfa, _centroids, km_pos, km_neg, k_pos, chosen_k, sil, train_fid, _inertia = best_tuple

    eq, ce = are_equivalent(ext_dfa, target_dfa)
    acc_std = ext_dfa.evaluate_accuracy(test_standard)
    acc_2x = ext_dfa.evaluate_accuracy(test_2x)
    acc_5x = ext_dfa.evaluate_accuracy(test_5x)
    fidelity_std = _agreement_with_rnn(ext_dfa, rnn, test_standard, dev)

    # 2D PCA projection for visualization (balanced sample up to 300 points)
    pca_points: List[Dict[str, Any]] = []
    if X.shape[1] >= 2:
        X_vis = np.vstack([X_pos_fit[:150], X_neg_fit[:150]])
        vis_is_pos = np.concatenate(
            [
                np.ones(min(150, len(X_pos_fit)), dtype=bool),
                np.zeros(min(150, len(X_neg_fit)), dtype=bool),
            ]
        )
        pca = PCA(n_components=2, random_state=seed)
        coords_all = pca.fit_transform(X_vis)
        lbls_vis = np.empty(len(X_vis), dtype=np.int64)
        if np.any(vis_is_pos):
            lbls_vis[vis_is_pos] = km_pos.predict(X_vis[vis_is_pos])
        if np.any(~vis_is_pos):
            lbls_vis[~vis_is_pos] = km_neg.predict(X_vis[~vis_is_pos]) + k_pos
        probs_vis = rnn.predict_from_hidden(X_vis, dev)
        for idx in range(len(coords_all)):
            pca_points.append(
                {
                    "x": round(float(coords_all[idx, 0]), 4),
                    "y": round(float(coords_all[idx, 1]), 4),
                    "cluster": int(lbls_vis[idx]),
                    "accept_prob": round(float(probs_vis[idx]), 3),
                }
            )

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "dfa": ext_dfa,
        "raw_clusters": chosen_k,
        "chosen_k": chosen_k,
        "minimized_states": len(ext_dfa.states),
        "silhouette_score": round(float(sil), 4),
        "k_sweep": k_sweep,
        "exact_equivalent": eq,
        "counterexample": ce,
        "acc_standard": round(acc_std, 4),
        "acc_2x": round(acc_2x, 4),
        "acc_5x": round(acc_5x, 4),
        "rnn_fidelity_standard": round(fidelity_std, 4),
        "cluster_points_2d": pca_points,
        "runtime_ms": round(runtime_ms, 2),
    }


@torch.no_grad()
def _agreement_with_rnn(
    ext_dfa: DFA,
    rnn: VanillaRNNClassifier,
    dataset: List[Tuple[str, int]],
    device: torch.device,
) -> float:
    """Measure how closely `ext_dfa` matches the RNN's own predictions (fidelity)."""
    if not dataset:
        return 0.0
    rnn.eval()
    matches = 0
    total = 0
    batch_size = 128
    for i in range(0, len(dataset), batch_size):
        chunk = dataset[i : i + batch_size]
        x, lengths, _ = collate_batch(chunk, device)
        logits = rnn(x, lengths)
        rnn_preds = (torch.sigmoid(logits) >= 0.5).cpu().numpy()
        for (s, _), r_pred in zip(chunk, rnn_preds):
            if int(ext_dfa.accepts(s)) == int(r_pred):
                matches += 1
            total += 1
    return matches / total if total > 0 else 0.0
