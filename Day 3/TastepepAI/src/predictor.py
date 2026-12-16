"""PyTorch/sklearn-free inference engine for TastePepAI using ONNX Runtime + BioPython + NumPy.

Serves:
  1. SpepToxPred: 5-model weighted voting ensemble (`RF 0.3, LGBM 0.1, XGB 0.2, KNN 0.2, LR 0.2`)
     running purely via ONNX Runtime.
  2. LA-VAE: Loss-supervised Adaptive VAE (`encoder.onnx` + `decoder.onnx`) with bilateral
     positive/negative latent distance screening, VAE uncertainty confidence, Needleman-Wunsch
     homology clustering, and TastePepMap database lookup.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.features import (
    TOX_MAX_LEN,
    VAE_MAX_LEN,
    cluster_sequences_nw,
    compute_model_feature_matrix,
    decode_vae_probs,
    encode_vae_sequences,
    match_taste_patterns,
    parse_taste_patterns,
    peptide_physchem,
    taste_code_to_names,
    validate_peptide,
)


def resolve_model_dir(model_dir: str | Path = "models") -> Path:
    p = Path(model_dir)
    if (p / "serving" / "config.json").exists():
        return p / "serving"
    return p


class Predictor:
    def __init__(self, model_dir: str | Path = "models"):
        d = resolve_model_dir(model_dir)
        self.model_dir = d
        with open(d / "config.json", encoding="utf-8") as f:
            self.config = json.load(f)

        self.tox_weights: dict[str, float] = self.config["tox_weights"]
        self.tox_threshold: float = float(self.config.get("tox_threshold", 0.5))
        self.tox_indices: dict[str, list[int]] = self.config["tox_selected_indices"]
        self.tox_scalers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, vals in self.config.get("tox_scalers", {}).items():
            sc = np.asarray(vals["scale"], dtype=np.float32)
            self.tox_scalers[name] = (
                np.asarray(vals["mean"], dtype=np.float32),
                np.where(sc == 0.0, np.float32(1.0), sc),
            )

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess_opts = opts

        self.tox_sessions: dict[str, ort.InferenceSession] = {}
        for name, weight in self.tox_weights.items():
            if weight <= 0:
                continue
            onnx_rel = self.config["tox_onnx_files"][name]
            self.tox_sessions[name] = ort.InferenceSession(
                str(d / onnx_rel), sess_options=opts, providers=["CPUExecutionProvider"]
            )

        self.lavae_bundles: dict[str, dict] = {}
        for key, meta in self.config.get("lavae_models", {}).items():
            mdir = d / meta["dir"]
            enc_sess = ort.InferenceSession(
                str(mdir / "encoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            dec_sess = ort.InferenceSession(
                str(mdir / "decoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            bank = np.load(mdir / "latent_bank.npz", allow_pickle=False)
            self.lavae_bundles[key] = {
                "meta": meta,
                "encoder": enc_sess,
                "decoder": dec_sess,
                "z_mean": bank["z_mean"].astype(np.float32),
                "taste_codes": bank["taste_codes"].tolist(),
                "sequences": bank["sequences"].tolist(),
            }

        self.taste_peptides: list[dict] = []
        univ = self.lavae_bundles.get("universal")
        if univ is not None:
            for code, seq in zip(univ["taste_codes"], univ["sequences"]):
                self.taste_peptides.append(
                    {"sequence": seq, "taste_code": code, "tastes": taste_code_to_names(code)}
                )

    def _run_tox_model(self, name: str, sequences: list[str]) -> np.ndarray:
        X_raw = compute_model_feature_matrix(sequences, name)
        X_sel = X_raw[:, self.tox_indices[name]].astype(np.float32)
        if name in self.tox_scalers:
            mean, scale = self.tox_scalers[name]
            X_sel = (X_sel - mean) / scale
        sess = self.tox_sessions[name]
        input_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {input_name: X_sel})
        probs = np.asarray(outputs[1], dtype=np.float32)
        return probs[:, 1]

    def predict_toxicity_batch(
        self, sequences: list[str], validate: bool = True
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Predict toxic probability (`0..1`) for a batch of peptides (`<= 25 AA`)."""
        if not sequences:
            return np.empty((0,), dtype=np.float32), {}
        cleaned: list[str] = []
        for s in sequences:
            if validate:
                c = validate_peptide(s, max_len=TOX_MAX_LEN, min_len=1)
                if c is None:
                    raise ValueError(
                        f"Invalid peptide sequence {s!r}: must be 1-{TOX_MAX_LEN} standard amino acids."
                    )
                cleaned.append(c)
            else:
                cleaned.append(str(s).strip().upper())

        total = np.zeros(len(cleaned), dtype=np.float32)
        per_model: dict[str, np.ndarray] = {}
        weight_sum = sum(w for w in self.tox_weights.values() if w > 0)
        for name, weight in self.tox_weights.items():
            if weight <= 0:
                continue
            p_pos = self._run_tox_model(name, cleaned)
            per_model[name] = p_pos
            total += (weight / weight_sum) * p_pos
        return total, per_model

    def predict_toxicity(self, sequence: str, include_physchem: bool = True) -> dict:
        """Predict short-peptide toxicity and optional physicochemical descriptors."""
        clean = validate_peptide(sequence, max_len=TOX_MAX_LEN, min_len=1)
        if clean is None:
            raise ValueError(
                f"Invalid peptide sequence {sequence!r}: must be 1-{TOX_MAX_LEN} standard amino acids."
            )
        probs, per_model = self.predict_toxicity_batch([clean], validate=False)
        tox_prob = float(probs[0])
        is_toxic = tox_prob >= self.tox_threshold
        out = {
            "sequence": clean,
            "length": len(clean),
            "toxicity_probability": round(tox_prob, 4),
            "non_toxic_probability": round(1.0 - tox_prob, 4),
            "toxicity_status": "Toxic" if is_toxic else "Non-toxic",
            "is_toxic": bool(is_toxic),
            "model_probabilities": {k: round(float(v[0]), 4) for k, v in per_model.items()},
        }
        if include_physchem:
            out["physicochemical"] = peptide_physchem(clean)
        return out

    def _select_lavae_bundle(self, patterns: list[str]) -> tuple[str, dict]:
        norm = ",".join(patterns)
        for key, bundle in self.lavae_bundles.items():
            if key != "universal" and bundle["meta"].get("pattern") == norm:
                return key, bundle
        if "universal" in self.lavae_bundles:
            return "universal", self.lavae_bundles["universal"]
        first_key = next(iter(self.lavae_bundles))
        return first_key, self.lavae_bundles[first_key]

    @staticmethod
    def _knn_euclidean(gen_z: np.ndarray, ref_z: np.ndarray, k: int = 5) -> np.ndarray:
        # Squared Euclidean identity: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        a2 = np.sum(gen_z * gen_z, axis=1, keepdims=True)
        b2 = np.sum(ref_z * ref_z, axis=1, keepdims=True).T
        sq = np.maximum(a2 + b2 - 2.0 * (gen_z @ ref_z.T), 0.0)
        dists = np.sqrt(sq)
        k_eff = min(k, ref_z.shape[0])
        nearest = np.partition(dists, k_eff - 1, axis=1)[:, :k_eff]
        return nearest.mean(axis=1)

    def design_peptides(
        self,
        pattern: str = "x10xx,xx01x,xx0x1",
        n_samples: int = 1000,
        top_fraction: float = 0.25,
        cluster_threshold: float = 70.0,
        max_candidates: int = 20,
        only_non_toxic: bool = False,
        min_length: int = 2,
        seed: int | None = 42,
    ) -> dict:
        """Run end-to-end TastePepAI design: LA-VAE -> contrastive filter -> NW cluster -> SpepToxPred -> physchem."""
        patterns = parse_taste_patterns(pattern)
        bundle_name, bundle = self._select_lavae_bundle(patterns)
        latent_dim = int(bundle["meta"]["latent_dim"])

        codes = bundle["taste_codes"]
        z_bank = bundle["z_mean"]
        use_negative = any("0" in p for p in patterns)

        pos_mask = np.array([match_taste_patterns(c, patterns) for c in codes], dtype=bool)
        if not pos_mask.any():
            raise ValueError(f"No reference peptides in curated dataset match pattern {pattern!r}.")
        pos_z = z_bank[pos_mask]
        neg_z = z_bank[~pos_mask] if (use_negative and (~pos_mask).any()) else None

        rng = np.random.default_rng(seed)
        z_rand = rng.normal(size=(n_samples, latent_dim)).astype(np.float32)

        dec_sess = bundle["decoder"]
        enc_sess = bundle["encoder"]
        x_probs = dec_sess.run(["probs"], {dec_sess.get_inputs()[0].name: z_rand})[0]
        raw_seqs = decode_vae_probs(x_probs, min_len=min_length)

        valid_pairs = [(i, s) for i, s in enumerate(raw_seqs) if s]
        if not valid_pairs:
            return {
                "pattern": ",".join(patterns),
                "lavae_model": bundle_name,
                "n_sampled": int(n_samples),
                "n_valid": 0,
                "n_screened": 0,
                "n_clusters": 0,
                "candidates": [],
            }

        valid_seqs = [s for _, s in valid_pairs]
        x_onehot = encode_vae_sequences(valid_seqs, max_len=VAE_MAX_LEN)
        z_mean_gen, z_log_var_gen = enc_sess.run(
            ["z_mean", "z_log_var"], {enc_sess.get_inputs()[0].name: x_onehot}
        )
        # Paper Eq. / 02_LA-VAE_uncertainty_quantification.py confidence formula:
        uncertainty = np.mean(np.exp(np.clip(z_log_var_gen, -20.0, 20.0)), axis=1)
        vae_conf = 1.0 / (1.0 + np.exp(np.clip(uncertainty - 5.0, -50.0, 50.0)))

        avg_pos = self._knn_euclidean(z_mean_gen, pos_z, k=5)
        if neg_z is not None and len(neg_z) > 0:
            avg_neg = self._knn_euclidean(z_mean_gen, neg_z, k=5)
            diff_pos_neg = avg_pos - avg_neg
            order = np.argsort(diff_pos_neg)
        else:
            avg_neg = None
            diff_pos_neg = None
            order = np.argsort(avg_pos)

        n_keep = max(1, int(len(valid_seqs) * top_fraction))
        screened: list[dict] = []
        seen_seqs: set[str] = set()
        for idx in order[:n_keep]:
            seq = valid_seqs[int(idx)]
            if seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            entry = {
                "sequence": seq,
                "length": len(seq),
                "vae_confidence": round(float(vae_conf[idx]), 4),
                "avg_dist_to_positive": round(float(avg_pos[idx]), 4),
            }
            if avg_neg is not None and diff_pos_neg is not None:
                entry["avg_dist_to_negative"] = round(float(avg_neg[idx]), 4)
                entry["diff_avg_dist_pos_neg"] = round(float(diff_pos_neg[idx]), 4)
            screened.append(entry)

        # Cap input to pairwise NW clustering so latency stays predictable on CPU web tiers.
        cluster_pool = screened[: min(len(screened), 150)]
        clusters = cluster_sequences_nw(cluster_pool, threshold=cluster_threshold)
        if neg_z is not None:
            clusters.sort(key=lambda c: c["diff_avg_dist_pos_neg"])
        else:
            clusters.sort(key=lambda c: c["avg_dist_to_positive"])

        tox_probs, _ = self.predict_toxicity_batch([c["sequence"] for c in clusters], validate=False)
        known_seqs = set(bundle["sequences"])
        enriched: list[dict] = []
        for cand, t_prob in zip(clusters, tox_probs):
            is_toxic = float(t_prob) >= self.tox_threshold
            if only_non_toxic and is_toxic:
                continue
            item = dict(cand)
            item["toxicity_probability"] = round(float(t_prob), 4)
            item["toxicity_status"] = "Toxic" if is_toxic else "Non-toxic"
            item["is_novel"] = cand["sequence"] not in known_seqs
            item["physicochemical"] = peptide_physchem(cand["sequence"])
            enriched.append(item)
            if len(enriched) >= max_candidates:
                break

        return {
            "pattern": ",".join(patterns),
            "mode": "multiple" if len(patterns) > 1 else "single",
            "taste_avoidance": bool(use_negative),
            "lavae_model": bundle_name,
            "n_positive_ref": int(pos_z.shape[0]),
            "n_negative_ref": int(neg_z.shape[0]) if neg_z is not None else 0,
            "n_sampled": int(n_samples),
            "n_valid": int(len(valid_seqs)),
            "n_screened": int(len(screened)),
            "n_clusters": int(len(clusters)),
            "candidates": enriched,
        }

    def search_peptides(
        self, sequence: str = "", taste: str = "", limit: int = 50
    ) -> list[dict]:
        """Query the curated TastePepMap reference dataset (1,131 peptides)."""
        seq_q = sequence.strip().upper()
        taste_q = [t.strip().lower() for t in taste.split(",") if t.strip()]
        matches: list[dict] = []
        for entry in self.taste_peptides:
            if seq_q and seq_q not in entry["sequence"]:
                continue
            if taste_q and not all(t in entry["tastes"] for t in taste_q):
                continue
            matches.append(
                {
                    **entry,
                    "length": len(entry["sequence"]),
                }
            )
            if len(matches) >= limit:
                break
        return matches
