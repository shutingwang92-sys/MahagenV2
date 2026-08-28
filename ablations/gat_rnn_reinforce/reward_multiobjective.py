 #!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import os, json, math, tempfile, csv
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
from collections import OrderedDict
import numpy as np
import joblib
import torch
import argparse
torch.serialization.add_safe_globals([argparse.Namespace, np.core.multiarray._reconstruct])
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Crippen
from rdkit.Chem import rdMolDescriptors as rdmd

# SELFIES optional
try:
    import selfies as sf
except Exception:
    class sf:  # type: ignore
        @staticmethod
        def decoder(x: str) -> str:
            return x

# VGAE optional
try:
    from vgae_density import VGAEDensityScorer as _VGAEDensityScorer  # type: ignore
except Exception:
    _VGAEDensityScorer = None  # type: ignore

try:
    from z_generator_stub import load_vgae_model as _load_vgae_model  # type: ignore
except Exception:
    _load_vgae_model = None  # type: ignore


def _synthetic_accessibility_score(mol: Chem.Mol) -> float:
    if mol is None:
        return 10.0
    try:
        n_atoms = mol.GetNumHeavyAtoms()
        n_arom = rdmd.CalcNumAromaticRings(mol)
        n_aliph = rdmd.CalcNumAliphaticRings(mol)
        n_rings = rdmd.CalcNumRings(mol)
        n_bridge = rdmd.CalcNumBridgeheadAtoms(mol)
        n_spiro = rdmd.CalcNumSpiroAtoms(mol)
        n_chiral = rdmd.CalcNumAtomStereoCenters(mol)
        hetero = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
        clogp = float(Crippen.MolLogP(mol))
        ring_fragment = 0.3 * (n_arom + n_aliph) + 0.5 * n_arom + 0.5 * n_bridge + 0.4 * n_spiro
        complexity = (
            0.007 * n_atoms ** 1.3
            + 0.3 * n_chiral
            + 0.5 * n_bridge
            + 0.4 * n_spiro
            + 0.1 * max(0, n_rings - 3)
        )
        raw = (
            1.5
            + 0.02 * max(0, n_atoms - 10)
            + complexity
            + 0.05 * max(0.0, clogp - 3.0)
            - 0.2 * ring_fragment
            - 0.02 * min(hetero, 15)
        )
        return float(np.clip(raw, 1.0, 10.0))
    except Exception:
        return 10.0


# ======================
# Config
# ======================
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class MultiObjConfig:
    targets: List[str]
    goals:   List[str]
    weights: List[float]

    target_values: Optional[List[Optional[float]]] = None
    use_zscore: bool = False
    zscore: Optional[bool] = None
    property_caps: Optional[Dict[str, float]] = None

    invalid_penalty: float = -10.0
    unique_bonus: float = 0.0
    clean_neutral_bonus: float = 0.0
    sa_bonus: float = 0.0
    sa_bonus_threshold: float = 5.0

    predictor_path: Optional[str] = None
    predictor_stats_path: Optional[str] = None
    featurizer: str = "morgan2048"
    predictor_output_transform: Optional[str] = None
    predictor_transform_targets: Optional[List[str]] = None

    # VGAE /
    vgae_ckpt: Optional[str] = None
    vgae_mean_path: Optional[str] = None
    vgae_cov_path: Optional[str]  = None
    vgae_zbank_path: Optional[str] = None
    vgae_weight: float = 0.0
    vgae_reward_mode: str = "raw"     # "raw" | "norm" | "hinge_norm"
    vgae_reward_threshold: Optional[float] = None
    vgae_gate: str = "off"          # "off" | "threshold:<s_thr>" | "quantile:<q>" | "shared"
    vgae_warmup: int = 0
    vgae_anneal: Optional[str] = None  # "cosine:lo,hi[,steps]"

    # & threshold
    gate_metric: str = "euclid"                  # "euclid" | "maha"
    vgae_gate_stats_path: Optional[str] = None   # gate_stats.npz mu/cov/Si/s_thr/optional teacher_s_quantiles
    reward_tighten_q: Optional[float] = None     # reward for example 0.35

    # gate_stats
    offline_csv: Optional[str] = None
    offline_col: str = "selfies"

    # translated comment
    len_target: Optional[int] = None
    len_lambda: float = 0.0
    len_lambda_quad: float = 0.0
    ha_target: Optional[int] = None
    ha_lambda: float = 0.0
    ha_lambda_quad: float = 0.0
    aromatic_ring_target: Optional[int] = None
    aromatic_ring_lambda: float = 0.0
    aromatic_frac_target: Optional[float] = None
    aromatic_frac_lambda: float = 0.0
    min_reward_tokens: Optional[int] = None
    short_token_penalty: float = 0.0
    min_heavy_atoms: Optional[int] = None
    light_atom_penalty: float = 0.0

    # penalty
    dupe_penalty: float = 0.0
    dupe_escalate: bool = False
    dupe_window: int = 5000
    dupe_canonical: bool = True

    # VGAE default
    vgae_center: bool = True
    vgae_zscore: bool = True

    # optional
    heur_weight: float = 1.0
    heur_ob_lo: float = -20.0
    heur_ob_hi: float = 5.0
    heur_max_hfrac: float = 0.33
    heur_min_nitro_total: int = 3
    heur_min_nitramine: int = 1
    heur_min_nitrate: int = 1
    heur_min_rings: int = 1
    heur_min_hetero_rings: int = 1

    heur_w_ob: float = 0.6
    heur_w_nitro: float = 0.4
    heur_w_rings: float = 0.5
    heur_w_compact: float = 0.25
    heur_w_hfrac: float = 0.3


# ======================
# Featurization / Predictor
# ======================
def _morgan2048(smiles_list: List[str]) -> np.ndarray:
    fps = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            fps.append(np.zeros(2048, dtype=np.float32))
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048)
            arr = np.zeros((1, 2048), dtype=np.int8)
            Chem.DataStructs.ConvertToNumpyArray(fp, arr[0])
            fps.append(arr[0].astype(np.float32))
    return np.vstack(fps)


def _featurize(smiles_list: List[str], name: str) -> np.ndarray:
    name = (name or "none").lower()
    if name in ("none", "", "off"):
        raise RuntimeError("featurizer disabled")
    if name == "morgan2048":
        return _morgan2048(smiles_list)
    raise ValueError(f"Unknown featurizer: {name}")


class _PredictorWrapper:
    def __init__(self, model_path: str, featurizer: str = "morgan2048"):
        self.model_path = model_path
        self.featurizer = featurizer
        self.backend = "chemprop"  # force chemprop

        # -----------------------------------------------------------
        # translated comment
        # -----------------------------------------------------------
        def _find_chemprop_args_json(p: str) -> Optional[str]:
            import glob, os
            d = p if os.path.isdir(p) else os.path.dirname(p)
            cands = []
            for depth in range(3):  # / / args.json
                dd = d if depth == 0 else os.path.abspath(os.path.join(d, *([".."] * depth)))
                cands += glob.glob(os.path.join(dd, "args.json"))
                cands += glob.glob(os.path.join(dd, "train_args.json"))
            return cands[0] if cands else None

        # -----------------------------------------------------------
        # 2. path
        # -----------------------------------------------------------
        is_pt = str(model_path).endswith(".pt")
        is_dir = os.path.isdir(model_path)

        if not (is_pt or is_dir):
            raise ValueError(
                f"强制使用 Chemprop:predictor 路径必须是 .pt 或 checkpoint_dir,但得到: {model_path}"
            )

        try:
            import chemprop  # noqa: F401
            from chemprop.train import make_predictions, load_model
            from chemprop.args import PredictArgs
        except Exception as e:
            raise RuntimeError(
                "强制使用 Chemprop 但当前环境无法导入 chemprop 或其接口不匹配。"
            ) from e

        self._cp_make_predictions = make_predictions
        self._cp_load_model = load_model

        # -----------------------------------------------------------
        # 3. args.json configuration ( features_generator)
        # -----------------------------------------------------------
        feats_gen: List[str] = []
        no_feats_scaling: bool = False
        
        aj = _find_chemprop_args_json(model_path)
        if aj and os.path.exists(aj):
            try:
                with open(aj, "r", encoding="utf-8") as f:
                    train_cfg = json.load(f)
                fg = train_cfg.get("features_generator") or train_cfg.get("features_generators")
                if isinstance(fg, str):
                    feats_gen = [fg]
                elif isinstance(fg, list):
                    feats_gen = fg

                if "features_scaling" in train_cfg:
                    no_feats_scaling = (not bool(train_cfg["features_scaling"]))
                elif "no_features_scaling" in train_cfg:
                    no_feats_scaling = bool(train_cfg["no_features_scaling"])
            except Exception:
                pass

        # -----------------------------------------------------------
        # 4. buildparameter
        # -----------------------------------------------------------
        # args_list
        args_list: List[str] = []

        # (A) path
        if is_dir:
            args_list += ["--checkpoint_dir", model_path]
        else:
            args_list += ["--checkpoint_path", model_path]

        # (B) ( )
        if feats_gen:
            for fg in feats_gen:
                args_list += ["--features_generator", fg]
            
            # (C)
            if "rdkit_2d_normalized" in feats_gen:
                args_list += ["--no_features_scaling"]
            elif no_feats_scaling:
                args_list += ["--no_features_scaling"]

        # (D) (chemprop )
        self._tmpdir = tempfile.mkdtemp(prefix="chemprop_tmp_")
        self._test_csv = os.path.join(self._tmpdir, "test.csv")
        self._preds_csv = os.path.join(self._tmpdir, "preds.csv")
        
        # dummy
        with open(self._test_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["smiles"])
            w.writerow(["C"])

        # (E) parameter
        args_list += [
            "--test_path", self._test_csv,
            "--preds_path", self._preds_csv,
            "--num_workers", "0",
            "--batch_size", "256",
        ]

        # -----------------------------------------------------------
        # 5. parameter
        # -----------------------------------------------------------
        try:
            self._cp_args = PredictArgs().parse_args(args_list)
            # translated comment
            if hasattr(self._cp_args, "smiles_columns"):
                self._cp_args.smiles_columns = ["smiles"]
            else:
                self._cp_args.smiles_column = "smiles"
        except Exception as e:
            # parameter
            print(f"DEBUG: Failed args_list: {args_list}")
            raise RuntimeError(
                "Chemprop PredictArgs 构建失败（可能是 chemprop 版本/API 不匹配，或参数不兼容）。"
            ) from e

        # make_predictions 在未提供 model_objects 时会反复 load_model(args)。
        # 训练中 score_one() 调用非常频繁，这会同时放大延迟和内存占用。
        original_torch_load = torch.load
        def _chemprop_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_torch_load(*args, **kwargs)
        try:
            torch.load = _chemprop_torch_load
            self._cp_model_objects = self._cp_load_model(self._cp_args, generator=False)
        except Exception as e:
            raise RuntimeError("Chemprop 模型预加载失败。") from e
        finally:
            torch.load = original_torch_load

    # -----------------------------------------------------------
    # Note predict __init__ ( 4 ) __init__
    # -----------------------------------------------------------
    def predict(self, smiles: List[str]) -> np.ndarray:
        try:
            smi2d = [[s] for s in smiles]
            preds = self._cp_make_predictions(
                args=self._cp_args,
                smiles=smi2d,
                model_objects=self._cp_model_objects,
            )
            return np.asarray(preds, dtype=np.float32)
        except Exception as e:
            # translated comment
            print(f"\n[CRITICAL ERROR] Crashed on: {smiles[:3]}...")
            import traceback
            traceback.print_exc()
            return [[0.0, 0.0, 0.0, 0.0] for _ in range(len(smiles))]
    

    @staticmethod
    def _extract_predictor(obj: Any) -> Any:  # type: ignore[name-defined]
        if hasattr(obj, "predict"):
            return obj
        if isinstance(obj, dict):
            for k in ("model", "pipeline", "predictor", "estimator"):
                v = obj.get(k)
                if v is not None and hasattr(v, "predict"):
                    return v
            if "models" in obj and isinstance(obj["models"], (list, tuple)):
                models = [m for m in obj["models"] if hasattr(m, "predict")]
                class _Ensemble:
                    def __init__(self, ms): self.ms = ms
                    def predict(self, X):
                        ys = [np.asarray(m.predict(X)) for m in self.ms]
                        return np.mean(np.stack(ys, axis=0), axis=0)
                return _Ensemble(models)
        raise TypeError("Loaded predictor is not usable; need .predict or a dict containing it.")

# ======================
# Stats + Gate
# ======================
class Stats:
    def __init__(self, means: Dict[str, float], stds: Dict[str, float]):
        self.means = {k: float(v) for k, v in means.items()}
        self.stds  = {k: (1.0 if (v is None or float(v) == 0.0) else float(v)) for k, v in stds.items()}

    @staticmethod
    def from_json(path: Optional[str], targets: List[str]) -> "Stats":
        if not path:
            means = {t: 0.0 for t in targets}; stds = {t: 1.0 for t in targets}
            return Stats(means, stds)
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict) and "means" in obj and "stds" in obj:
            means = {t: float(obj["means"][t]) for t in targets}
            stds  = {t: float(obj["stds"][t])  for t in targets}
        elif isinstance(obj, dict) and all(isinstance(v, dict) for v in obj.values()):
            means = {t: float(obj.get(t, {}).get("mean", 0.0)) for t in targets}
            stds  = {t: float(obj.get(t, {}).get("std",  1.0)) for t in targets}
        elif isinstance(obj, dict) and any(k.endswith("_mean") for k in obj.keys()):
            means = {t: float(obj.get(f"{t}_mean", 0.0)) for t in targets}
            stds  = {t: float(obj.get(f"{t}_std",  1.0)) for t in targets}
        elif isinstance(obj, list):
            mp = {d["target"]: float(d["mean"]) for d in obj}
            sp = {d["target"]: float(d["std"])  for d in obj}
            means = {t: mp[t] for t in targets}
            stds  = {t: sp[t] for t in targets}
        else:
            raise ValueError("stats.json 结构不被识别；需要 mean/std per target。")
        return Stats(means, stds)


class VGaeGate:
    def __init__(self, mode: str, threshold: float):
        self.mode = mode
        self.threshold = float(threshold)

    @staticmethod
    def from_string(spec: str) -> Optional["VGaeGate"]:
        spec = (spec or "off").lower().strip()
        if spec == "off":
            return None
        if spec.startswith("threshold:"):
            thr = float(spec.split(":", 1)[1])
            return VGaeGate("threshold", thr)
        return None

    def check(self, s: float) -> Tuple[bool, Dict[str, Any]]:
        ok = (float(s) >= self.threshold)
        return ok, {"gate": self.mode, "threshold": float(self.threshold)}


# ======================
# Reward
# ======================
class MultiObjectiveReward:
    def __init__(self, model_path: str, stats_path: str, cfg: MultiObjConfig,
                 gen_mode: str = "smiles", featurizer: str = "auto"):
        self.cfg = cfg
        self.gen_mode = gen_mode.lower()
        self.featurizer = featurizer

        path = model_path or (cfg.predictor_path or "")
        if not path:
            raise ValueError("必须提供 predictor 模型路径")
        self.pred = _PredictorWrapper(path, cfg.featurizer if featurizer == "auto" else featurizer)

        spath = stats_path or cfg.predictor_stats_path
        self.stats = Stats.from_json(spath, cfg.targets)

        self.mu = None
        self.Si = None
        self._gate_metric = str(getattr(cfg, "gate_metric", "euclid") or "euclid").lower().strip()
        if self._gate_metric not in ("euclid", "maha"):
            self._gate_metric = "euclid"
        gate_stats_thr = None
        self._vgae_reward_mode = str(
            getattr(cfg, "vgae_reward_mode", "raw") or "raw"
        ).lower().strip()
        if self._vgae_reward_mode not in {"raw", "norm", "hinge_norm"}:
            self._vgae_reward_mode = "raw"

        if cfg.vgae_gate_stats_path and os.path.exists(cfg.vgae_gate_stats_path):
            try:
                G = np.load(cfg.vgae_gate_stats_path, allow_pickle=True)
                if "mu" in G and G["mu"] is not None:
                    self.mu = np.asarray(G["mu"], dtype=np.float32).reshape(-1)
                cov = None
                if "cov" in G and G["cov"] is not None:
                    cov = np.asarray(G["cov"], dtype=np.float32)
                if "Si" in G and G["Si"] is not None:
                    self.Si = np.asarray(G["Si"], dtype=np.float32)
                elif cov is not None:
                    self.Si = np.linalg.inv(cov + np.eye(cov.shape[0], dtype=cov.dtype) * 1e-8)
                if "s_thr_reward_eff" in G and G["s_thr_reward_eff"] is not None:
                    thr_val = float(np.asarray(G["s_thr_reward_eff"]).reshape(-1)[0])
                    if np.isfinite(thr_val):
                        gate_stats_thr = thr_val
                if gate_stats_thr is None and "s_thr" in G and G["s_thr"] is not None:
                    gate_stats_thr = float(np.asarray(G["s_thr"]).reshape(-1)[0])
            except Exception:
                pass

        self._vgae_reward_thr = None
        cfg_reward_thr = getattr(cfg, "vgae_reward_threshold", None)
        if cfg_reward_thr is not None:
            try:
                cfg_reward_thr = float(cfg_reward_thr)
                if np.isfinite(cfg_reward_thr):
                    self._vgae_reward_thr = cfg_reward_thr
            except Exception:
                self._vgae_reward_thr = None
        if self._vgae_reward_thr is None and gate_stats_thr is not None:
            try:
                if np.isfinite(float(gate_stats_thr)):
                    self._vgae_reward_thr = float(gate_stats_thr)
            except Exception:
                pass

        if self.mu is None and cfg.vgae_mean_path and os.path.exists(cfg.vgae_mean_path):
            self.mu = np.load(cfg.vgae_mean_path).astype(np.float32).reshape(-1)
        if self.Si is None and cfg.vgae_cov_path and os.path.exists(cfg.vgae_cov_path):
            cov = np.load(cfg.vgae_cov_path).astype(np.float32)
            self.Si = np.linalg.inv(cov + np.eye(cov.shape[0], dtype=cov.dtype) * 1e-8)

        self._vgae_encoder = None
        if cfg.vgae_ckpt and _load_vgae_model is not None:
            try:
                import torch
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self._vgae_encoder = _load_vgae_model(cfg.vgae_ckpt, dev)
            except Exception:
                self._vgae_encoder = None

        self._gate_spec = (cfg.vgae_gate or "off").lower().strip()
        if self._gate_spec in {"shared", "auto", "gate_stats"} and gate_stats_thr is not None:
            self._gate_spec = f"threshold:{gate_stats_thr:.6f}"
        if self._gate_spec.startswith("quantile:") and (cfg.vgae_zbank_path and self.mu is not None):
            try:
                q = float(self._gate_spec.split(":", 1)[1])
                Z = np.load(cfg.vgae_zbank_path).astype(np.float32)
                dif = Z - self.mu.reshape(1, -1)
                if self._gate_metric == "maha" and self.Si is not None:
                    d2 = np.einsum("ni,ij,nj->n", dif, self.Si, dif)
                else:
                    d2 = np.sum(np.square(dif), axis=1, dtype=np.float32)
                scores = -0.5 * d2
                thr = float(np.quantile(scores, q))
                self._gate_spec = f"threshold:{thr:.6f}"
                if self._vgae_reward_thr is None:
                    self._vgae_reward_thr = thr
            except Exception:
                pass

        self.gate = VGaeGate.from_string(self._gate_spec)
        self._call_count = 0

        self.t2i = {t: i for i, t in enumerate(cfg.targets)}

        # translated comment
        # unique_bonus backward compatibility
        self._seen_unique: set[str] = set()
        # penalty LRU count dictionary
        self._seen_counts: OrderedDict[str, int] = OrderedDict()

    # use_zscore / zscore
    def _use_z(self) -> bool:
        uz = getattr(self.cfg, "use_zscore", False)
        z = getattr(self.cfg, "zscore", None)
        return bool(uz or (z is True))

    def _to_canonical_smiles(self, seq: str) -> Optional[str]:
        core = seq.strip("<>").replace(" ", "")
        try:
            smi = sf.decoder(core) if self.gen_mode == "selfies" else core
        except Exception:
            smi = core
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return Chem.MolToSmiles(m, canonical=True)

    def _noncanonical_key(self, seq: str) -> Optional[str]:
        """dupe_canonical=False key"""
        core = seq.strip("<>").replace(" ", "")
        try:
            return sf.decoder(core) if self.gen_mode == "selfies" else core
        except Exception:
            return core

    def _score_z(self, z_raw: Any) -> Optional[float]:
        if self.mu is None:
            return None
        try:
            z = np.asarray(z_raw, dtype=np.float32)
        except Exception:
            return None
        D = int(self.mu.shape[0])
        if z.ndim == 1 and z.shape[0] == D:
            z_vec = z
        elif z.size % D == 0:
            z_vec = z.reshape(-1, D).mean(axis=0).astype(np.float32, copy=False)
        elif z.ndim == 2 and (z.shape[0] == D or z.shape[1] == D):
            z_vec = z.reshape(-1, D).mean(axis=0).astype(np.float32, copy=False)
        else:
            return None
        dif = z_vec - self.mu
        if self._gate_metric == "maha" and self.Si is not None:
            d2 = float(dif @ self.Si @ dif)
        else:
            d2 = float(np.sum(np.square(dif), dtype=np.float32))
        return -0.5 * d2

    def _vgae_score(self, smiles: str) -> Optional[float]:
        if self._vgae_encoder is not None and (self.mu is not None):
            try:
                z = None
                if hasattr(self._vgae_encoder, "encode_smiles"):
                    z = self._vgae_encoder.encode_smiles(smiles)
                elif hasattr(self._vgae_encoder, "encode_batch"):
                    zz = self._vgae_encoder.encode_batch([smiles])
                    z = zz[0] if zz is not None and len(zz) > 0 else None
                s = self._score_z(z)
                if s is not None:
                    return s
            except Exception:
                pass
        if _VGAEDensityScorer is not None and self.cfg.vgae_ckpt and self._gate_metric == "maha":
            try:
                scorer = getattr(self, "_density_scorer", None)
                if scorer is None:
                    self._density_scorer = _VGAEDensityScorer(
                        ckpt_path=self.cfg.vgae_ckpt,
                        mean_path=self.cfg.vgae_mean_path,
                        cov_path=self.cfg.vgae_cov_path
                    )
                    scorer = self._density_scorer
                s = scorer.score_smiles(smiles)
                return float(s)
            except Exception:
                pass
        return None

    def _goal_score(self, t: str, used: float, raw: float, idx: int) -> float:
        g = self.cfg.goals[idx].lower()
        if g == "max":
            return used
        if g == "min":
            return -used
        if g == "target":
            tv = None
            if self.cfg.target_values is not None and idx < len(self.cfg.target_values):
                tv = self.cfg.target_values[idx]
            if self._use_z():
                target_z = 0.0 if tv is None else (tv - self.stats.means[t]) / self.stats.stds[t]
                return -abs(used - target_z)
            else:
                if tv is None:
                    tv = self.stats.means[t]
                return -abs(raw - tv)
        raise ValueError(f"Unknown goal: {g}")

    def _cap_property_raw(self, t: str, raw: float, idx: int) -> Tuple[float, Optional[float], bool]:
        caps = self.cfg.property_caps or {}
        cap = caps.get(t)
        if cap is None:
            cap = caps.get(t.lower())
        if cap is None:
            return raw, None, False

        g = self.cfg.goals[idx].lower()
        cap_f = float(cap)
        if g == "min" and raw < cap_f:
            return cap_f, cap_f, True
        if g == "max" and raw > cap_f:
            return cap_f, cap_f, True
        return raw, cap_f, False

    def _anneal_weight(self, step: int) -> float:
        base = float(self.cfg.vgae_weight or 0.0)
        spec = self.cfg.vgae_anneal
        if not spec:
            return base
        mode, _, params = spec.partition(":")
        if mode == "cosine":
            # step progress
            hi, lo = [float(x.strip()) for x in params.split(",")]
            t = 0.5 * (1 + math.cos(math.pi))
            return lo + (hi - lo) * t
        return base

    def _vgae_reward_delta(self, s: float) -> float:
        weight = self._anneal_weight(self._call_count)
        mode = self._vgae_reward_mode
        if mode == "raw":
            return weight * float(s)

        thr = self._vgae_reward_thr
        if thr is None or not np.isfinite(float(thr)):
            return weight * float(s)

        scale = max(abs(float(thr)), 1e-6)
        if mode == "norm":
            return weight * ((float(s) - float(thr)) / scale)
        if mode == "hinge_norm":
            return -weight * max(0.0, (float(thr) - float(s)) / scale)
        return weight * float(s)

    def _apply_unique_and_dupe(self, seq: str, smi_canon: str) -> Tuple[float, Dict[str, Any]]:
        """return (delta_reward, flags) unique_bonus"""
        info: Dict[str, Any] = {}
        delta = 0.0

        # unique_bonus SMILES add bonus
        if (self.cfg.unique_bonus or 0.0) > 0.0 and smi_canon not in self._seen_unique:
            delta += float(self.cfg.unique_bonus)
            self._seen_unique.add(smi_canon)
            info["unique_bonus"] = True

        # duplicate penalty
        if (self.cfg.dupe_penalty or 0.0) > 0.0:
            if bool(self.cfg.dupe_canonical):
                key = smi_canon
            else:
                key = self._noncanonical_key(seq) or smi_canon

            cnt = self._seen_counts.get(key, 0)
            if cnt >= 1:
                factor = (cnt + 1) if bool(self.cfg.dupe_escalate) else 1
                delta -= float(self.cfg.dupe_penalty) * float(factor)
                info["duplicate_penalized"] = True
                info["duplicate_count_prior"] = int(cnt)

            # update LRU
            new_cnt = cnt + 1
            if key in self._seen_counts:
                self._seen_counts.pop(key, None)
            self._seen_counts[key] = new_cnt

            # LRU dupe_window SMILES
            win = max(1, int(self.cfg.dupe_window or 5000))
            while len(self._seen_counts) > win:
                self._seen_counts.popitem(last=False)

        return delta, info

    def score_one(self, seq: str) -> Tuple[float, Dict[str, Any]]:
        self._call_count += 1

        smi = self._to_canonical_smiles(seq)
        if smi is None:
            return float(self.cfg.invalid_penalty), {"valid": False, "reason": "invalid_mol"}

        info: Dict[str, Any] = {"valid": True, "smiles": smi}
        total = 0.0

        # ---------- SELFIES token / heavy-atom count penalty ----------
        penalty_total = 0.0
        bonus_total = 0.0
        penalty_info: Dict[str, Any] = {}
        core_seq = seq.strip("<>").replace(" ", "")
        if self.gen_mode == "selfies":
            L_tok = core_seq.count("[")
        else:
            L_tok = len(core_seq)

        if (self.cfg.len_target is not None and self.cfg.len_target > 0 and self.cfg.len_lambda > 0.0):
            overflow = max(0, int(L_tok) - int(self.cfg.len_target))
            if overflow > 0:
                len_pen = - float(self.cfg.len_lambda) * float(overflow)
                if (self.cfg.len_lambda_quad or 0.0) > 0.0:
                    len_pen -= float(self.cfg.len_lambda_quad) * float(overflow * overflow)
                penalty_total += len_pen
                penalty_info.update({"len_tokens": int(L_tok), "len_overflow": int(overflow), "len_pen": float(len_pen)})
            else:
                penalty_info.update({"len_tokens": int(L_tok), "len_overflow": 0, "len_pen": 0.0})
        else:
            penalty_info.update({"len_tokens": int(L_tok)})

        if (
            self.cfg.min_reward_tokens is not None
            and self.cfg.min_reward_tokens > 0
            and (self.cfg.short_token_penalty or 0.0) > 0.0
        ):
            token_deficit = max(0, int(self.cfg.min_reward_tokens) - int(L_tok))
            if token_deficit > 0:
                short_pen = -float(self.cfg.short_token_penalty) * float(token_deficit)
                penalty_total += short_pen
                penalty_info.update(
                    {
                        "min_reward_tokens": int(self.cfg.min_reward_tokens),
                        "token_deficit": int(token_deficit),
                        "short_token_pen": float(short_pen),
                    }
                )
            else:
                penalty_info.update(
                    {
                        "min_reward_tokens": int(self.cfg.min_reward_tokens),
                        "token_deficit": 0,
                        "short_token_pen": 0.0,
                    }
                )

        m_for_pen = Chem.MolFromSmiles(smi)
        if m_for_pen is not None:
            formal_charge = int(Chem.GetFormalCharge(m_for_pen))
            n_fragments = int(len(Chem.GetMolFrags(m_for_pen)))
            radical_electrons = int(sum(atom.GetNumRadicalElectrons() for atom in m_for_pen.GetAtoms()))
            clean_neutral = bool(n_fragments == 1 and formal_charge == 0 and radical_electrons == 0)
            penalty_info.update(
                {
                    "formal_charge": formal_charge,
                    "n_fragments": n_fragments,
                    "radical_electrons": radical_electrons,
                    "clean_neutral": clean_neutral,
                }
            )
            if clean_neutral and (self.cfg.clean_neutral_bonus or 0.0) > 0.0:
                bonus_total += float(self.cfg.clean_neutral_bonus)
                penalty_info["clean_neutral_bonus"] = float(self.cfg.clean_neutral_bonus)
            elif (self.cfg.clean_neutral_bonus or 0.0) > 0.0:
                penalty_info["clean_neutral_bonus"] = 0.0

            if (self.cfg.sa_bonus or 0.0) > 0.0:
                sa_score = _synthetic_accessibility_score(m_for_pen)
                sa_thr = float(self.cfg.sa_bonus_threshold or 5.0)
                penalty_info["SA_reward_score"] = float(sa_score)
                penalty_info["SA_bonus_threshold"] = float(sa_thr)
                if sa_score <= sa_thr:
                    bonus_total += float(self.cfg.sa_bonus)
                    penalty_info["SA_bonus"] = float(self.cfg.sa_bonus)
                else:
                    penalty_info["SA_bonus"] = 0.0

            heavy = int(m_for_pen.GetNumHeavyAtoms())
            if (self.cfg.ha_target is not None and self.cfg.ha_target > 0 and self.cfg.ha_lambda > 0.0):
                overflow = max(0, heavy - int(self.cfg.ha_target))
                if overflow > 0:
                    ha_pen = - float(self.cfg.ha_lambda) * float(overflow)
                    if (self.cfg.ha_lambda_quad or 0.0) > 0.0:
                        ha_pen -= float(self.cfg.ha_lambda_quad) * float(overflow * overflow)
                    penalty_total += ha_pen
                    penalty_info.update({"heavy_atoms": heavy, "ha_overflow": int(overflow), "ha_pen": float(ha_pen)})
                else:
                    penalty_info.update({"heavy_atoms": heavy, "ha_overflow": 0, "ha_pen": 0.0})

            if (
                self.cfg.min_heavy_atoms is not None
                and self.cfg.min_heavy_atoms > 0
                and (self.cfg.light_atom_penalty or 0.0) > 0.0
            ):
                heavy_deficit = max(0, int(self.cfg.min_heavy_atoms) - int(heavy))
                if heavy_deficit > 0:
                    light_pen = -float(self.cfg.light_atom_penalty) * float(heavy_deficit)
                    penalty_total += light_pen
                    penalty_info.update(
                        {
                            "min_heavy_atoms": int(self.cfg.min_heavy_atoms),
                            "heavy_deficit": int(heavy_deficit),
                            "light_atom_pen": float(light_pen),
                        }
                    )
                else:
                    penalty_info.update(
                        {
                            "min_heavy_atoms": int(self.cfg.min_heavy_atoms),
                            "heavy_deficit": 0,
                            "light_atom_pen": 0.0,
                        }
                    )

            atom_rings = list(m_for_pen.GetRingInfo().AtomRings())
            aromatic_rings = sum(
                1 for ring in atom_rings
                if len(ring) >= 5 and all(m_for_pen.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
            )
            if (
                self.cfg.aromatic_ring_target is not None
                and self.cfg.aromatic_ring_target >= 0
                and (self.cfg.aromatic_ring_lambda or 0.0) > 0.0
            ):
                overflow = max(0, int(aromatic_rings) - int(self.cfg.aromatic_ring_target))
                if overflow > 0:
                    ring_pen = - float(self.cfg.aromatic_ring_lambda) * float(overflow * overflow)
                    penalty_total += ring_pen
                    penalty_info.update(
                        {
                            "aromatic_rings": int(aromatic_rings),
                            "aromatic_ring_overflow": int(overflow),
                            "aromatic_ring_pen": float(ring_pen),
                        }
                    )
                else:
                    penalty_info.update(
                        {
                            "aromatic_rings": int(aromatic_rings),
                            "aromatic_ring_overflow": 0,
                            "aromatic_ring_pen": 0.0,
                        }
                    )

            if (
                self.cfg.aromatic_frac_target is not None
                and self.cfg.aromatic_frac_target >= 0.0
                and (self.cfg.aromatic_frac_lambda or 0.0) > 0.0
            ):
                aromatic_atoms = sum(1 for a in m_for_pen.GetAtoms() if a.GetIsAromatic())
                aromatic_frac = float(aromatic_atoms) / float(max(1, heavy))
                overflow_f = max(0.0, aromatic_frac - float(self.cfg.aromatic_frac_target))
                if overflow_f > 0.0:
                    frac_pen = - float(self.cfg.aromatic_frac_lambda) * float(overflow_f * overflow_f) * float(max(1, heavy))
                    penalty_total += frac_pen
                    penalty_info.update(
                        {
                            "aromatic_atoms": int(aromatic_atoms),
                            "aromatic_frac": float(aromatic_frac),
                            "aromatic_frac_overflow": float(overflow_f),
                            "aromatic_frac_pen": float(frac_pen),
                        }
                    )
                else:
                    penalty_info.update(
                        {
                            "aromatic_atoms": int(aromatic_atoms),
                            "aromatic_frac": float(aromatic_frac),
                            "aromatic_frac_overflow": 0.0,
                            "aromatic_frac_pen": 0.0,
                        }
                    )

        # ---------- VGAE soft constraint / ----------
        vgae_bonus = 0.0
        warm = int(self.cfg.vgae_warmup or 0)
        gate_active = (self.gate is not None) and (self._call_count >= warm)
        bonus_active = (self.cfg.vgae_weight or 0.0) != 0.0 and (self._call_count >= warm)
        apply_vgae = gate_active or bonus_active
        if apply_vgae:
            s = self._vgae_score(smi)
            if s is not None:
                info["vgae_score"] = float(s)
                if gate_active:
                    ok, detail = self.gate.check(s)
                    info.update(detail)
                    if not ok:
                        return float(self.cfg.invalid_penalty), {**info, **penalty_info, "ood": True}
                if bonus_active:
                    vgae_bonus = self._vgae_reward_delta(float(s))
                    info["vgae_reward_mode"] = self._vgae_reward_mode
                    info["vgae_reward_delta"] = float(vgae_bonus)
                    if self._vgae_reward_thr is not None:
                        info["vgae_reward_threshold"] = float(self._vgae_reward_thr)

        # translated comment
        y = self.pred.predict([smi])[0]
        parts: Dict[str, Any] = {}
        for i, t in enumerate(self.cfg.targets):
            raw = float(y[i])
            score_raw, cap_value, cap_applied = self._cap_property_raw(t, raw, i)
            used = (score_raw - self.stats.means[t]) / self.stats.stds[t] if self._use_z() else score_raw
            s_t = self._goal_score(t, used, score_raw, i)
            w_t = float(self.cfg.weights[i])
            total += w_t * s_t
            parts[t] = {
                "raw": raw,
                "score_raw": score_raw,
                "used": used,
                "score": s_t,
                "weight": w_t,
                "cap": cap_value,
                "cap_applied": cap_applied,
            }

        # ---------- VGAE / / / penalty ----------
        total += vgae_bonus
        total += bonus_total

        # unique + duplicate
        dupe_delta, dupe_info = self._apply_unique_and_dupe(seq, smi)
        total += dupe_delta
        info.update(dupe_info)

        # & penalty
        total += penalty_total

        info["parts"] = parts
        info.update(penalty_info)
        return float(total), info
