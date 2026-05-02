"""TwoTower-text scorer with bge-large-en-v1.5 warm-start backbone.

Design follows the Phase-3 spec with one deliberate scoping change noted
inline: in-batch sampled-softmax (which needs many distinct LPs per batch)
is replaced by pointwise binary-cross-entropy with 4 random negatives per
positive, because our live public-profile dataset ships with only 4 LPs.
The model architecture is unchanged; swapping the loss back in is a one-
line edit when more LPs land.

The frozen text encoder is a SHARED SINGLETON across every ensemble
instance loaded in-process (arch-review R2 memory concern).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch


_TEXT_ENCODER: Any = None         # SentenceTransformer, lazy-loaded
_TEXT_MODEL_NAME = "BAAI/bge-large-en-v1.5"
_TEXT_DIM = 1024


def text_embedding_dim() -> int:
    return _TEXT_DIM


def get_text_encoder() -> Any:
    """Lazy-load the frozen text encoder. Singleton across the process."""
    global _TEXT_ENCODER
    if _TEXT_ENCODER is None:
        from sentence_transformers import SentenceTransformer
        _TEXT_ENCODER = SentenceTransformer(_TEXT_MODEL_NAME)
        _TEXT_ENCODER.eval()
        for p in _TEXT_ENCODER.parameters():
            p.requires_grad = False
    return _TEXT_ENCODER


def encode_texts(texts: list[str], batch_size: int = 64, device: str | None = None) -> np.ndarray:
    """Encode a list of strings to a (n, 1024) float32 array.

    Runs on GPU when available. Empty strings are handled — the encoder
    returns a small non-zero embedding rather than raising.
    """
    encoder = get_text_encoder()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder.to(device)
    embs = encoder.encode(
        texts, batch_size=batch_size, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    return embs.astype(np.float32)


def describe_lp(row: Any) -> str:
    """Render an LP row as a single natural-language description string.
    Falls back gracefully on missing fields."""
    name = str(row.get("name") or "Limited Partner")
    t = str(row.get("type") or "")
    region = str(row.get("region") or "")
    risk = str(row.get("risk_profile") or "")
    aum = row.get("aum_usd_millions")
    bite_min = row.get("typical_bite_min")
    bite_max = row.get("typical_bite_max")
    parts = [name]
    if t:
        parts.append(f"a {t.lower()}")
    if region:
        parts.append(f"based in {region}")
    if risk:
        parts.append(f"with {risk.lower()} risk appetite")
    if aum is not None and not _isnan(aum):
        parts.append(f"managing roughly ${float(aum)/1000:.1f}B AUM")
    if bite_min is not None and bite_max is not None and not _isnan(bite_min):
        parts.append(f"writing checks of ${float(bite_min):.0f}M to ${float(bite_max):.0f}M")
    return "; ".join(parts) + "."


def describe_fund(row: Any) -> str:
    """Render a fund row as a single description string."""
    name = str(row.get("name") or "Fund")
    gp = str(row.get("gp_firm_name") or "")
    strategy = str(row.get("strategy") or "")
    sector = str(row.get("sector") or "")
    geography = str(row.get("geography") or "")
    vintage = row.get("vintage_year")
    size = row.get("target_size_usd_millions")
    seq = row.get("fund_sequence_number")
    parts = [name]
    if gp:
        parts.append(f"managed by {gp}")
    if strategy:
        parts.append(f"{strategy.lower()} strategy")
    if sector:
        parts.append(f"focused on {sector.lower()}")
    if geography:
        parts.append(f"in {geography}")
    if vintage is not None and not _isnan(vintage):
        parts.append(f"vintage {int(vintage)}")
    if size is not None and not _isnan(size) and float(size) > 0:
        parts.append(f"target size ${float(size):.0f}M")
    if seq is not None and not _isnan(seq):
        parts.append(f"Fund #{int(seq)} in the family")
    return "; ".join(parts) + "."


def _isnan(v: Any) -> bool:
    try:
        return bool(np.isnan(float(v)))
    except (TypeError, ValueError):
        return False


class TwoTowerTextNet(torch.nn.Module):
    """LP tower + fund tower + shared text projection.

    Text dim (1024 for bge-large) is projected to `proj_dim` (64). Tower
    inputs are (struct_features, projected_text) concatenated. Output is
    L2-normalized so the dot product behaves like a cosine similarity.
    """

    def __init__(
        self, struct_feat_dim: int, text_dim: int = _TEXT_DIM,
        proj_dim: int = 64, hidden_dim: int = 128, output_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.struct_feat_dim = struct_feat_dim
        self.text_dim = text_dim
        self.proj_dim = proj_dim
        self.output_dim = output_dim

        self.text_proj = torch.nn.Linear(text_dim, proj_dim)

        def _tower():
            return torch.nn.Sequential(
                torch.nn.Linear(struct_feat_dim + proj_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(hidden_dim, output_dim),
            )

        self.investor_tower = _tower()
        self.fund_tower = _tower()

    def embed_lp(self, struct: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        z = torch.cat([struct, self.text_proj(text)], dim=-1)
        z = self.investor_tower(z)
        return torch.nn.functional.normalize(z, p=2, dim=-1)

    def embed_fund(self, struct: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        z = torch.cat([struct, self.text_proj(text)], dim=-1)
        z = self.fund_tower(z)
        return torch.nn.functional.normalize(z, p=2, dim=-1)

    def forward(
        self,
        lp_struct: torch.Tensor, lp_text: torch.Tensor,
        fund_struct: torch.Tensor, fund_text: torch.Tensor,
    ) -> torch.Tensor:
        lp = self.embed_lp(lp_struct, lp_text)
        fund = self.embed_fund(fund_struct, fund_text)
        return (lp * fund).sum(dim=-1)


class TwoTowerTextScorer:
    """Scorer protocol implementation on top of a TwoTowerTextNet + isotonic.

    A single scorer wraps ONE trained instance (one (seed, fold) pair).
    EnsembleScorer composes multiple of these with a linear blend.
    """

    scorer_family: str = "tt_text"

    def __init__(
        self, net: TwoTowerTextNet, isotonic: Any,
        lp_text_emb: dict[int, np.ndarray],
        fund_text_emb: dict[int, np.ndarray],
        lp_struct: dict[int, np.ndarray],
        fund_struct: dict[int, np.ndarray],
        profile: str, version: str,
        device: str | None = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        self.net = net.to(device).eval()
        self.isotonic = isotonic
        self.lp_text_emb = lp_text_emb
        self.fund_text_emb = fund_text_emb
        self.lp_struct = lp_struct
        self.fund_struct = fund_struct
        self.profile = profile
        self.version = version
        # Struct feature dim, captured at construction so _stack_fund_tensors
        # can return zero rows of the right shape even when fund_struct is
        # empty (test fixtures, cold-start profiles).
        self._struct_dim = int(net.struct_feat_dim)

    @classmethod
    def load(cls, artifact_dir: Path, lookups: dict[str, Any]) -> "TwoTowerTextScorer":
        card = json.loads((artifact_dir / "card.json").read_text())
        state_dict = torch.load(artifact_dir / "artifact.pt", map_location="cpu")
        net = TwoTowerTextNet(
            struct_feat_dim=card["struct_feat_dim"],
            text_dim=card.get("text_dim", _TEXT_DIM),
            proj_dim=card.get("proj_dim", 64),
            hidden_dim=card.get("hidden_dim", 128),
            output_dim=card.get("output_dim", 64),
            dropout=card.get("dropout", 0.3),
        )
        net.load_state_dict(state_dict)
        with open(artifact_dir / "isotonic.pkl", "rb") as fh:
            isotonic = pickle.load(fh)
        scorer = cls(
            net=net, isotonic=isotonic,
            lp_text_emb=lookups["lp_text"],
            fund_text_emb=lookups["fund_text"],
            lp_struct=lookups["lp_struct"],
            fund_struct=lookups["fund_struct"],
            profile=card["profile"], version=card["version"],
        )
        # Per-tower explain-group maps (see D13). Each entry maps the struct
        # feature index in that tower to its explain group bucket.
        scorer._struct_feature_groups_lp = list(
            card.get("struct_feature_groups_lp", [])
        )
        scorer._struct_feature_groups_fund = list(
            card.get("struct_feature_groups_fund", [])
        )
        return scorer

    def _stack_fund_tensors(self, fund_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        # Skip fund ids we don't have lookups for; caller gets zeros there
        zero_struct = np.zeros(self._struct_dim, dtype=np.float32)
        struct = np.stack([
            self.fund_struct[f] if f in self.fund_struct else zero_struct
            for f in fund_ids
        ])
        text = np.stack([
            self.fund_text_emb[f] if f in self.fund_text_emb else np.zeros(_TEXT_DIM, dtype=np.float32)
            for f in fund_ids
        ])
        return (
            torch.from_numpy(struct).float().to(self._device),
            torch.from_numpy(text).float().to(self._device),
        )

    def score_pairs(self, lp_id: int, fund_ids: list[int]) -> np.ndarray:
        if not fund_ids:
            return np.zeros(0, dtype=np.float32)
        if lp_id not in self.lp_text_emb:
            return np.zeros(len(fund_ids), dtype=np.float32)
        lp_struct = torch.from_numpy(self.lp_struct[lp_id]).float().to(self._device).unsqueeze(0).repeat(len(fund_ids), 1)
        lp_text = torch.from_numpy(self.lp_text_emb[lp_id]).float().to(self._device).unsqueeze(0).repeat(len(fund_ids), 1)
        fund_struct, fund_text = self._stack_fund_tensors(fund_ids)
        with torch.no_grad():
            raw = self.net(lp_struct, lp_text, fund_struct, fund_text).detach().cpu().numpy()
        # Isotonic was fit on (raw_score → empirical p). Clip to [0, 1] as a
        # safety net in case the holdout didn't cover the full score range.
        return np.clip(self.isotonic.transform(raw), 0.0, 1.0).astype(np.float32)

    _EXPLAIN_GROUPS: tuple[str, ...] = (
        "sector_match", "vintage_match", "size_fit", "gp_quality",
        "lp_history_similarity", "geography_match", "other",
    )

    def _ablated_scores(
        self,
        lp_struct: torch.Tensor, lp_text: torch.Tensor,
        fund_struct: torch.Tensor, fund_text: torch.Tensor,
    ) -> np.ndarray:
        with torch.no_grad():
            raw = self.net(
                lp_struct, lp_text, fund_struct, fund_text,
            ).detach().cpu().numpy()
        return np.clip(self.isotonic.transform(raw), 0.0, 1.0)

    def explain_pairs(self, lp_id: int, fund_ids: list[int]) -> list[dict[str, float]] | None:
        """Leave-one-out ablation over struct features + text embeddings.

        For each LP struct feature i, zero `lp_struct[:, i]` and record the
        resulting score drop — attributed to `struct_feature_groups_lp[i]`.
        Same for fund struct features. Then zero both text embeddings and
        attribute that delta to `other` (the frozen bge-large projection has
        no per-group decomposition — see D2 / D13).

        Struct feature groups that no tower feature maps to (e.g.
        `sector_match`, `geography_match`, `lp_history_similarity` under
        the current LP/fund feature sets) will receive attribution from
        the text residual via `other` only.
        """
        if not fund_ids:
            return []
        zero_row = {g: 0.0 for g in self._EXPLAIN_GROUPS}
        if lp_id not in self.lp_text_emb:
            return [dict(zero_row) for _ in fund_ids]

        groups_lp = getattr(self, "_struct_feature_groups_lp", None) or []
        groups_fund = getattr(self, "_struct_feature_groups_fund", None) or []

        # Baseline full tensors (reused across ablations).
        n = len(fund_ids)
        lp_struct_base = torch.from_numpy(
            self.lp_struct[lp_id]
        ).float().to(self._device).unsqueeze(0).repeat(n, 1)
        lp_text_base = torch.from_numpy(
            self.lp_text_emb[lp_id]
        ).float().to(self._device).unsqueeze(0).repeat(n, 1)
        fund_struct_base, fund_text_base = self._stack_fund_tensors(fund_ids)

        full = self._ablated_scores(
            lp_struct_base, lp_text_base, fund_struct_base, fund_text_base,
        )

        out: list[dict[str, float]] = [dict(zero_row) for _ in fund_ids]

        # LP-side struct ablations (LP feature i zeroed; fund side unchanged).
        for g_idx, g_name in enumerate(groups_lp):
            if g_idx >= lp_struct_base.shape[1]:
                break
            ablated_lp = lp_struct_base.clone()
            ablated_lp[:, g_idx] = 0.0
            ablated = self._ablated_scores(
                ablated_lp, lp_text_base, fund_struct_base, fund_text_base,
            )
            for i in range(n):
                delta = float(full[i] - ablated[i])
                if g_name in out[i]:
                    out[i][g_name] += delta

        # Fund-side struct ablations (fund feature i zeroed; LP side unchanged).
        for g_idx, g_name in enumerate(groups_fund):
            if g_idx >= fund_struct_base.shape[1]:
                break
            ablated_fund = fund_struct_base.clone()
            ablated_fund[:, g_idx] = 0.0
            ablated = self._ablated_scores(
                lp_struct_base, lp_text_base, ablated_fund, fund_text_base,
            )
            for i in range(n):
                delta = float(full[i] - ablated[i])
                if g_name in out[i]:
                    out[i][g_name] += delta

        # Text ablation: zero both LP and fund text embeddings and attribute
        # the resulting delta to `other`. This surfaces the single largest
        # driver of TT-text scoring (1024-dim bge-large projection) as a
        # non-zero bar instead of an invisible residual.
        zero_lp_text = torch.zeros_like(lp_text_base)
        zero_fund_text = torch.zeros_like(fund_text_base)
        ablated = self._ablated_scores(
            lp_struct_base, zero_lp_text, fund_struct_base, zero_fund_text,
        )
        for i in range(n):
            delta = float(full[i] - ablated[i])
            out[i]["other"] += delta

        return out
