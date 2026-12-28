"""Core inference, model definitions, and Explainable AI (XAI) engine for
Multi-Task Indonesian Recipe Classification (UAP Machine Learning — Modul 6).

Supports all 4 models trained in Stage 2 & Stage 3:
  1. Baseline TF-IDF (1-2 gram) + Logistic Regression (`tfidf_baseline.joblib`)
  2. Multi-Task BiLSTM + Task-Specific Additive Attention (`bilstm_mtl_best.pt`)
  3. Multi-Task IndoBERT (`indobert_mtl_best.pt`)
  4. Multi-Task XLM-RoBERTa (`xlmr_mtl_best.pt`)
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch import nn

# Optional transformers import (only required when loading IndoBERT / XLM-RoBERTa)
try:
    from transformers import AutoConfig, AutoModel, AutoTokenizer
except ImportError:
    AutoConfig = AutoModel = AutoTokenizer = None

logger = logging.getLogger(__name__)


# ==================== CONSTANTS, HF HUB & TEXT PREPROCESSING ====================
DEFAULT_HF_REPO_ID = "3cdiqolbu/nusarasa-mtl-models"
HF_MODELS_PREFIX = "models"

TOKEN_RE = re.compile(r"\[[a-z]+\]|[a-z0-9]+")
PAD_TOKEN, UNK_TOKEN = "<PAD>", "<UNK>"
MAX_LEN = 256

UNIT_NOISE_RE = re.compile(r"\s+")
HTML_TAG_RE = re.compile(r"<[^>]+>")


def _load_dotenv_if_present(root: Path) -> None:
    """Muat .env lokal secara ringan tanpa mewajibkan python-dotenv."""
    env_path = root / ".env"
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        logger.debug("Failed to read .env at %s: %s", env_path, exc)


def _get_secret_or_env(key: str, default: str = "") -> str:
    """Ambil nilai dari Streamlit Secrets dulu, lalu fallback ke environment."""
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None and key in secrets and secrets[key]:
            return str(secrets[key]).strip()
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError) as exc:
        logger.debug("Streamlit secrets unavailable for %s: %s", key, exc)
    return os.getenv(key, default).strip()


def get_hf_token(root: Path | None = None) -> str | None:
    if root is not None:
        _load_dotenv_if_present(root)
    token = _get_secret_or_env("HF_TOKEN", "")
    return token or None


def get_hf_repo_id(root: Path | None = None) -> str:
    if root is not None:
        _load_dotenv_if_present(root)
    return _get_secret_or_env("HF_REPO_ID", DEFAULT_HF_REPO_ID) or DEFAULT_HF_REPO_ID


def ensure_artifact_file(
    relative_name: str,
    target_dir: Path,
    root: Path | None = None,
    repo_prefix: str = HF_MODELS_PREFIX,
) -> Path:
    """Pastikan file artefak ada di lokal; jika belum ada, unduh dari Hugging Face Hub."""
    target_dir = Path(target_dir)
    local_path = target_dir / relative_name
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path

    project_root = root or resolve_project_root()
    repo_id = get_hf_repo_id(project_root)
    token = get_hf_token(project_root)
    repo_filename = (
        f"{repo_prefix.strip('/')}/{relative_name}" if repo_prefix else relative_name
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = project_root / "hf_cache" / "hub_downloads"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=repo_filename,
        repo_type="model",
        token=token,
        cache_dir=str(hf_cache_dir),
    )

    src_path = Path(downloaded_path)
    if src_path.exists() and src_path != local_path:
        try:
            local_path.write_bytes(src_path.read_bytes())
            return local_path
        except OSError as exc:
            logger.debug(
                "Failed to copy downloaded artifact to %s: %s", local_path, exc
            )
            return src_path
    return src_path


def resolve_project_root() -> Path:
    """Deteksi root proyek secara aman baik dijalankan dari root maupun subfolder."""
    cwd = Path.cwd()
    for candidate in (
        cwd,
        cwd.parent,
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent,
    ):
        if (candidate / "artifacts").exists() or (candidate / "data_mtl").exists():
            return candidate
    return cwd


def clean_recipe_text(text: str) -> str:
    """Pembersihan ringan konsisten dengan Tahap 1."""
    if not text:
        return ""
    s = HTML_TAG_RE.sub(" ", str(text))
    s = s.replace("--", ", ").replace("\r", " ").replace("\n", ", ")
    s = UNIT_NOISE_RE.sub(" ", s).strip(" ,.")
    return s


def build_structured_input(
    title: str,
    ingredients: str,
    steps: str,
    bahan_only: bool = False,
) -> str:
    """Format input sesuai skema Stage 1 (`input_full` atau `input_bahan_only`)."""
    t = clean_recipe_text(title).lower()
    ing = clean_recipe_text(ingredients).lower()
    stp = clean_recipe_text(steps).lower()
    if bahan_only:
        return f"[BAHAN] {ing}"
    parts = []
    if t:
        parts.append(f"[JUDUL] {t}")
    if ing:
        parts.append(f"[BAHAN] {ing}")
    if stp:
        parts.append(f"[LANGKAH] {stp}")
    return " ".join(parts).strip()


def tokenize_bilstm(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


# ==================== MODEL ARCHITECTURES (EXACT MATCH STAGE 2 & 3) ====================
class AdditiveAttentionPool(nn.Module):
    """Bahdanau/Additive Self-Attention Pooling dengan softmax float32-safe."""

    def __init__(self, input_dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(input_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        scores = self.v(torch.tanh(self.proj(h))).squeeze(-1)
        scores_fp32 = scores.float().masked_fill(~mask, -1e4)
        attn_weights = torch.softmax(scores_fp32, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), h.float()).squeeze(1)
        return context.to(h.dtype), attn_weights


class MultiTaskBiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 192,
        hidden_dim: int = 192,
        num_layers: int = 2,
        num_kat: int = 4,
        num_met: int = 4,
        num_alg: int = 6,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.spatial_dropout = nn.Dropout2d(p=0.20)
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.25 if num_layers > 1 else 0.0,
        )
        enc_dim = hidden_dim * 2
        self.enc_norm = nn.LayerNorm(enc_dim)

        self.attn_kat = AdditiveAttentionPool(enc_dim, attn_dim=128)
        self.attn_met = AdditiveAttentionPool(enc_dim, attn_dim=128)
        self.attn_alg = AdditiveAttentionPool(enc_dim, attn_dim=128)

        self.head_kat = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(enc_dim, enc_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(enc_dim // 2, num_kat),
        )
        self.head_met = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(enc_dim, enc_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(enc_dim // 2, num_met),
        )
        self.head_alg = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(enc_dim, enc_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(enc_dim // 2, num_alg),
        )

    def forward(self, input_ids: torch.Tensor, return_attn: bool = False):
        mask = input_ids != 0
        x = self.embedding(input_ids)
        x = (
            self.spatial_dropout(x.permute(0, 2, 1).unsqueeze(-1))
            .squeeze(-1)
            .permute(0, 2, 1)
        )
        h, _ = self.lstm(x)
        h = self.enc_norm(h)

        ctx_kat, w_kat = self.attn_kat(h, mask)
        ctx_met, w_met = self.attn_met(h, mask)
        ctx_alg, w_alg = self.attn_alg(h, mask)

        logits_kat = self.head_kat(ctx_kat)
        logits_met = self.head_met(ctx_met)
        logits_alg = self.head_alg(ctx_alg)

        if return_attn:
            return (
                logits_kat,
                logits_met,
                logits_alg,
                {
                    "kategori": w_kat,
                    "metode": w_met,
                    "alergen": w_alg,
                },
            )
        return logits_kat, logits_met, logits_alg


class MultiTaskTransformerAttention(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_kat: int = 4,
        num_met: int = 4,
        num_alg: int = 6,
        dropout: float = 0.25,
        freeze_embeddings: bool = False,
        freeze_bottom_layers: int = 0,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if AutoConfig is None or AutoModel is None:
            raise ImportError(
                "Package `transformers` diperlukan untuk model IndoBERT / XLM-RoBERTa."
            )
        self.model_name = model_name
        cfg = AutoConfig.from_pretrained(model_name)
        cfg.output_attentions = False
        cfg.output_hidden_states = False
        # Gunakan from_config agar tidak mengunduh bobot pretrained ulang saat memuat checkpoint .pt
        self.backbone = AutoModel.from_config(cfg)
        hidden_dim = cfg.hidden_size

        self.enc_norm = nn.LayerNorm(hidden_dim)
        self.attn_kat = AdditiveAttentionPool(hidden_dim, attn_dim=128)
        self.attn_met = AdditiveAttentionPool(hidden_dim, attn_dim=128)
        self.attn_alg = AdditiveAttentionPool(hidden_dim, attn_dim=128)

        def _make_head(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(hidden_dim // 2, out_dim),
            )

        self.head_kat = _make_head(num_kat)
        self.head_met = _make_head(num_met)
        self.head_alg = _make_head(num_alg)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attn: bool = False,
    ):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = self.enc_norm(outputs.last_hidden_state)

        pool_mask = attention_mask.bool().clone()
        if pool_mask.size(1) > 2:
            pool_mask[:, 0] = False
            empty_rows = pool_mask.sum(dim=1) == 0
            if empty_rows.any():
                pool_mask[empty_rows, 0] = True

        ctx_kat, w_kat = self.attn_kat(h, pool_mask)
        ctx_met, w_met = self.attn_met(h, pool_mask)
        ctx_alg, w_alg = self.attn_alg(h, pool_mask)

        logits_kat = self.head_kat(ctx_kat)
        logits_met = self.head_met(ctx_met)
        logits_alg = self.head_alg(ctx_alg)

        if return_attn:
            return (
                logits_kat,
                logits_met,
                logits_alg,
                {
                    "kategori": w_kat,
                    "metode": w_met,
                    "alergen": w_alg,
                },
            )
        return logits_kat, logits_met, logits_alg


# ==================== XAI SUBWORD MERGING & HTML HIGHLIGHTER ====================
def merge_subword_attention(
    tokens: list[str], weights: np.ndarray
) -> list[tuple[str, float]]:
    """Gabungkan sub-kata WordPiece (##) atau SentencePiece (▁) ke level kata utuh."""
    words: list[tuple[str, float]] = []
    special = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}
    has_sp = any(t.startswith("▁") for t in tokens[:15])
    cur_word, cur_w = "", 0.0

    for tok, w in zip(tokens, weights):
        if tok in special:
            continue
        if tok.startswith("##"):
            cur_word += tok[2:]
            cur_w += float(w)
        elif tok.startswith("▁"):
            if cur_word:
                words.append((cur_word, cur_w))
            cur_word = tok[1:]
            cur_w = float(w)
        else:
            if has_sp:
                if cur_word:
                    words.append((cur_word, cur_w))
                cur_word = tok
                cur_w = float(w)
            else:
                if cur_word:
                    words.append((cur_word, cur_w))
                cur_word = tok
                cur_w = float(w)

    if cur_word:
        words.append((cur_word, cur_w))
    return words


def render_xai_highlight_html(
    word_weights: list[tuple[str, float]],
    rgb: tuple[int, int, int] = (0, 114, 178),
) -> str:
    """Render daftar (kata, bobot) menjadi HTML inline highlight yang mudah dibaca."""
    if not word_weights:
        return "<p><em>Tidak ada token untuk divisualisasikan.</em></p>"

    raw_vals = np.array([max(0.0, float(w)) for _, w in word_weights], dtype=np.float32)
    max_val = float(raw_vals.max()) if len(raw_vals) > 0 else 0.0
    if max_val <= 1e-12:
        max_val = 1.0

    r, g, b = rgb
    spans = []
    for word, w in word_weights:
        safe_word = html.escape(word)
        if word.lower() in {
            "[judul]",
            "[bahan]",
            "[langkah]",
            "judul",
            "bahan",
            "langkah",
        } and word.startswith("["):
            spans.append(
                f"<span style='display:inline-block;padding:2px 7px;margin:2px 4px 2px 0;"
                f"border-radius:4px;background:#1F2937;color:#FFFFFF;font-weight:700;font-size:0.82rem;'>"
                f"{safe_word.upper()}</span>"
            )
            continue

        norm = min(1.0, max(0.0, float(w) / max_val))
        alpha = round(0.06 + 0.72 * (norm**0.65), 3) if norm > 0.03 else 0.0
        text_color = "#FFFFFF" if alpha >= 0.55 else "#111827"
        bg_style = f"rgba({r},{g},{b},{alpha})" if alpha > 0 else "transparent"
        font_weight = "600" if norm >= 0.25 else "400"
        spans.append(
            f"<span title='Weight: {w:.4f}' style='display:inline-block;padding:1px 5px;margin:2px 2px;"
            f"border-radius:4px;background:{bg_style};color:{text_color};font-weight:{font_weight};'>"
            f"{safe_word}</span>"
        )

    return (
        "<div style='line-height:2.0;padding:12px 14px;border:1px solid #E5E7EB;"
        "border-radius:10px;background:#FFFFFF;font-size:0.95rem;'>"
        + " ".join(spans)
        + "</div>"
    )


# ==================== MODEL LOADERS & UNIFIED PREDICTOR ====================
class UnifiedMTLPredictor:
    """Pembungkus seragam untuk inferensi & XAI semua 4 model UAP."""

    def __init__(
        self,
        model_key: str,
        model_dir: Path,
        data_dir: Path,
        device: str = "cpu",
    ):
        self.model_key = model_key
        self.model_dir = Path(model_dir)
        self.data_dir = Path(data_dir)
        self.project_root = resolve_project_root()
        self.device = torch.device(device)

        label_maps_path = self.data_dir / "label_maps.json"
        if label_maps_path.exists():
            with open(label_maps_path, "r", encoding="utf-8") as f:
                self.label_maps = json.load(f)
        else:
            self.label_maps = None

        self.model: Any = None
        self.tokenizer: Any = None
        self.token2id: dict[str, int] | None = None
        self.max_len: int = MAX_LEN
        self.thresholds: dict[str, float] = {}
        self._load()

        assert self.label_maps is not None, (
            "label_maps.json tidak ditemukan di data_mtl/ maupun checkpoint."
        )
        self.cat_id2label = {
            int(k): v for k, v in self.label_maps["kategori"]["id2label"].items()
        }
        self.met_id2label = {
            int(k): v for k, v in self.label_maps["metode"]["id2label"].items()
        }
        self.cat_names = [self.cat_id2label[i] for i in range(len(self.cat_id2label))]
        self.met_names = [self.met_id2label[i] for i in range(len(self.met_id2label))]
        self.allergen_names = self.label_maps["alergen"]["labels"]

    def _load(self):
        if self.model_key == "tfidf":
            path = ensure_artifact_file(
                "tfidf_baseline.joblib", self.model_dir, self.project_root
            )
            if not path.exists():
                raise FileNotFoundError(f"Model Baseline tidak ditemukan: {path}")
            bundle = joblib.load(path)
            self.model = bundle
            self.thresholds = bundle["thresholds"]
            return

        if self.model_key == "bilstm":
            ckpt_path = ensure_artifact_file(
                "bilstm_mtl_best.pt", self.model_dir, self.project_root
            )
            vocab_path = ensure_artifact_file(
                "bilstm_vocab.json", self.model_dir, self.project_root
            )
            if not ckpt_path.exists() or not vocab_path.exists():
                raise FileNotFoundError(
                    f"Artefak BiLSTM tidak lengkap di {self.model_dir}"
                )
            with open(vocab_path, "r", encoding="utf-8") as f:
                vdata = json.load(f)
            self.token2id = vdata["token2id"]
            self.max_len = int(vdata.get("max_len", MAX_LEN))

            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.model = MultiTaskBiLSTMAttention(**ckpt["config"]).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.thresholds = ckpt.get(
                "thresholds",
                {
                    a: 0.5
                    for a in (
                        "telur",
                        "kacang",
                        "seafood",
                        "dairy",
                        "gluten",
                        "kedelai",
                    )
                },
            )
            if "label_maps" in ckpt:
                self.label_maps = ckpt["label_maps"]
            return

        if self.model_key in ("indobert", "xlmr"):
            ckpt_path = ensure_artifact_file(
                f"{self.model_key}_mtl_best.pt",
                self.model_dir,
                self.project_root,
            )
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint Transformer tidak ditemukan: {ckpt_path}"
                )
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            cfg = dict(ckpt["config"])
            cfg["use_gradient_checkpointing"] = False
            hf_token = get_hf_token(self.project_root)
            self.tokenizer = AutoTokenizer.from_pretrained(
                cfg["model_name"], token=hf_token
            )
            self.model = MultiTaskTransformerAttention(**cfg).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
            self.model.eval()
            self.thresholds = ckpt.get(
                "thresholds",
                {
                    a: 0.5
                    for a in (
                        "telur",
                        "kacang",
                        "seafood",
                        "dairy",
                        "gluten",
                        "kedelai",
                    )
                },
            )
            if "label_maps" in ckpt:
                self.label_maps = ckpt["label_maps"]
            return

        raise ValueError(f"Unknown model_key: {self.model_key}")

    def _tfidf_explain(
        self,
        text: str,
        kat_idx: int,
        met_idx: int,
        top_alg_idx: int,
    ) -> dict[str, list[tuple[str, float]]]:
        """Hitung kontribusi linear (tfidf_val * coef) untuk XAI Baseline TF-IDF."""
        vec = self.model["tfidf"]
        x = vec.transform([text])
        feat_names = vec.get_feature_names_out()
        nz_cols = x.nonzero()[1]
        vals = x.data

        def _contrib(coef_vec: np.ndarray) -> list[tuple[str, float]]:
            scores = {}
            for col, val in zip(nz_cols, vals):
                sc = float(val * coef_vec[col])
                if sc > 0:
                    scores[feat_names[col]] = sc
            toks = tokenize_bilstm(text)
            return [(t, scores.get(t, 0.0)) for t in toks]

        kat_w = _contrib(self.model["clf_kat"].coef_[kat_idx])
        met_w = _contrib(self.model["clf_met"].coef_[met_idx])
        alg_est = self.model["clf_alg"].estimators_[top_alg_idx]
        alg_w = _contrib(alg_est.coef_[0])
        return {"kategori": kat_w, "metode": met_w, "alergen": alg_w}

    @torch.no_grad()
    def predict(
        self,
        title: str,
        ingredients: str,
        steps: str,
        bahan_only: bool = False,
    ) -> dict[str, Any]:
        """Jalankan inferensi 3-head + ekstrak bobot XAI level kata."""
        text = build_structured_input(title, ingredients, steps, bahan_only=bahan_only)
        if not text:
            raise ValueError("Input resep kosong. Mohon isi minimal judul/bahan.")

        if self.model_key == "tfidf":
            x = self.model["tfidf"].transform([text])
            kat_probs = self.model["clf_kat"].predict_proba(x)[0]
            met_probs = self.model["clf_met"].predict_proba(x)[0]
            alg_probs = self.model["clf_alg"].predict_proba(x)[0]
            kat_idx = int(np.argmax(kat_probs))
            met_idx = int(np.argmax(met_probs))
            top_alg_idx = int(np.argmax(alg_probs))
            word_attns = self._tfidf_explain(text, kat_idx, met_idx, top_alg_idx)

        elif self.model_key == "bilstm":
            tokens = tokenize_bilstm(text)[: self.max_len]
            unk_id = self.token2id[UNK_TOKEN]
            ids = [self.token2id.get(t, unk_id) for t in tokens]
            inp = torch.zeros((1, self.max_len), dtype=torch.long, device=self.device)
            if ids:
                inp[0, : len(ids)] = torch.tensor(
                    ids, dtype=torch.long, device=self.device
                )
            lk, lm, la, attn = self.model(inp, return_attn=True)
            kat_probs = torch.softmax(lk.float(), dim=1).squeeze(0).cpu().numpy()
            met_probs = torch.softmax(lm.float(), dim=1).squeeze(0).cpu().numpy()
            alg_probs = torch.sigmoid(la.float()).squeeze(0).cpu().numpy()
            kat_idx = int(np.argmax(kat_probs))
            met_idx = int(np.argmax(met_probs))
            word_attns = {
                hk: list(
                    zip(
                        tokens,
                        attn[hk].squeeze(0).cpu().numpy()[: len(tokens)].tolist(),
                    )
                )
                for hk in ("kategori", "metode", "alergen")
            }

        else:  # indobert / xlmr
            enc = self.tokenizer(
                text, truncation=True, max_length=self.max_len, return_tensors="pt"
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            raw_tokens = self.tokenizer.convert_ids_to_tokens(
                enc["input_ids"][0].tolist()
            )
            lk, lm, la, attn = self.model(input_ids, attention_mask, return_attn=True)
            kat_probs = torch.softmax(lk.float(), dim=1).squeeze(0).cpu().numpy()
            met_probs = torch.softmax(lm.float(), dim=1).squeeze(0).cpu().numpy()
            alg_probs = torch.sigmoid(la.float()).squeeze(0).cpu().numpy()
            kat_idx = int(np.argmax(kat_probs))
            met_idx = int(np.argmax(met_probs))
            word_attns = {}
            for hk in ("kategori", "metode", "alergen"):
                w = attn[hk].squeeze(0).cpu().numpy()[: len(raw_tokens)]
                word_attns[hk] = merge_subword_attention(raw_tokens, w)

        allergen_results = []
        for j, name in enumerate(self.allergen_names):
            prob = float(alg_probs[j])
            th = float(self.thresholds.get(name, 0.50))
            allergen_results.append(
                {
                    "alergen": name,
                    "probabilitas": prob,
                    "threshold": th,
                    "terdeteksi": prob >= th,
                }
            )

        top_tokens = {}
        for hk in ("kategori", "metode", "alergen"):
            cleaned = [
                (wd, float(wt))
                for wd, wt in word_attns[hk]
                if any(ch.isalnum() for ch in wd) and not wd.startswith("[")
            ]
            agg: dict[str, float] = {}
            for wd, wt in cleaned:
                agg[wd] = agg.get(wd, 0.0) + wt
            top_tokens[hk] = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:8]

        return {
            "structured_input": text,
            "kategori": {
                "label": self.cat_names[kat_idx],
                "confidence": float(kat_probs[kat_idx]),
                "probs": {
                    self.cat_names[i]: float(kat_probs[i])
                    for i in range(len(self.cat_names))
                },
            },
            "metode": {
                "label": self.met_names[met_idx],
                "confidence": float(met_probs[met_idx]),
                "probs": {
                    self.met_names[i]: float(met_probs[i])
                    for i in range(len(self.met_names))
                },
            },
            "alergen": allergen_results,
            "xai_word_weights": word_attns,
            "xai_top_tokens": top_tokens,
        }
