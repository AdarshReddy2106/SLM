"""
model.py — Multimodal Flood Small Language Model (SLM)
======================================================
Pure PyTorch from-scratch decoder-only Transformer with:
  • ImageEncoder   — 16×16 discrete flood depth map  → token embeddings
  • HydroEncoder   — 1-D discharge time series       → token embeddings
  • Learned missing-modality embeddings  (not zeros)
  • Per-modality gated fusion
  • Confidence head for uncertainty estimation
  • Modality dropout support (controlled externally via image/hydro_present flags)
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.config import SLMModelConfig


# ======================================================================
# 1. BUILDING BLOCKS
# ======================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (pre-norm style)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class CausalSelfAttention(nn.Module):
    """Multi-head causal (masked) self-attention."""

    def __init__(self, config: SLMModelConfig):
        super().__init__()
        assert config.d_model % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Pre-computed causal mask (upper-triangular = -inf)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size),
        )

    def forward(
        self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)           # each (B, T, nh, hd)
        q = q.transpose(1, 2)                  # (B, nh, T, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) * scale        # (B, nh, T, T)
        attn = attn.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        if padding_mask is not None:
            # padding_mask: (B, T)  — 1 = valid, 0 = pad
            attn = attn.masked_fill(
                padding_mask[:, None, None, :] == 0, float("-inf")
            )

        attn = F.softmax(attn, dim=-1)
        attn = attn.nan_to_num(0.0)            # safety for all-masked rows
        attn = self.attn_dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.resid_dropout(self.out_proj(out))


class MLP(nn.Module):
    """Position-wise feed-forward with GELU activation."""

    def __init__(self, config: SLMModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, config: SLMModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = RMSNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), padding_mask)
        x = x + self.mlp(self.ln2(x))
        return x


# ======================================================================
# 2. MODALITY ENCODERS
# ======================================================================

class ImageEncoder(nn.Module):
    """
    Encodes a discrete 2-D flood depth class grid → d_model token embeddings.

    Inputs
        class_tokens : (B, gh, gw) LongTensor — depth-class IDs  (0 … 5)
        densities    : (B, gh, gw) FloatTensor — flooded fraction per cell
    Output
        (B, image_num_tokens, d_model)
    """

    def __init__(self, config: SLMModelConfig):
        super().__init__()
        gh, gw = config.image_token_grid
        self.num_tokens = gh * gw

        self.class_embed = nn.Embedding(config.image_num_classes, config.d_model)
        self.density_proj = nn.Linear(1, config.d_model, bias=False)
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_tokens, config.d_model) * 0.02
        )
        self.ln = RMSNorm(config.d_model)

    def forward(
        self, class_tokens: torch.Tensor, densities: torch.Tensor
    ) -> torch.Tensor:
        B = class_tokens.shape[0]
        emb = self.class_embed(class_tokens.view(B, -1))          # (B, N, d)
        emb = emb + self.density_proj(densities.view(B, -1, 1))   # add density
        emb = emb + self.pos_embed                                 # spatial pos
        return self.ln(emb)


class HydroEncoder(nn.Module):
    """
    Encodes a resampled 1-D discharge time series + scalar summary
    → d_model token embeddings.

    Inputs
        hydro_series  : (B, resample_steps) FloatTensor — normalised Q values
        hydro_summary : (B, summary_features) FloatTensor — 8 scalar features
    Output
        (B, hydro_num_tokens, d_model)
    """

    def __init__(self, config: SLMModelConfig):
        super().__init__()
        # 1-D Conv: resample_steps → hydro_num_tokens
        self.conv1 = nn.Conv1d(
            1, config.hydro_conv_channels,
            kernel_size=3, stride=2, padding=1,
        )
        self.conv2 = nn.Conv1d(
            config.hydro_conv_channels, config.d_model,
            kernel_size=3, padding=1,
        )
        self.act = nn.GELU()
        self.summary_proj = nn.Linear(config.hydro_summary_features, config.d_model)
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.hydro_num_tokens, config.d_model) * 0.02
        )
        self.ln = RMSNorm(config.d_model)

    def forward(
        self, hydro_series: torch.Tensor, hydro_summary: torch.Tensor
    ) -> torch.Tensor:
        x = hydro_series.unsqueeze(1)           # (B, 1, steps)
        x = self.act(self.conv1(x))             # (B, ch, steps/2)
        x = self.conv2(x)                       # (B, d_model, steps/2)
        x = x.transpose(1, 2)                   # (B, tokens, d_model)
        x = x + self.summary_proj(hydro_summary).unsqueeze(1)
        x = x + self.pos_embed
        return self.ln(x)


# ======================================================================
# 3. GATED FUSION
# ======================================================================

class ModalityGate(nn.Module):
    """
    Learned per-token gate ∈ [0, 1] for a modality's contribution.
    Allows the model to adaptively weight each modality.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate_net(x)             # (B, T, d) * (B, T, 1)


# ======================================================================
# 4. MAIN MODEL
# ======================================================================

class FloodSLM(nn.Module):
    """
    Multimodal Flood Small Language Model.

    Sequence layout (positions are for default config):
        0       BOS
        1       IMG_START
        2‥257   image encoder tokens  (image_num_tokens = 256)
        258     IMG_END
        259     HYDRO_START
        260‥323 hydro encoder tokens  (hydro_num_tokens = 64)
        324     HYDRO_END
        325     DESC_START
        326+    text tokens …

    When a modality is *absent*, its encoder positions are filled by a
    dedicated learned missing-modality embedding (never zero-filled).
    """

    def __init__(self, config: SLMModelConfig, special_token_ids: Dict[str, int]):
        super().__init__()
        self.config = config
        self.special_token_ids = special_token_ids

        # Store special token IDs as registered buffers (saved in state_dict)
        for name, tid in special_token_ids.items():
            self.register_buffer(f"sp_{name}", torch.tensor(tid, dtype=torch.long))

        # --- Prefix geometry (computed once) ---
        self.prefix_len = (
            1                          # BOS
            + 1                        # IMG_START
            + config.image_num_tokens  # image encoder output
            + 1                        # IMG_END
            + 1                        # HYDRO_START
            + config.hydro_num_tokens  # hydro encoder output
            + 1                        # HYDRO_END
            + 1                        # DESC_START
        )
        self.desc_start_pos = self.prefix_len - 1
        self.text_start_pos = self.prefix_len

        # --- Text embedding (weight-tied with output head) ---
        self.text_embed = nn.Embedding(config.vocab_size, config.d_model)

        # --- Modality encoders ---
        self.image_encoder = ImageEncoder(config)
        self.hydro_encoder = HydroEncoder(config)

        # --- Gated fusion ---
        self.image_gate = ModalityGate(config.d_model)
        self.hydro_gate = ModalityGate(config.d_model)

        # --- Missing-modality embeddings (learned, NOT zeros) ---
        self.missing_image_emb = nn.Parameter(
            torch.randn(1, 1, config.d_model) * 0.02
        )
        self.missing_hydro_emb = nn.Parameter(
            torch.randn(1, 1, config.d_model) * 0.02
        )

        # --- Positional encoding (absolute) ---
        self.pos_embed = nn.Embedding(config.block_size, config.d_model)

        # --- Transformer decoder stack ---
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = RMSNorm(config.d_model)

        # --- Output language-model head ---
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.text_embed.weight = self.lm_head.weight   # weight tying

        # --- Dropout ---
        self.embed_dropout = nn.Dropout(config.dropout)

        # --- Confidence / uncertainty head ---
        self.confidence_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 4),
            nn.GELU(),
            nn.Linear(config.d_model // 4, 1),
            nn.Sigmoid(),
        )

        # Initialise weights
        self.apply(self._init_weights)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"FloodSLM: {n_params / 1e6:.2f}M parameters  "
              f"(prefix_len={self.prefix_len})")

    # ------------------------------------------------------------------
    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------
    def _special_emb(self, name: str, batch_size: int) -> torch.Tensor:
        """Return (B, 1, d_model) embedding for a special token."""
        tid: torch.Tensor = getattr(self, f"sp_{name}")
        return (
            self.text_embed(tid)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(batch_size, 1, -1)
        )

    # ------------------------------------------------------------------
    # Sequence construction
    # ------------------------------------------------------------------
    def build_sequence(
        self,
        text_token_ids: torch.Tensor,        # (B, text_len)   — may be (B, 0)
        image_tokens: Optional[torch.Tensor] = None,         # (B, gh, gw)
        image_densities: Optional[torch.Tensor] = None,      # (B, gh, gw)
        hydro_series: Optional[torch.Tensor] = None,         # (B, resample_steps)
        hydro_summary: Optional[torch.Tensor] = None,        # (B, summary_features)
        image_present: Optional[torch.Tensor] = None,        # (B,)  1=present 0=missing
        hydro_present: Optional[torch.Tensor] = None,        # (B,)
    ) -> torch.Tensor:
        """
        Construct the full multimodal sequence of d_model embeddings.
        Missing modalities are seamlessly replaced with learned missing-modality embeddings.

        Returns:  (B, total_len, d_model)
        """
        B = text_token_ids.shape[0]
        cfg = self.config
        device = text_token_ids.device
        parts: list[torch.Tensor] = []

        if image_present is None:
            image_present = (
                torch.ones(B, device=device) if image_tokens is not None
                else torch.zeros(B, device=device)
            )
        if hydro_present is None:
            hydro_present = (
                torch.ones(B, device=device) if hydro_series is not None
                else torch.zeros(B, device=device)
            )

        # 1. BOS
        parts.append(self._special_emb("bos_token", B))

        # 2. IMG_START + image tokens + IMG_END
        parts.append(self._special_emb("image_start", B))

        if image_tokens is not None:
            if image_densities is None:
                image_densities = torch.zeros_like(image_tokens, dtype=torch.float32)
            img_emb = self.image_encoder(image_tokens, image_densities)   # (B, N_img, d)
            img_emb = self.image_gate(img_emb)
            missing_img = self.missing_image_emb.expand(B, cfg.image_num_tokens, -1)
            img_mask = image_present.bool()[:, None, None]                # (B, 1, 1)
            img_emb = torch.where(img_mask.expand_as(img_emb), img_emb, missing_img)
        else:
            img_emb = self.missing_image_emb.expand(B, cfg.image_num_tokens, -1)
        parts.append(img_emb)

        parts.append(self._special_emb("image_end", B))

        # 3. HYDRO_START + hydro tokens + HYDRO_END
        parts.append(self._special_emb("hydro_start", B))

        if hydro_series is not None:
            if hydro_summary is None:
                hydro_summary = torch.zeros(
                    B, cfg.hydro_summary_features, dtype=torch.float32, device=device
                )
            hyd_emb = self.hydro_encoder(hydro_series, hydro_summary)     # (B, N_hyd, d)
            hyd_emb = self.hydro_gate(hyd_emb)
            missing_hyd = self.missing_hydro_emb.expand(B, cfg.hydro_num_tokens, -1)
            hyd_mask = hydro_present.bool()[:, None, None]
            hyd_emb = torch.where(hyd_mask.expand_as(hyd_emb), hyd_emb, missing_hyd)
        else:
            hyd_emb = self.missing_hydro_emb.expand(B, cfg.hydro_num_tokens, -1)
        parts.append(hyd_emb)

        parts.append(self._special_emb("hydro_end", B))

        # 4. DESC_START
        parts.append(self._special_emb("desc_start", B))

        # 5. Text tokens (may be empty for generation step 0)
        if text_token_ids.shape[1] > 0:
            parts.append(self.text_embed(text_token_ids))

        # --- concatenate & add positional encoding ---
        full_seq = torch.cat(parts, dim=1)                            # (B, T, d)
        T = full_seq.shape[1]

        if T > cfg.block_size:
            full_seq = full_seq[:, : cfg.block_size, :]
            T = cfg.block_size

        positions = torch.arange(T, device=full_seq.device)
        full_seq = self.embed_dropout(full_seq + self.pos_embed(positions))
        return full_seq

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        text_token_ids: torch.Tensor,
        image_tokens: Optional[torch.Tensor] = None,
        image_densities: Optional[torch.Tensor] = None,
        hydro_series: Optional[torch.Tensor] = None,
        hydro_summary: Optional[torch.Tensor] = None,
        image_present: Optional[torch.Tensor] = None,
        hydro_present: Optional[torch.Tensor] = None,
        text_targets: Optional[torch.Tensor] = None,   # (B, text_len+1)
        text_lengths: Optional[torch.Tensor] = None,    # (B,) actual lengths
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.

        Returns dict with keys:
            logits      (B, T, V)
            confidence  (B, T)
            hidden_states (B, T, d)
            loss        scalar — only when *text_targets* is provided
        """
        embeddings = self.build_sequence(
            text_token_ids, image_tokens, image_densities,
            hydro_series, hydro_summary, image_present, hydro_present,
        )
        B, T, _ = embeddings.shape

        # Build padding mask if text_lengths supplied
        padding_mask: Optional[torch.Tensor] = None
        if text_lengths is not None:
            real_len = self.prefix_len + text_lengths      # (B,)
            arange = torch.arange(T, device=embeddings.device).unsqueeze(0)
            padding_mask = (arange < real_len.unsqueeze(1)).float()

        # Transformer
        h = embeddings
        for block in self.blocks:
            h = block(h, padding_mask)
        h = self.ln_f(h)

        logits = self.lm_head(h)                          # (B, T, V)
        confidence = self.confidence_head(h.detach()).squeeze(-1)  # (B, T)

        result: Dict[str, torch.Tensor] = {
            "logits": logits,
            "confidence": confidence,
            "hidden_states": h,
        }

        # --- loss (next-token prediction on text positions) ---
        if text_targets is not None:
            target_len = text_targets.shape[1]             # text_len + 1
            pred_start = self.desc_start_pos
            pred_end = pred_start + target_len

            if pred_end > T:
                pred_end = T
                text_targets = text_targets[:, : pred_end - pred_start]

            pred_logits = logits[:, pred_start:pred_end, :]
            loss = F.cross_entropy(
                pred_logits.reshape(-1, self.config.vocab_size),
                text_targets.reshape(-1),
                ignore_index=-100,
            )
            result["loss"] = loss

        return result

    # ------------------------------------------------------------------
    # Autoregressive generation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        image_tokens: Optional[torch.Tensor] = None,
        image_densities: Optional[torch.Tensor] = None,
        hydro_series: Optional[torch.Tensor] = None,
        hydro_summary: Optional[torch.Tensor] = None,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> Dict:
        """
        Generate text autoregressively with uncertainty tracking.

        Returns dict with token_ids, confidences, mean_confidence,
        image_available, hydro_available, low_confidence.
        """
        self.eval()
        device = next(self.parameters()).device
        cfg = self.config

        has_image = image_tokens is not None
        has_hydro = hydro_series is not None

        img_pres = torch.tensor([int(has_image)], device=device)
        hyd_pres = torch.tensor([int(has_hydro)], device=device)

        # Dummy tensors for missing modalities (will be masked out)
        if not has_image:
            image_tokens = torch.zeros(
                1, *cfg.image_token_grid, dtype=torch.long, device=device
            )
            image_densities = torch.zeros(
                1, *cfg.image_token_grid, dtype=torch.float32, device=device
            )
        if not has_hydro:
            hydro_series = torch.zeros(
                1, cfg.hydro_resample_steps, dtype=torch.float32, device=device
            )
            hydro_summary = torch.zeros(
                1, cfg.hydro_summary_features, dtype=torch.float32, device=device
            )

        generated_ids: list[int] = []
        token_confs: list[float] = []

        for _step in range(max_new_tokens):
            # Current text context (empty at step 0)
            if len(generated_ids) == 0:
                text_in = torch.zeros(1, 0, dtype=torch.long, device=device)
            else:
                text_in = torch.tensor(
                    [generated_ids], dtype=torch.long, device=device
                )

            out = self.forward(
                text_token_ids=text_in,
                image_tokens=image_tokens,
                image_densities=image_densities,
                hydro_series=hydro_series,
                hydro_summary=hydro_summary,
                image_present=img_pres,
                hydro_present=hyd_pres,
            )

            # Last position predicts next token
            next_logits = out["logits"][:, -1, :] / temperature
            conf = out["confidence"][:, -1].item()

            # Top-k filtering
            if top_k > 0:
                kk = min(top_k, next_logits.size(-1))
                topk_vals, topk_idx = torch.topk(next_logits, kk)
                filt = torch.full_like(next_logits, float("-inf"))
                filt.scatter_(1, topk_idx, topk_vals)
                next_logits = filt

            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).item()

            generated_ids.append(next_tok)
            token_confs.append(conf)

            if next_tok == self.special_token_ids.get("eos_token", -1):
                break

        mean_conf = sum(token_confs) / max(len(token_confs), 1)
        return {
            "token_ids": generated_ids,
            "confidences": token_confs,
            "mean_confidence": mean_conf,
            "image_available": has_image,
            "hydro_available": has_hydro,
            "low_confidence": mean_conf < 0.3,
        }
