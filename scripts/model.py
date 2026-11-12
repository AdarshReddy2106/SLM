"""
model.py — From-Scratch Multimodal Flood SLM (pure PyTorch)
============================================================
Input sequence (built internally by FloodSLM.build_sequence):

  pos 0          : <|begin_of_text|>
  pos 1          : <|image_start|>
  pos 2..257     : 256 image slots   <- replaced by ImagePatchProjector output
  pos 258        : <|image_end|>
  pos 259        : <|hydro_start|>
  pos 260..323   : 64 hydro slots    <- replaced by HydroProjector output
  pos 324        : <|hydro_end|>
  pos 325        : <|desc_start|>
  pos 326..      : text tokens ... <|end_of_text|>  (loss computed here only)
  then           : <|pad|> ...

Components:
  ImagePatchProjector  16x16 depth-class grid + flooded density -> 256 tokens
  HydroProjector       128-step hydrograph + 8 summary scalars  -> 64 tokens
  CausalSelfAttention  fused QKV + PyTorch SDPA (FlashAttention when available)
  MLP                  Linear -> GELU -> Linear
  Block                pre-LayerNorm residual block
  FloodSLM             fusion + modality dropout + decoder + tied LM head + confidence head for uncertainty estimation
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.config import SLMModelConfig, default_model
# ==============================================================================
# 1. MODALITY PROJECTORS
# ==============================================================================
class ImagePatchProjector(nn.Module):
    """
    Turns the pre-tokenised flood map into 256 d_model vectors.

    Each of the 16x16 grid cells carries:
      - a discrete depth class (0..5, max-pooled)   -> class embedding table
      - a flooded fraction in [0, 1]                -> linear projection
    plus a learnable 2D spatial position (row embedding + column embedding).
    """

    def __init__(self, cfg: SLMModelConfig):
        super().__init__()
        gh, gw = cfg.image_token_grid
        assert gh * gw == cfg.image_num_tokens, "image_token_grid must match image_num_tokens"
        self.gh, self.gw = gh, gw
        self.class_emb = nn.Embedding(cfg.image_num_classes, cfg.d_model)
        self.density_proj = nn.Linear(1, cfg.d_model)
        self.row_emb = nn.Embedding(gh, cfg.d_model)
        self.col_emb = nn.Embedding(gw, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, image_tokens: torch.Tensor, image_densities: torch.Tensor) -> torch.Tensor:
        """
        image_tokens:    (B, 16, 16) long, values 0..5
        image_densities: (B, 16, 16) float, values 0..1
        returns:         (B, 256, d_model)
        """
        B = image_tokens.shape[0]
        cls = self.class_emb(image_tokens.reshape(B, -1))                    # (B, 256, d)
        den = self.density_proj(image_densities.reshape(B, -1, 1))           # (B, 256, d)
        rows = torch.arange(self.gh, device=image_tokens.device)
        cols = torch.arange(self.gw, device=image_tokens.device)
        pos = (self.row_emb(rows)[:, None, :] + self.col_emb(cols)[None, :, :]).reshape(-1, cls.shape[-1])
        return self.norm(cls + den + pos)


class HydroProjector(nn.Module):
    """
    Turns the hydrograph into 64 d_model vectors.

      (B, 128) series -> Conv1d(k=5) -> GELU -> Conv1d(k=4, stride=2) -> (B, 64, d)
      (B, 8) summary  -> MLP(8 -> hidden -> d), added to every temporal token
      + learnable temporal position embedding (64, d)
    """

    def __init__(self, cfg: SLMModelConfig):
        super().__init__()
        C = cfg.hydro_conv_channels
        self.conv1 = nn.Conv1d(1, C, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(C, cfg.d_model, kernel_size=4, stride=2, padding=1)
        out_len = (cfg.hydro_resample_steps + 2 * 1 - 4) // 2 + 1
        assert out_len == cfg.hydro_num_tokens, (
            f"Conv output length {out_len} != hydro_num_tokens {cfg.hydro_num_tokens}"
        )
        self.summary_mlp = nn.Sequential(
            nn.Linear(cfg.hydro_summary_features, 256),
            nn.GELU(),
            nn.Linear(256, cfg.d_model),
        )
        self.time_emb = nn.Embedding(cfg.hydro_num_tokens, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, hydro_series: torch.Tensor, hydro_summary: torch.Tensor) -> torch.Tensor:
        """
        hydro_series:  (B, 128) z-scored discharge
        hydro_summary: (B, 8)   scaled summary features
        returns:       (B, 64, d_model)
        """
        x = F.gelu(self.conv1(hydro_series.unsqueeze(1)))   # (B, C, 128)
        x = self.conv2(x).transpose(1, 2)                   # (B, 64, d)
        g = self.summary_mlp(hydro_summary).unsqueeze(1)    # (B, 1, d)
        t = self.time_emb(torch.arange(x.shape[1], device=x.device))
        return self.norm(x + g + t)


# ==============================================================================
# 2. TRANSFORMER DECODER
# ==============================================================================
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: SLMModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0, "d_model must be divisible by n_head"
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.c_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.c_proj.SCALE_INIT = True
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # Padding is always at the end of the sequence, so the causal mask alone
        # guarantees real tokens never attend to <|pad|>. No extra mask needed.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: SLMModelConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.c_proj = nn.Linear(cfg.d_ff, cfg.d_model)
        self.c_proj.SCALE_INIT = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LN block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, cfg: SLMModelConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ==============================================================================
# 3. FULL MULTIMODAL MODEL
# ==============================================================================
MOD_TEXT, MOD_IMAGE, MOD_HYDRO = 0, 1, 2


class FloodSLM(nn.Module):
    """
    Multimodal Flood Small Language Model.

    Accepts raw text token IDs + optional multimodal inputs and constructs the
    full sequence internally.  Returns a dict with logits, confidence scores,
    hidden states, and (optionally) cross-entropy loss.

    When a modality is *absent*, its encoder positions are filled by a
    dedicated missing-modality embedding (never zero-filled).
    """

    def __init__(self, cfg: SLMModelConfig, special_token_ids: Dict[str, int]):
        """
        Args:
            cfg:              Model config.  cfg.vocab_size must equal the real vocab size.
            special_token_ids: Short-key dict from FloodTokenizer.get_special_token_ids().
        """
        super().__init__()
        self.cfg = cfg
        self.special_token_ids = dict(special_token_ids)

        # Register special token IDs as buffers for device-safe access
        for name, tid in special_token_ids.items():
            self.register_buffer(f"sp_{name}", torch.tensor(tid, dtype=torch.long))

        # Fixed slot layout (must match build_sequence output)
        self.img_off = 2
        self.hyd_off = self.img_off + cfg.image_num_tokens + 2
        self.text_off = self.hyd_off + cfg.hydro_num_tokens + 2   # first text token
        self.prefix_len = self.text_off                            # BOS .. DESC_START
        self.desc_start_pos = self.prefix_len - 1
        assert self.prefix_len < cfg.block_size, "block_size too small for image + hydro prefix"

        # --- Embeddings ---
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)
        self.wme = nn.Embedding(3, cfg.d_model)                    # modality type

        # --- Modality encoders ---
        self.image_proj = ImagePatchProjector(cfg)
        self.hydro_proj = HydroProjector(cfg)

        # --- Transformer decoder ---
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)

        # --- Output language-model head (weight-tied with wte) ---
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight                      # weight tying

        # --- Modality type IDs for positional modality embedding ---
        modality = torch.full((cfg.block_size,), MOD_TEXT, dtype=torch.long)
        modality[self.img_off:self.img_off + cfg.image_num_tokens] = MOD_IMAGE
        modality[self.hyd_off:self.hyd_off + cfg.hydro_num_tokens] = MOD_HYDRO
        self.register_buffer("modality_ids", modality, persistent=False)

        # Token IDs that must never be generated inside a description
        banned = [special_token_ids[k] for k in (
            "pad", "bos", "image_start", "image_end", "hydro_start", "hydro_end",
            "desc_start", "missing_image", "missing_hydro", "unk",
        ) if k in special_token_ids]
        self.register_buffer("banned_ids", torch.tensor(banned, dtype=torch.long), persistent=False)

        # --- Confidence / uncertainty head ---
        self.confidence_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 4),
            nn.GELU(),
            nn.Linear(cfg.d_model // 4, 1),
            nn.Sigmoid(),
        )

        self.apply(self._init_weights)

    # ------------------------------------------------------------------
    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            std = 0.02
            if getattr(module, "SCALE_INIT", False):
                std *= (2 * self.cfg.n_layer) ** -0.5   # GPT-2 residual scaling
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------
    def _sp_emb(self, name: str, B: int) -> torch.Tensor:
        """Return (B, 1, d_model) embedding for a named special token."""
        tid: torch.Tensor = getattr(self, f"sp_{name}")
        return self.wte(tid).unsqueeze(0).unsqueeze(0).expand(B, 1, -1)

    # ------------------------------------------------------------------
    def _sample_modality_dropout(self, B: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per sample: p -> drop image, p -> drop hydro, rest -> keep both. Never drops both."""
        p = self.cfg.modality_dropout_prob
        r = torch.rand(B, device=device)
        image_present = ~(r < p)
        hydro_present = ~((r >= p) & (r < 2 * p))
        return image_present, hydro_present

    # ------------------------------------------------------------------
    # Sequence construction
    # ------------------------------------------------------------------
    def build_sequence(
        self,
        text_token_ids: torch.Tensor,                        # (B, text_len) — may be (B, 0)
        image_tokens: Optional[torch.Tensor] = None,         # (B, gh, gw)
        image_densities: Optional[torch.Tensor] = None,      # (B, gh, gw)
        hydro_series: Optional[torch.Tensor] = None,         # (B, resample_steps)
        hydro_summary: Optional[torch.Tensor] = None,        # (B, summary_features)
        image_present: Optional[torch.Tensor] = None,        # (B,)
        hydro_present: Optional[torch.Tensor] = None,        # (B,)
    ) -> torch.Tensor:
        """
        Construct the full multimodal embedding sequence.

        Missing modalities are seamlessly replaced by the learned
        <|missing_image|> / <|missing_hydro|> embeddings.

        Returns:  (B, total_len, d_model)
        """
        B = text_token_ids.shape[0]
        device = text_token_ids.device
        cfg = self.cfg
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
        parts.append(self._sp_emb("bos", B))

        # 2. IMG_START + image encoder tokens + IMG_END
        parts.append(self._sp_emb("image_start", B))

        if image_tokens is not None:
            if image_densities is None:
                image_densities = torch.zeros_like(image_tokens, dtype=torch.float32)
            img_emb = self.image_proj(image_tokens, image_densities)            # (B, N_img, d)
            miss_img = self.wte(self.sp_missing_image).view(1, 1, -1).expand(
                B, cfg.image_num_tokens, -1
            )
            img_mask = image_present.bool()[:, None, None]                      # (B, 1, 1)
            img_emb = torch.where(img_mask.expand_as(img_emb), img_emb, miss_img)
        else:
            img_emb = self.wte(self.sp_missing_image).view(1, 1, -1).expand(
                B, cfg.image_num_tokens, -1
            )
        parts.append(img_emb)

        parts.append(self._sp_emb("image_end", B))

        # 3. HYDRO_START + hydro encoder tokens + HYDRO_END
        parts.append(self._sp_emb("hydro_start", B))

        if hydro_series is not None:
            if hydro_summary is None:
                hydro_summary = torch.zeros(
                    B, cfg.hydro_summary_features, dtype=torch.float32, device=device
                )
            hyd_emb = self.hydro_proj(hydro_series, hydro_summary)              # (B, N_hyd, d)
            miss_hyd = self.wte(self.sp_missing_hydro).view(1, 1, -1).expand(
                B, cfg.hydro_num_tokens, -1
            )
            hyd_mask = hydro_present.bool()[:, None, None]
            hyd_emb = torch.where(hyd_mask.expand_as(hyd_emb), hyd_emb, miss_hyd)
        else:
            hyd_emb = self.wte(self.sp_missing_hydro).view(1, 1, -1).expand(
                B, cfg.hydro_num_tokens, -1
            )
        parts.append(hyd_emb)

        parts.append(self._sp_emb("hydro_end", B))

        # 4. DESC_START
        parts.append(self._sp_emb("desc_start", B))

        # 5. Text tokens (may be empty at generation step 0)
        if text_token_ids.shape[1] > 0:
            parts.append(self.wte(text_token_ids))

        # --- concatenate & add positional + modality encoding ---
        full_seq = torch.cat(parts, dim=1)                                      # (B, T, d)
        T = full_seq.shape[1]

        if T > cfg.block_size:
            full_seq = full_seq[:, :cfg.block_size, :]
            T = cfg.block_size

        positions = torch.arange(T, device=device)
        full_seq = self.drop(
            full_seq + self.wpe(positions) + self.wme(self.modality_ids[:T])
        )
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
        loss_weights: Optional[torch.Tensor] = None,    # (B, text_len+1) per-token weights
        targets: Optional[torch.Tensor] = None,         # Convenience alias for text_targets
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.

        Args:
            text_token_ids:  (B, text_len) raw text tokens (no prefix).
            image_tokens:    (B, 16, 16)  long -- depth class grid.  None if missing.
            image_densities: (B, 16, 16)  float -- flooded fraction.  None if missing.
            hydro_series:    (B, 128)     float -- normalised discharge.  None if missing.
            hydro_summary:   (B, 8)       float -- summary scalars.  None if missing.
            image_present:   (B,) 1=present, 0=missing.  None -> modality dropout in
                             training, both-present in eval.
            hydro_present:   (B,) same semantics.
            text_targets:    (B, text_len+1) shifted targets with EOS, padded with -100.
            text_lengths:    (B,) actual text lengths (currently unused; kept for
                             future padding-mask support).
            loss_weights:    (B, text_len+1) per-token loss weights (e.g. 1.0 for facts, 1.5 for user text).
            targets:         Convenience alias for text_targets.

        Returns dict with keys:
            logits      (B, T, V)
            confidence  (B, T)
            hidden_states (B, T, d)
            loss        scalar -- only when *text_targets* is provided
        """
        if text_targets is None and targets is not None:
            text_targets = targets

        B = text_token_ids.shape[0]
        device = text_token_ids.device

        # --- Modality dropout (training only, when flags not provided) ---
        if image_present is None or hydro_present is None:
            if self.training:
                ip, hp = self._sample_modality_dropout(B, device)
            else:
                ip = torch.ones(B, dtype=torch.bool, device=device)
                hp = torch.ones(B, dtype=torch.bool, device=device)
            image_present = ip if image_present is None else image_present
            hydro_present = hp if hydro_present is None else hydro_present

        # --- Build full multimodal embedding sequence ---
        embeddings = self.build_sequence(
            text_token_ids, image_tokens, image_densities,
            hydro_series, hydro_summary, image_present, hydro_present,
        )
        B, T, _ = embeddings.shape

        # --- Transformer decoder ---
        h = embeddings
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)

        logits = self.lm_head(h)                                                # (B, T, V)
        confidence = self.confidence_head(h).squeeze(-1)                        # (B, T)

        result: Dict[str, torch.Tensor] = {
            "logits": logits,
            "confidence": confidence,
            "hidden_states": h,
        }

        # --- Loss (next-token prediction on text positions) ---
        if text_targets is not None:
            target_len = text_targets.shape[1]                                   # text_len + 1
            pred_start = self.desc_start_pos
            pred_end = pred_start + target_len

            if pred_end > T:
                pred_end = T
                text_targets = text_targets[:, :pred_end - pred_start]
                if loss_weights is not None:
                    loss_weights = loss_weights[:, :pred_end - pred_start]

            pred_logits = logits[:, pred_start:pred_end, :]

            if loss_weights is not None:
                per_token_loss = F.cross_entropy(
                    pred_logits.reshape(-1, self.cfg.vocab_size),
                    text_targets.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                )
                w = loss_weights.reshape(-1)
                valid_mask = (text_targets.reshape(-1) != -100)
                valid_w = w * valid_mask.float()
                lm_loss = (per_token_loss * valid_w).sum() / valid_w.sum().clamp(min=1e-6)
            else:
                lm_loss = F.cross_entropy(
                    pred_logits.reshape(-1, self.cfg.vocab_size),
                    text_targets.reshape(-1),
                    ignore_index=-100,
                )
            result["lm_loss"] = lm_loss

            # --- Confidence calibration loss (self-supervised) ---
            # Target: 1.0 when the model's argmax == ground-truth token, 0.0 otherwise.
            # We only compute this over valid (non-padded) text positions.
            with torch.no_grad():
                pred_ids = pred_logits.argmax(dim=-1)                            # (B, text_len)
                valid_mask = text_targets != -100                                # (B, text_len)
                correctness = (pred_ids == text_targets).float()                 # (B, text_len)

            pred_conf = confidence[:, pred_start:pred_end]                       # (B, text_len)
            # BCE only on valid (non-padded) positions
            conf_loss = F.binary_cross_entropy(
                pred_conf[valid_mask],
                correctness[valid_mask],
            )
            result["conf_loss"] = conf_loss

            # Combined loss (default weight; train.py can override)
            result["loss"] = lm_loss + 0.1 * conf_loss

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
        prompt_ids: Optional[List[int]] = None,
    ) -> Dict:
        """
        Generate text autoregressively with uncertainty tracking.

        prompt_ids: optional context tokens placed after <|desc_start|> before
            generation starts — e.g. <|note_start|> user note <|note_end|>.
            They are not returned in token_ids.

        Returns dict with token_ids, confidences, mean_confidence,
        image_available, hydro_available, low_confidence.
        """
        self.eval()
        device = next(self.parameters()).device
        cfg = self.cfg

        has_image = image_tokens is not None
        has_hydro = hydro_series is not None
        B = 1
        if has_image:
            B = image_tokens.shape[0]
        elif has_hydro:
            B = hydro_series.shape[0]

        img_pres = torch.tensor([float(has_image)] * B, device=device)
        hyd_pres = torch.tensor([float(has_hydro)] * B, device=device)

        # Dummy tensors for missing modalities (will be masked out by present flags)
        if not has_image:
            image_tokens = torch.zeros(
                B, *cfg.image_token_grid, dtype=torch.long, device=device
            )
            image_densities = torch.zeros(
                B, *cfg.image_token_grid, dtype=torch.float32, device=device
            )
        elif image_densities is None:
            image_densities = torch.zeros_like(image_tokens, dtype=torch.float32)

        if not has_hydro:
            hydro_series = torch.zeros(
                B, cfg.hydro_resample_steps, dtype=torch.float32, device=device
            )
            hydro_summary = torch.zeros(
                B, cfg.hydro_summary_features, dtype=torch.float32, device=device
            )
        elif hydro_summary is None:
            hydro_summary = torch.zeros(
                B, cfg.hydro_summary_features, dtype=torch.float32, device=device
            )

        # Precompute multimodal prefix sequence once (images, hydro, special tokens)
        prefix_seq = self.build_sequence(
            torch.zeros(B, 0, dtype=torch.long, device=device),
            image_tokens,
            image_densities,
            hydro_series,
            hydro_summary,
            img_pres,
            hyd_pres,
        )
        prefix_len = prefix_seq.shape[1]

        eos_id = self.special_token_ids.get("eos", -1)
        prompt = list(prompt_ids or [])
        n_prompt = len(prompt)
        generated_ids: list[int] = prompt
        token_confs: list[float] = []
        # Never run past the positional-embedding table
        max_new_tokens = min(max_new_tokens, cfg.block_size - prefix_len - n_prompt)

        for _step in range(max_new_tokens):
            if len(generated_ids) == 0:
                h = prefix_seq
            else:
                cur_tokens = torch.tensor([generated_ids], dtype=torch.long, device=device)
                cur_len = cur_tokens.shape[1]
                pos = torch.arange(prefix_len, prefix_len + cur_len, device=device)
                m_ids = self.modality_ids[prefix_len : prefix_len + cur_len]
                cur_emb = self.drop(self.wte(cur_tokens) + self.wpe(pos) + self.wme(m_ids))
                h = torch.cat([prefix_seq, cur_emb], dim=1)

            # Transformer decoder blocks
            for block in self.blocks:
                h = block(h)

            # Only project final token representation through lm_head and confidence_head
            h_last = self.ln_f(h[:, -1:, :])
            next_logits = self.lm_head(h_last)[:, 0, :] / max(temperature, 1e-5)
            conf = self.confidence_head(h_last.detach()).squeeze().item()

            # Ban structural tokens from generation
            next_logits[:, self.banned_ids] = -float("inf")

            # Top-k filtering
            if top_k > 0:
                kk = min(top_k, next_logits.size(-1))
                topk_vals, topk_idx = torch.topk(next_logits, kk)
                filt = torch.full_like(next_logits, float("-inf"))
                filt.scatter_(1, topk_idx, topk_vals)
                next_logits = filt

            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)[0].item()

            generated_ids.append(next_tok)
            token_confs.append(conf)

            if next_tok == eos_id:
                break

        mean_conf = sum(token_confs) / max(len(token_confs), 1)
        return {
            "token_ids": generated_ids[n_prompt:],
            "confidences": token_confs,
            "mean_confidence": mean_conf,
            "image_available": has_image,
            "hydro_available": has_hydro,
            "low_confidence": mean_conf < 0.3,
        }

    # ------------------------------------------------------------------
    def configure_optimizers(self, weight_decay: float, learning_rate: float,
                             betas: Tuple[float, float], device_type: str):
        """AdamW: decay 2D weights (matmuls, embeddings), no decay on biases / LayerNorms."""
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        decay = [p for p in params.values() if p.dim() >= 2]
        no_decay = [p for p in params.values() if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=fused)


# ==============================================================================
# 4. HELPERS
# ==============================================================================
def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Unique parameter counts (tied weights counted once)."""
    seen, total, trainable = set(), 0, 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return {"total": total, "trainable": trainable}


def build_model(tokenizer, cfg: Optional[SLMModelConfig] = None) -> FloodSLM:
    """Build FloodSLM with vocab_size and special IDs taken from the tokenizer."""
    from dataclasses import replace
    cfg = replace(cfg or default_model, vocab_size=tokenizer.vocab_size,
                  block_size=tokenizer.block_size)
    return FloodSLM(cfg, tokenizer.get_special_token_ids())


def make_batch(records, tokenizer, device="cpu") -> Dict[str, torch.Tensor]:
    """Turn processed_dataset.pt records into one model-ready batch."""
    from scripts.dataset import pad_multimodal_collate
    items = []
    for r in records:
        items.append({
            "image_tokens": r["image_tokens"],
            "image_densities": r["image_densities"],
            "hydro_series": r["hydro_series"],
            "hydro_summary": r["hydro_summary"],
            "image_present": torch.tensor(1.0),
            "hydro_present": torch.tensor(1.0),
            "text_token_ids": r["text_token_ids"],
            "sample_id": r.get("sample_id", ""),
            "year": r.get("year", 0),
            "plan": r.get("plan", 0),
            "severity_label": r.get("severity_label", ""),
            "binned_description": r.get("binned_description", ""),
            "raw_description": r.get("raw_description", ""),
            "ground_truth_facts": r.get("ground_truth_facts", {}),
            "modality_mode": "both",
        })
    batch = pad_multimodal_collate(
        items, pad_token_id=tokenizer.pad_id, eos_token_id=tokenizer.eos_id
    )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


# ==============================================================================
# 5. SMOKE TEST:  python -m scripts.model
# ==============================================================================
if __name__ == "__main__":
    from scripts.config import DATA_DIR
    from scripts.tokenizer import FloodTokenizer

    torch.manual_seed(0)
    tok = FloodTokenizer()
    model = build_model(tok)
    n = count_parameters(model)
    print(f"FloodSLM: vocab={model.cfg.vocab_size}, block={model.cfg.block_size}, "
          f"d_model={model.cfg.d_model}, layers={model.cfg.n_layer}")
    print(f"Parameters: {n['total'] / 1e6:.2f}M")

    data = torch.load(DATA_DIR / "processed_dataset.pt", weights_only=False)
    batch = make_batch(data["records"][:4], tok)

    model.train()
    out = model(
        text_token_ids=batch["text_token_ids"],
        image_tokens=batch["image_tokens"],
        image_densities=batch["image_densities"],
        hydro_series=batch["hydro_series"],
        hydro_summary=batch["hydro_summary"],
        image_present=batch["image_present"],
        hydro_present=batch["hydro_present"],
        text_targets=batch["text_targets"],
        text_lengths=batch["text_lengths"],
    )
    print(f"logits {tuple(out['logits'].shape)}  initial loss {out['loss'].item():.3f}  "
          f"(ln(vocab) = {math.log(model.cfg.vocab_size):.3f})")
    out["loss"].backward()
    print("backward OK")

    gen = model.generate(
        image_tokens=batch["image_tokens"][:1],
        image_densities=batch["image_densities"][:1],
        hydro_series=batch["hydro_series"][:1],
        hydro_summary=batch["hydro_summary"][:1],
        max_new_tokens=10,
    )
    print(f"untrained generate: {tok.decode(gen['token_ids'])}")
    print(f"  confidence: {gen['mean_confidence']:.3f}")
