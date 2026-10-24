"""
model.py — From-Scratch Multimodal Flood SLM (pure PyTorch)
============================================================
Input sequence (built by FloodTokenizer.build_sequence):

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
  FloodSLM             fusion + modality dropout + decoder + tied LM head
"""

import math
from typing import Dict, Optional, Tuple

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
    def __init__(self, cfg: SLMModelConfig, special_ids: Dict[str, int]):
        """
        Args:
            cfg:         model config. cfg.vocab_size must equal the real vocab size.
            special_ids: token IDs from FloodTokenizer (see build_model()).
        """
        super().__init__()
        self.cfg = cfg
        self.special_ids = dict(special_ids)

        # Fixed slot layout (must match FloodTokenizer.build_sequence)
        self.img_off = 2
        self.hyd_off = self.img_off + cfg.image_num_tokens + 2
        self.text_off = self.hyd_off + cfg.hydro_num_tokens + 2   # first text token
        self.prefix_len = self.text_off                            # BOS .. DESC_START
        assert self.prefix_len < cfg.block_size, "block_size too small for image + hydro prefix"

        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)
        self.wme = nn.Embedding(3, cfg.d_model)                    # modality type
        self.image_proj = ImagePatchProjector(cfg)
        self.hydro_proj = HydroProjector(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight                      # weight tying

        modality = torch.full((cfg.block_size,), MOD_TEXT, dtype=torch.long)
        modality[self.img_off:self.img_off + cfg.image_num_tokens] = MOD_IMAGE
        modality[self.hyd_off:self.hyd_off + cfg.hydro_num_tokens] = MOD_HYDRO
        self.register_buffer("modality_ids", modality, persistent=False)

        # Token IDs that must never be generated inside a description
        banned = [special_ids[k] for k in (
            "pad", "bos", "image_start", "image_end", "hydro_start", "hydro_end",
            "desc_start", "missing_image", "missing_hydro", "unk",
        )]
        self.register_buffer("banned_ids", torch.tensor(banned, dtype=torch.long), persistent=False)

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
    def _sample_modality_dropout(self, B: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per sample: p -> drop image, p -> drop hydro, rest -> keep both. Never drops both."""
        p = self.cfg.modality_dropout_prob
        r = torch.rand(B, device=device)
        image_present = ~(r < p)
        hydro_present = ~((r >= p) & (r < 2 * p))
        return image_present, hydro_present

    def _embed(
        self,
        input_ids: torch.Tensor,
        image_tokens: torch.Tensor,
        image_densities: torch.Tensor,
        hydro_series: torch.Tensor,
        hydro_summary: torch.Tensor,
        image_present: torch.Tensor,
        hydro_present: torch.Tensor,
    ) -> torch.Tensor:
        B, T = input_ids.shape
        cfg = self.cfg
        x = self.wte(input_ids)                                        # (B, T, d)

        img = self.image_proj(image_tokens, image_densities)           # (B, 256, d)
        miss_img = self.wte.weight[self.special_ids["missing_image"]]  # (d,)
        img = torch.where(image_present[:, None, None], img, miss_img.expand_as(img))

        hyd = self.hydro_proj(hydro_series, hydro_summary)             # (B, 64, d)
        miss_hyd = self.wte.weight[self.special_ids["missing_hydro"]]
        hyd = torch.where(hydro_present[:, None, None], hyd, miss_hyd.expand_as(hyd))

        i0, i1 = self.img_off, self.img_off + cfg.image_num_tokens
        h0, h1 = self.hyd_off, self.hyd_off + cfg.hydro_num_tokens
        x = torch.cat([x[:, :i0], img, x[:, i1:h0], hyd, x[:, h1:]], dim=1)

        pos = torch.arange(T, device=input_ids.device)
        x = x + self.wpe(pos) + self.wme(self.modality_ids[:T])
        return self.drop(x)

    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        image_tokens: torch.Tensor,
        image_densities: torch.Tensor,
        hydro_series: torch.Tensor,
        hydro_summary: torch.Tensor,
        loss_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_present: Optional[torch.Tensor] = None,
        hydro_present: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            input_ids:       (B, T) from FloodTokenizer.build_sequence / collate_batch
            image_tokens:    (B, 16, 16) long
            image_densities: (B, 16, 16) float
            hydro_series:    (B, 128) float
            hydro_summary:   (B, 8) float
            loss_mask:       (B, T) 1 on text target positions. If given, loss is returned.
            attention_mask:  (B, T) 1 on real tokens. Used only to trim trailing padding.
            image_present / hydro_present: (B,) bool. If None: modality dropout
                is sampled in training mode, otherwise both are treated as present.

        Returns:
            logits: (B, T, vocab_size)
            loss:   scalar or None
        """
        B, T = input_ids.shape
        assert T <= self.cfg.block_size, f"Sequence length {T} > block_size {self.cfg.block_size}"
        assert T >= self.prefix_len, f"Sequence length {T} shorter than the multimodal prefix"

        # Trim columns that are padding for every sample (saves compute; causal => no effect)
        if attention_mask is not None:
            T_eff = max(int(attention_mask.sum(dim=1).max().item()), self.prefix_len)
            input_ids = input_ids[:, :T_eff]
            if loss_mask is not None:
                loss_mask = loss_mask[:, :T_eff]

        if image_present is None or hydro_present is None:
            if self.training:
                ip, hp = self._sample_modality_dropout(B, input_ids.device)
            else:
                ip = torch.ones(B, dtype=torch.bool, device=input_ids.device)
                hp = torch.ones(B, dtype=torch.bool, device=input_ids.device)
            image_present = ip if image_present is None else image_present
            hydro_present = hp if hydro_present is None else hydro_present

        x = self._embed(input_ids, image_tokens, image_densities, hydro_series,
                        hydro_summary, image_present.bool(), hydro_present.bool())
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if loss_mask is not None:
            # Next-token prediction: logits at t predict token t+1
            targets = input_ids[:, 1:].clone()
            targets[loss_mask[:, 1:] == 0] = -100
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        image_tokens: torch.Tensor,
        image_densities: torch.Tensor,
        hydro_series: torch.Tensor,
        hydro_summary: torch.Tensor,
        image_present: Optional[torch.Tensor] = None,
        hydro_present: Optional[torch.Tensor] = None,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        greedy: bool = False,
    ) -> torch.Tensor:
        """
        Autoregressively generate description token IDs.

        Returns:
            (B, n_generated) long tensor of text token IDs (EOS included where reached,
            padded with pad id after EOS).
        """
        was_training = self.training
        self.eval()
        B = image_tokens.shape[0]
        device = image_tokens.device
        sid = self.special_ids
        cfg = self.cfg

        if image_present is None:
            image_present = torch.ones(B, dtype=torch.bool, device=device)
        if hydro_present is None:
            hydro_present = torch.ones(B, dtype=torch.bool, device=device)

        # Prefix: BOS, IMG_START, [256 slots], IMG_END, HYDRO_START, [64 slots], HYDRO_END, DESC_START
        prefix = (
            [sid["bos"], sid["image_start"]] + [sid["pad"]] * cfg.image_num_tokens +
            [sid["image_end"], sid["hydro_start"]] + [sid["pad"]] * cfg.hydro_num_tokens +
            [sid["hydro_end"], sid["desc_start"]]
        )
        idx = torch.tensor(prefix, dtype=torch.long, device=device).repeat(B, 1)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        max_new_tokens = min(max_new_tokens, cfg.block_size - idx.shape[1])

        for _ in range(max_new_tokens):
            logits, _ = self(idx, image_tokens, image_densities, hydro_series, hydro_summary,
                             image_present=image_present, hydro_present=hydro_present)
            logits = logits[:, -1, :].float()
            logits[:, self.banned_ids] = -float("inf")

            if greedy:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-5)
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            nxt = torch.where(finished[:, None], torch.full_like(nxt, sid["pad"]), nxt)
            idx = torch.cat([idx, nxt], dim=1)
            finished |= nxt.squeeze(1) == sid["eos"]
            if finished.all():
                break

        if was_training:
            self.train()
        return idx[:, self.prefix_len:]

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
    special_ids = {
        "pad": tokenizer.pad_id, "bos": tokenizer.bos_id, "eos": tokenizer.eos_id,
        "unk": tokenizer.unk_id,
        "image_start": tokenizer.image_start_id, "image_end": tokenizer.image_end_id,
        "hydro_start": tokenizer.hydro_start_id, "hydro_end": tokenizer.hydro_end_id,
        "desc_start": tokenizer.desc_start_id,
        "missing_image": tokenizer.missing_image_id, "missing_hydro": tokenizer.missing_hydro_id,
    }
    return FloodSLM(cfg, special_ids)


def make_batch(records, tokenizer, device="cpu") -> Dict[str, torch.Tensor]:
    """Turn processed_dataset.pt records into one model-ready batch."""
    seqs = [tokenizer.build_sequence(r["text_token_ids"].tolist()) for r in records]
    batch = tokenizer.collate_batch(seqs)
    batch["image_tokens"] = torch.stack([r["image_tokens"] for r in records])
    batch["image_densities"] = torch.stack([r["image_densities"] for r in records])
    batch["hydro_series"] = torch.stack([r["hydro_series"] for r in records])
    batch["hydro_summary"] = torch.stack([r["hydro_summary"] for r in records])
    return {k: v.to(device) for k, v in batch.items()}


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
    logits, loss = model(**batch)
    print(f"logits {tuple(logits.shape)}  initial loss {loss.item():.3f}  "
          f"(ln(vocab) = {math.log(model.cfg.vocab_size):.3f})")
    loss.backward()
    print("backward OK")

    out = model.generate(batch["image_tokens"][:1], batch["image_densities"][:1],
                         batch["hydro_series"][:1], batch["hydro_summary"][:1],
                         max_new_tokens=10, greedy=True)
    print("untrained generate:", tok.decode(out[0].tolist()))
