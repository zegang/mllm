import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None, past_key_value=None, use_cache=False):
        batch_size, seq_len, d_model = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)

        # Reshape for multi-head: (B, H, S, D/H)
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        if past_key_value is not None:
            prev_k, prev_v = past_key_value
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)

        if use_cache:
            new_past_key_value = (k, v)
        else:
            new_past_key_value = None

        # Using is_causal=True is more stable and faster on ROCm than manual boolean masks
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            is_causal=True if mask is None and past_key_value is None and seq_len > 1 else False
        )

        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, d_model)
        return self.out_proj(attn_output), new_past_key_value

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x, mask=None, past_key_value=None, use_cache=False):
        attn_out, next_pkv = self.attn(self.ln1(x), mask, past_key_value, use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, next_pkv

class MultiModalLLM(nn.Module):
    def __init__(self, vocab_size, llm_dim=512, n_heads=8, n_layers=6, max_context_length=512, use_gradient_checkpointing=False):
        super().__init__()
        
        # 1. Vision Encoder (Backbone)
        # Using ResNet18 as a lightweight visual feature extractor
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.visual_backbone = nn.Sequential(*list(resnet.children())[:-1]) # Remove FC layer
        
        # 2. Projection Layer
        # Maps 512 (ResNet output) to llm_dim
        self.visual_proj = nn.Linear(512, llm_dim)
        
        # 3. Language Model (Transformer Decoder)
        self.token_embedding = nn.Embedding(vocab_size, llm_dim)
        
        # Positional Embeddings: Allows the model to know token order
        self.position_embedding = nn.Embedding(max_context_length, llm_dim)
        
        self.layers = nn.ModuleList([
            TransformerBlock(llm_dim, n_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(llm_dim)
        
        # 4. Output Head
        self.lm_head = nn.Linear(llm_dim, vocab_size)

    def forward(self, tokens, images=None, videos=None, past_key_values=None, use_cache=False):
        to_concat = []
        
        # Only process visual inputs and previous text if no cache is provided (Prefill Phase)
        if past_key_values is None:
            # Process Video if available
            if videos is not None:
                b, f, c, h, w = videos.shape
                vid_reshaped = videos.view(-1, c, h, w)
                vid_feats = self.visual_backbone(vid_reshaped).view(b, f, -1)
                vid_tokens = self.visual_proj(vid_feats)
                to_concat.append(vid_tokens)

            # Process Image
            if images is not None:
                img_feats = self.visual_backbone(images).view(images.size(0), -1)
                img_tokens = self.visual_proj(img_feats).unsqueeze(1)
                to_concat.append(img_tokens)

        # Process Text: (b, seq_len) -> (b, seq_len, llm_dim)
        text_tokens = self.token_embedding(tokens)
        to_concat.append(text_tokens)

        # In decoding phase (use_cache=True), we only care about the last token's position
        current_pos = 0
        if past_key_values is not None:
            # current_pos is the length of the sequence already in cache
            current_pos = past_key_values[0][0].shape[2]

        # Concatenate available modalities: [Video (opt), Image, Text]
        full_embeddings = torch.cat(to_concat, dim=1)
        seq_len = full_embeddings.size(1)

        # 1. Capacity Check: Prevent out-of-bounds position access
        max_pos = self.position_embedding.num_embeddings
        
        if current_pos >= max_pos or (current_pos + seq_len > max_pos):
            # Truncate input to fit remaining space
            remaining = max(0, max_pos - current_pos)
            if remaining == 0:
                # Return dummy zeros to avoid UnboundLocalError for 'logits'
                dummy_logits = torch.zeros((tokens.size(0), seq_len, self.lm_head.out_features), device=tokens.device)
                return (dummy_logits, past_key_values) if use_cache else dummy_logits
            full_embeddings = full_embeddings[:, :remaining, :]
            seq_len = full_embeddings.size(1)
        
        # Add Positional Information
        positions = torch.arange(current_pos, current_pos + seq_len, device=tokens.device).unsqueeze(0)
        pos_embeddings = self.position_embedding(positions)
        full_embeddings = full_embeddings + pos_embeddings
        mask = None # We rely on is_causal=True in CausalSelfAttention for prefill

        new_pkv = []
        x = full_embeddings
        for i, layer in enumerate(self.layers):
            pkv = past_key_values[i] if past_key_values is not None else None
            x, layer_pkv = layer(x, mask, pkv, use_cache)
            new_pkv.append(layer_pkv)

        logits = self.lm_head(self.ln_f(x))
        return (logits, new_pkv) if use_cache else logits