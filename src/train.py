import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer, get_cosine_schedule_with_warmup
import os
import json
import random

# Import project modules
from models.model import MultiModalLLM
from models.config import MLLMConfig
from data.dataset import MultiModalDataset

def train():
    # 1. Configuration & Hyperparameters
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    llm_dim = 512
    n_heads = 8
    n_layers = 6
    batch_size = 2
    epochs = 100  # Set a high ceiling, Early Stopping will handle the rest
    max_frames = 4
    lr = 1e-4
    max_context_length = 512

    # 2. Tokenizer Setup
    # GPT-2 tokenizer is a robust choice for a 'from zero' project.
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    vocab_size = len(tokenizer)

    # Consolidate configuration for serialization
    model_config = MLLMConfig(
        model_type="mllm-v1",
        version="0.1.0",
        llm_dim=llm_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        max_frames=max_frames,
        vocab_size=vocab_size,
        max_context_length=max_context_length,
        temperature=0.7,
        top_p=0.9,
        lr=lr
    )

    # 3. Local Data Preparation
    annotation_path = "data/annotation.jsonl"
    if not os.path.exists(annotation_path):
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")
    with open(annotation_path, "r") as f:
        data_list = [json.loads(line) for line in f]
    
    # Split into Train and Validation sets (80/20)
    random.shuffle(data_list)
    split_idx = int(0.8 * len(data_list))
    train_data_list = data_list[:split_idx]
    val_data_list = data_list[split_idx:] if len(data_list) > 1 else data_list

    # 4. Custom Collate Function
    # Necessary because text sequences in a batch have different lengths.
    def collate_fn(batch):
        tokens_list, images_list, videos_list = zip(*batch)
        
        # Pad text tokens to the length of the longest sequence in the batch
        max_len = max(len(t) for t in tokens_list)
        padded_tokens = torch.stack([
            torch.cat([t, torch.full((max_len - len(t),), tokenizer.pad_token_id, dtype=torch.long)])
            for t in tokens_list
        ])

        # Pad missing videos with zero tensors to keep batch dimensions consistent
        processed_videos = []
        for v in videos_list:
            if v is None:
                processed_videos.append(torch.zeros((max_frames, 3, 224, 224)))
            else:
                processed_videos.append(v)

        return padded_tokens, torch.stack(images_list), torch.stack(processed_videos)

    # 5. Initialize Data Objects
    train_dataset = MultiModalDataset(
        train_data_list, 
        tokenizer, 
        max_frames=max_frames,
        max_context_length=max_context_length
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn
    )

    val_dataset = MultiModalDataset(val_data_list, tokenizer, max_frames=max_frames, max_context_length=max_context_length)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # 6. Model, Optimizer, and Loss
    model = MultiModalLLM(
        vocab_size=vocab_size,
        llm_dim=llm_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        max_context_length=max_context_length,
        use_gradient_checkpointing=True
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # 6.1 Learning Rate Scheduler
    num_training_steps = epochs * len(train_loader)
    num_warmup_steps = int(0.1 * num_training_steps)  # 10% of total steps for warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )

    # ignore_index ensures we don't calculate loss on padding tokens
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    # 7. Training Loop
    print(f"Beginning training on: {device}")
    model.train()

    best_val_loss = float('inf')
    patience = 5
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for tokens, images, videos in train_loader:
            tokens = tokens.to(device)
            images = images.to(device)
            # Only move videos to device if they exist
            if videos is not None:
                videos = videos.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass: the model creates a sequence of [Video_Tokens (opt), Image_Token, Text_Tokens]
            # Note: num_visual_tokens is always 1 + max_frames because collate_fn 
            # pads all samples with video zero-tensors if missing.
            num_visual_tokens = 1 + max_frames

            logits = model(tokens, images=images, videos=videos)
            
            # Logic: We align the model's text outputs with the input tokens.
            # We take the logits produced by the visual prefix + text body
            # to predict the text sequence.
            text_logits = logits[:, num_visual_tokens - 1 : num_visual_tokens + tokens.size(1) - 1, :]
            
            # Truncate tokens to match the actual length of text_logits, 
            # accounting for the max_context_length truncation inside the model.
            target_tokens = tokens[:, :text_logits.size(1)]
            loss = criterion(text_logits.reshape(-1, vocab_size), target_tokens.reshape(-1))
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            
        # Validation Loop
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for tokens, images, videos in val_loader:
                tokens, images, videos = tokens.to(device), images.to(device), videos.to(device)
                logits = model(tokens, images=images, videos=videos)
                num_visual_tokens = 1 + max_frames
                text_logits = logits[:, num_visual_tokens - 1 : num_visual_tokens + tokens.size(1) - 1, :]
                target_tokens = tokens[:, :text_logits.size(1)]
                loss = criterion(text_logits.reshape(-1, vocab_size), target_tokens.reshape(-1))
                val_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.2e}")

        # Early Stopping & Checkpointing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), "trained/mllm_weights.pth")
            model_config.save("trained/config.json")
            print(f"  --> Best model saved with Val Loss: {best_val_loss:.4f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    print("Training complete.")

if __name__ == "__main__":
    os.makedirs("trained", exist_ok=True)
    train()