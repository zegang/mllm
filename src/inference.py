import torch
import torch.nn.functional as F
import os
from transformers import GPT2Tokenizer
from models.model import MultiModalLLM
from data.processors import MultiModalProcessor
from models.config import MLLMConfig

def main():
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Configuration (Must strictly match train.py)
    model_path = "trained/mllm_weights.pth"
    config_path = "trained/config.json"

    if not os.path.exists(config_path):
        print(f"Error: {config_path} not found.")
        return

    config = MLLMConfig.load(config_path)

    # 2.1 Version Validation
    if config.model_type != "mllm-v1":
        raise ValueError(f"Incompatible model type: {config.model_type}. Expected 'mllm-v1'.")
    print(f"Loading model: {config.model_type} (v{config.version})")

    # 3. Setup Tokenizer and Model
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model = MultiModalLLM(
        vocab_size=config.vocab_size,
        llm_dim=config.llm_dim,
        n_heads=config.n_heads,
        n_layers=config.n_layers
    ).to(device)

    # Load the trained weights
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please run training first.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully.")

    # 4. Prepare Inputs
    processor = MultiModalProcessor(tokenizer, max_frames=config.max_frames)
    
    print("\n--- Interactive MLLM Inference ---")
    print("Supported inputs: Image, Video, or PDF.")

    while True:
        path = input("\nEnter path to file (or press Enter for text-only, 'exit' to quit): ").strip()
        
        if path.lower() == 'exit':
            break
            
        # Initialize with zero tensors to maintain positional alignment learned during training
        image_tensor = torch.zeros((1, 3, 224, 224)).to(device)
        video_tensor = torch.zeros((1, config.max_frames, 3, 224, 224)).to(device)
        context_text = ""

        if path and path.lower() != 'skip':
            if not os.path.exists(path):
                print(f"File not found: {path}")
                continue
                
            if path.endswith(".pdf"):
                page_num = int(input("Enter page number to analyze: ") or 0)
                pdf_image, context_text = processor.process_pdf_page(path, page_num)
                image_tensor = pdf_image.unsqueeze(0).to(device)
                # video_tensor remains zeros for PDF
                print(f"Extracted text from PDF: {context_text[:100]}...")
            elif path.endswith((".mp4", ".avi", ".mov")):
                video_tensor = processor.process_video(path).unsqueeze(0).to(device)
                # image_tensor remains zeros for Video
            else:
                image_tensor = processor.process_image(path).unsqueeze(0).to(device)
                # video_tensor remains zeros for Image
        else:
            print("Running in text-only mode (using zero-padded visual context).")

        print("\nVisual context loaded. Type your prompts below.")
        prompt = input("\nUser: ")
        if prompt.lower() in ["exit", "quit"]:
            print("Exiting session.")
            break

        # Combine user prompt with any text extracted from PDF
        full_prompt = f"{context_text} {prompt}".strip()

        # Calculate visual token overhead
        num_visual_tokens = 1 + (config.max_frames if video_tensor is not None else 0)
        max_text_len = config.max_context_length - num_visual_tokens

        # 5. Autoregressive Generation Loop
        # Truncate prompt tokens to ensure the total sequence stays within context bounds
        token_ids = tokenizer.encode(full_prompt, truncation=True, max_length=max_text_len)
        current_tokens = torch.tensor(token_ids).unsqueeze(0).to(device)
        generated_ids = [current_tokens]
        past_key_values = None
        max_new_tokens = 100

        # Sampling Parameters
        temperature = config.temperature
        top_p = config.top_p
        repetition_penalty = 1.2

        print("Generating...", end="", flush=True)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Stop if we've reached the context limit (leaving 1 slot for the next token)
                current_pos = past_key_values[0][0].shape[2] if past_key_values is not None else 0
                if current_pos >= config.max_context_length:
                    print("\n[Warning: Context window full]")
                    break

                # Only pass visual tensors on the first step (prefill)
                # In subsequent steps, images/videos are already in the past_key_values
                logits, past_key_values = model(
                    current_tokens, 
                    images=image_tensor if past_key_values is None else None, 
                    videos=video_tensor if past_key_values is None else None,
                    past_key_values=past_key_values,
                    use_cache=True
                )
                
                # 1. Take the logits of the last token and apply temperature
                next_token_logits = logits[:, -1, :] / temperature

                # 1.1 Apply Repetition Penalty
                # We penalize tokens that have already appeared in the sequence
                for token_id in set(torch.cat(generated_ids, dim=1)[0].tolist()):
                    if next_token_logits[0, token_id] > 0:
                        next_token_logits[0, token_id] /= repetition_penalty
                    else:
                        next_token_logits[0, token_id] *= repetition_penalty

                # 2. Top-P (Nucleus) Sampling
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift the indices to the right to keep the first token that crosses the threshold
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                # Scatter masks back to original indices and filter logits
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = -float('Inf')

                # 3. Sample from the filtered distribution
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                generated_ids.append(next_token)
                current_tokens = next_token # Only pass the single new token in the next iteration
                
                if next_token.item() == tokenizer.eos_token_id:
                    break

        # 6. Decode and Display
        full_sequence = torch.cat(generated_ids, dim=1)
        result = tokenizer.decode(full_sequence[0], skip_special_tokens=True)
        print(f"\rAssistant: {result}")

if __name__ == "__main__":
    main()