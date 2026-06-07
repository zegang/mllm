# From-Zero MultiModal LLM

This project is a educational implementation of a Multimodal Large Language Model (MLLM) using PyTorch. It is designed to demonstrate how text, images, and videos are fused into a single Transformer backbone.

## Architecture Overview
1.  **Vision Tower**: A pre-trained ResNet/ViT that extracts high-level features from visual inputs.
2.  **Projector**: A Multi-Layer Perceptron (MLP) that maps visual features into the LLM's word embedding space.
3.  **LLM Backbone**: A causal Transformer decoder that processes a sequence of visual "tokens" followed by text tokens.

## Key Features
- **Unified Input**: Images are treated as 1 token, and videos are treated as $N$ tokens (one per frame).
- **Causal Masking**: Implements standard Autoregressive training logic.
- **Modular Design**: Easy to swap the Vision Tower (e.g., to CLIP) or the LLM (e.g., to Llama).

## Setup
```bash
uv pip sync
```

## How it Works
The model concatenates visual embeddings and text embeddings into a single sequence:
`[Video_Frame_1, Video_Frame_2, Image_1, Text_Token_1, Text_Token_2, ...]`

The Transformer treats all of these as generic embeddings, allowing the text tokens to "attend" to the visual information during the generation process.

## Training Plan
1.  **Stage 1: Pre-alignment**: Freeze the LLM and Vision Tower. Train only the `Projector` using Image-Caption pairs.
2.  **Stage 2: Instruction Tuning**: Unfreeze the LLM and train on conversational data containing images and videos.

## Directory Structure
- `models/`: Contains the architecture definitions.
- `data/`: Contains dataset loading and preprocessing logic.
- `train.py`: The entry point for starting training.

## Final Recommendations for Practice:
1.  **Start Small**: Use a tiny vocab size and small hidden dimensions (e.g., 256) to ensure the code runs on your local machine.
2.  **Visual Tokens**: In this version, we average/flatten the vision features. For a more advanced version, look into **Patch Embeddings** (like ViT), where one image becomes 256 separate tokens.
3.  **Tokenizer**: For the `tokenizer.encode` method in the dataset, you can use `from transformers import AutoTokenizer` with a model like `gpt2`.
