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

## Troubleshooting & Training Insights

### Common Issues: Gibberish Output
The gibberish output what you will see (e.g., `attentionmorex You Needi...`) is a classic symptom of a Transformer model that has been undertrained on a dataset that is too small.

Three specific reasons for this behavior in your current setup:
*   **Data Scarcity vs. Parameter Count**: The model has 6 layers and a 512-dimension embedding space (roughly 40-50 million parameters). We are training it from scratch on only three samples in `annotation.jsonl`. A model of this size needs millions of tokens to learn the basic structure of English, let's alone the content of a technical PDF.
*   **Overfitting to Noise**: Because the dataset is so small, the model has "memorized" the token IDs of the PDF and puppies, but it hasn't learned the relationships between them. When we provide a prompt like "attention," it's triggering a "bag of words" recall where it spits out fragments of the "Attention Is All You Need" paper without grammatical coherence.
*   **Lack of Pre-training**: In the industry, we almost never train a Transformer decoder from scratch for a custom project. We start with pre-trained weights (like GPT-2 or Llama) and then perform "Instruction Fine-Tuning" or "Alignment."

### Recommendations for Improvement
*   **Switch to a Pre-trained Backbone**: If your goal is to have a model that actually "understands" the text, I strongly suggest replacing `nn.Embedding` and `TransformerBlock` layers with a pre-trained GPT-2 model from Hugging Face. You would then only train the `visual_proj` layer to map images into that existing text space.
*   **Increase Dataset Size**: If you must train from scratch, you need at least 10,000 to 100,000 unique image/text pairs to see coherent English sentences.
*   **Epochs**: 10 epochs is very low for a "from scratch" training session. Models trained from zero often require thousands of iterations across much larger batches.

### Training Optimization Insights
*   **Warmup Phase**: By using 10% of your steps for warmup, we protect the randomly initialized weights (and your visual projection layer) from being distorted by large gradients in the first few iterations.
*   **Cosine Decay**: This ensures that as the model starts to "fine-tune" its understanding of the data, the updates become smaller and more precise, preventing the weights from "jumping out" of a good local optimum.
*   **Monitoring**: A print statement for the current learning rate is added so you can verify the scheduler is working correctly during your runs.
