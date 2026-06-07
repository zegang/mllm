import torch.nn as nn

class MultiModalProjector(nn.Module):
    """
    A simple MLP to project visual features into the LLM's embedding space.
    """
    def __init__(self, visual_dim, llm_dim):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(visual_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim)
        )
    def forward(self, x):
        return self.projector(x)