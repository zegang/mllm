from pydantic import BaseModel, Field, field_validator

class MLLMConfig(BaseModel):
    model_type: str = "mllm-v1"
    version: str = "0.1.0"
    llm_dim: int = Field(..., gt=0, description="Dimension of the LLM embeddings")
    n_heads: int = Field(..., gt=0)
    n_layers: int = Field(..., gt=0)
    max_frames: int = Field(..., ge=0)
    vocab_size: int = Field(..., gt=0)
    max_context_length: int = Field(512, gt=0, description="Maximum sequence length (visual + text)")
    temperature: float = Field(0.7, gt=0, description="Sampling temperature")
    top_p: float = Field(0.9, gt=0, le=1.0, description="Nucleus sampling threshold")
    lr: float = Field(None, description="Training learning rate (Metadata)")

    @field_validator("llm_dim")
    @classmethod
    def validate_dim_heads(cls, v: int, info):
        if "n_heads" in info.data and v % info.data["n_heads"] != 0:
            raise ValueError(f"llm_dim ({v}) must be divisible by n_heads ({info.data['n_heads']})")
        return v

    def save(self, path: str):
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=4))

    @classmethod
    def load(cls, path: str):
        with open(path, "r") as f:
            return cls.model_validate_json(f.read())