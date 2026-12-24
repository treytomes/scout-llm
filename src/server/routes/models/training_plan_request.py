from pydantic import BaseModel, Field


class TrainingPlanRequest(BaseModel):
    block_size: int = Field(strict=True, ge=2)
    batch_size: int = Field(strict=True, ge=1)
    split_name: str = "train"
