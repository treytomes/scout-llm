from pydantic import BaseModel


class DatasetStatus(BaseModel):
    name: str
    downloaded: bool
    normalized: bool
    tokenized: bool
