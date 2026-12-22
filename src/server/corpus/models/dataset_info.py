class DatasetInfo:
    name: str
    hf_path: str | None
    local_path: str | None
    normalizer: str

    def __init__(self, name: str, hf_path: str | None, normalizer: str, local_path: str | None = None) -> None:
        self.name = name
        self.hf_path = hf_path
        self.local_path = local_path
        self.normalizer = normalizer