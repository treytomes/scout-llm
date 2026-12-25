import importlib
import threading
from pathlib import Path
from huggingface_hub import HfApi
from datasets import load_dataset, Dataset

from corpus.models.dataset import save_splits
from corpus.normalizers.dataset_normalizer import IDatasetNormalizer
from corpus.normalizers.reflective_text_normalizer import ReflectiveTextNormalizer
from corpus.bounded import MAX_RAW_BYTES, MAX_BYTES, fresh_stage


class DatasetDownloadJob:
    def __init__(self, name: str, hf_dataset: str | None, normalizer_name: str, local_path: str | None = None):
        self.name = name
        self.hf_dataset = hf_dataset
        self.local_path = local_path
        self.downloaded_bytes = 0
        self.total_bytes = 0
        self.running = False
        self.complete = False
        self.error: str | None = None
        self.thread: threading.Thread | None = None
        self.normalizer = DatasetDownloadJob._load_normalizer(normalizer_name)

    def bind(self, data, lease):
        self._data = data
        self._lease = lease
        self.job_id = lease.job_id

    def start(self) -> None:
        if self.running:
            return
        if not hasattr(self, '_lease'):
            raise RuntimeError('Use DatasetDownloadJobManager to admit a download')
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.running = True
        try:
            self.thread.start()
        except Exception:
            self.running = False
            raise

    @staticmethod
    def _load_normalizer(class_name: str) -> IDatasetNormalizer:
        module = importlib.import_module("corpus.normalizers")
        cls = getattr(module, class_name)
        return cls()

    def _run(self) -> None:
        try:
            self._data.prepare('download', self._lease, normalizer=self.normalizer,
                               download=self._load_local if self.local_path else self._load_huggingface)
            self.complete = True
        except Exception:
            self.error = 'Download failed. Check source and retry.'
        finally:
            self.running = False

    def _load_huggingface(self, raw_dir: Path) -> None:
        print(f"Loading HuggingFace dataset: {self.hf_dataset}")
        ds = load_dataset(self.hf_dataset)

        try:
            info = HfApi().dataset_info(self.hf_dataset)
            self.total_bytes = sum(
                s.size for s in info.siblings if s.size
            )
        except Exception:
            self.total_bytes = 0

        print(f"Saving raw dataset to {raw_dir}")
        save_splits(ds, raw_dir)

    def _load_local(self, raw_dir: Path) -> None:
        src = Path(self.local_path)
        if not src.exists():
            raise FileNotFoundError(f"Local file not found: {src}")

        print(f"Loading local file: {src}")
        limit = MAX_RAW_BYTES if isinstance(self.normalizer, ReflectiveTextNormalizer) else MAX_BYTES
        with src.open('rb') as stream:
            payload = stream.read(limit + 1)
        self.total_bytes = max(len(payload), src.stat().st_size)
        if self.total_bytes > limit:
            raise ValueError(f'{src}: {self.total_bytes} bytes exceeds limit {limit}')
        text = payload.decode('utf-8')
        # A local reflective file is one capped raw source row, not a normalized batch.
        with fresh_stage(raw_dir) as stage:
            Dataset.from_dict({'text': [text]}).save_to_disk(stage)
