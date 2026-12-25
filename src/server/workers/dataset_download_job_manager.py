import threading

from corpus import preparation
from corpus.dataset_repository import DatasetRepository
from corpus.models.dataset import Dataset
from corpus.normalizers.normalizer_factory import NormalizerFactory
from .dataset_download_job import DatasetDownloadJob
from .models.dataset_job_status import DatasetJobStatus, public_status


class LaunchError(RuntimeError):
    def __init__(self, job_id):
        super().__init__('Preparation could not start. Check configuration and retry.')
        self.job_id = job_id


def _run_stage(data, operation, lease, normalizer):
    try:
        data.prepare(operation, lease, normalizer=normalizer)
    except Exception:
        # The owner persisted a terminal result. Never pass raw worker data to clients.
        return


class DatasetDownloadJobManager:
    """Worker references provide optional byte counters, never the admission lock."""

    def __init__(self):
        self.jobs: dict[str, DatasetDownloadJob] = {}
        self.repo = DatasetRepository()

    def job_status(self, name: str) -> DatasetJobStatus:
        info = self.repo.load_dataset_info(name)
        data = self.repo.get_dataset(name)
        path = Dataset(name, info.normalizer).path
        job = self.jobs.get(name)
        # Readiness may change as a job commits. Retry if the durable operation
        # changed while opening the selected generation.
        for _ in range(3):
            record = preparation.latest(path, info.normalizer)
            if isinstance(data, Dataset):
                flags = data.readiness()
            else:
                flags = data.is_downloaded(), data.is_normalized(), data.is_tokenized()
            if record == preparation.latest(path, info.normalizer):
                break
        else:
            raise preparation.Busy()
        live = None
        if job is not None:
            jid = getattr(job, 'job_id', None)
            if record['state'] == 'idle' and job.running and not isinstance(jid, str):
                # Compatibility for a running in-memory download without a ledger.
                jid = f'local-{id(job)}'
                record.update(job_id=jid, operation='download', state='running')
            live = (jid, job.downloaded_bytes, job.total_bytes)
        return DatasetJobStatus(**public_status(name, flags, record, live))

    def start_download(self, name):
        # Existing direct manager callers coalesce an already running local job.
        # HTTP callers use start(), which always reports contention explicitly.
        if name in self.jobs and self.jobs[name].running:
            return None
        return self.start(name, 'download')

    def start(self, name, operation):
        info = self.repo.load_dataset_info(name)
        data = Dataset(name, info.normalizer)
        if operation == 'download' and not (info.hf_path or info.local_path):
            raise ValueError('Dataset has no hf_path or local_path')
        lease = data.reserve(operation)
        try:
            if operation == 'download':
                job = DatasetDownloadJob(name=name, hf_dataset=info.hf_path,
                                         normalizer_name=info.normalizer, local_path=info.local_path)
                job.bind(data, lease)
                self.jobs[name] = job
                job.start()
            else:
                normalizer = (NormalizerFactory().get_normalizer(info.normalizer)
                              if operation == 'normalize' else None)
                threading.Thread(target=_run_stage, args=(data, operation, lease, normalizer),
                                 daemon=True).start()
        except Exception as exc:
            lease.finish(False)
            raise LaunchError(lease.job_id) from exc
        return dict(status='started', job_id=lease.job_id, operation=operation)

    def delete(self, name: str) -> None:
        self.repo.load_dataset_info(name)
        self.repo.get_dataset(name).delete()
        self.jobs.pop(name, None)
