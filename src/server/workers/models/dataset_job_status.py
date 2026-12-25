from pydantic import BaseModel


def public_status(name, readiness, record, live):
    raw, normalized, tokenized = readiness
    download = record['operation'] == 'download'
    matching = download and live is not None and live[0] == record['job_id']
    return dict(name=name, downloaded=raw, normalized=normalized, tokenized=tokenized,
                downloading=download and record['state'] in ('starting', 'running'),
                complete=record['state'] == 'complete', downloaded_bytes=live[1] if matching else 0,
                total_bytes=live[2] if matching else 0, **record)


class DatasetJobStatus(BaseModel):
    name: str
    downloaded: bool
    normalized: bool
    tokenized: bool
    downloading: bool
    downloaded_bytes: int
    total_bytes: int
    complete: bool
    error: str | None
    job_id: str | None
    operation: str | None
    state: str
