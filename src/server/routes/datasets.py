from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

import config
from .models.dataset_preview import DatasetPreview
from .models.training_plan_request import TrainingPlanRequest
from ai_clients.tokenizer import load_tokenizer
from corpus.dataset_repository import DatasetRepository
from corpus.models import packed_chunk_dataset
from workers.dataset_download_job_manager import DatasetDownloadJobManager, LaunchError
from corpus.preparation import Busy


api_router = APIRouter(prefix="/api/datasets")
view_router = APIRouter(prefix="/datasets")
job_manager = DatasetDownloadJobManager()
repo = DatasetRepository()


@view_router.get("/preview")
def index():
    return FileResponse(config.WEB_DIR / "preview.html")


@api_router.get("")
def list_datasets():
    return repo.list_datasets()


def _operation(action, *args):
    try:
        return action(*args)
    except LaunchError as exc:
        raise HTTPException(500, detail={'error': str(exc), 'job_id': exc.job_id}) from exc
    except KeyError as exc:
        raise HTTPException(404, detail='Unknown dataset') from exc
    except (Busy, FileExistsError, FileNotFoundError) as exc:
        raise HTTPException(409, detail='Dataset busy, protected or missing prerequisites. Refresh status.') from exc
    except ValueError as exc:
        raise HTTPException(400, detail='Invalid dataset name or source configuration') from exc
    except Exception as exc:
        raise HTTPException(500, detail='Dataset operation failed. Check storage and retry.') from exc


@api_router.get("/{name}/status")
def dataset_status(name: str):
    return _operation(job_manager.job_status, name)


@api_router.post("/{name}/download")
def start_download(name: str):
    return _operation(job_manager.start, name, 'download')


@api_router.get("/{name}/progress")
def dataset_progress(name: str):
    return dataset_status(name)


@api_router.delete("/{name}")
def delete_dataset(name: str):
    _operation(job_manager.delete, name)
    return {"status": "ok"}


@api_router.post("/{name}/tokenize")
def tokenize_dataset(name: str):
    return _operation(job_manager.start, name, 'tokenize')


@api_router.post("/{name}/normalize")
def normalize_dataset(name: str):
    return _operation(job_manager.start, name, 'normalize')


@api_router.get("/{name}/preview")
def preview_dataset(
    name: str,
    limit: int = Query(20, ge=1, le=200),
    page: int = Query(0, ge=0),
    is_raw: bool = Query(False),
    split_name: str = Query("train"),
):
    try:
        model = repo.get_dataset(name)
        if not model.exists():
            raise HTTPException(status_code=404, detail="Dataset not downloaded.")
        selected = model.get_raw(split_name) if is_raw else model.get_normalized(split_name)
        total_rows = len(selected)
        start = (page - 1) * limit
        rows = [dict(selected[i]) for i in range(start, min(total_rows, start + limit))]
        return DatasetPreview(
            name=name,
            split_name=split_name,
            page=page,
            limit=limit,
            total_rows=total_rows,
            rows=rows,
        )
    except KeyError as e:
        raise HTTPException(422, detail=f"Unknown split {split_name!r} for {name!r}.") from e
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        raise HTTPException(422, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/{name}/training_plan")
def training_plan(name: str, req: TrainingPlanRequest):
    model = repo.get_dataset(name)
    if not model.exists():
        raise HTTPException(status_code=404, detail="Dataset not downloaded.")

    try:
        info = repo.load_dataset_info(name)
    except KeyError as e:
        raise HTTPException(422, detail=f"No registered normalizer for {name!r}.") from e

    try:
        rows = model.get_normalized(req.split_name)
    except KeyError as e:
        raise HTTPException(422, detail=f"Unknown split {req.split_name!r} for {name!r}.") from e
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        raise HTTPException(422, detail=str(e)) from e

    tokenizer = load_tokenizer()
    try:
        counts = packed_chunk_dataset.plan_rows(
            rows, tokenizer, req.block_size,
            normalizer=info.normalizer, dataset_name=name, split=req.split_name,
        )
    except ValueError as e:
        raise HTTPException(422, detail=str(e)) from e

    return {
        **counts,
        "dataset": name,
        "split": req.split_name,
        "vocab_size": tokenizer.vocab_size,
        "sequence_length": req.block_size,
        "batch_size": req.batch_size,
        "tokens_per_step": req.block_size * req.batch_size,
        "steps_per_epoch": (counts["training_samples"] + req.batch_size - 1) // req.batch_size,
    }
