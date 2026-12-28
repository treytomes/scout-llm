import logging

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config as config

# Route scout-llm logger to uvicorn's output so dream cycle and training
# messages appear in the server console without needing --log-level debug.
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
_scout_logger = logging.getLogger(config.LOGGER_NAME)
_scout_logger.setLevel(logging.DEBUG)
_scout_logger.addHandler(_handler)
_scout_logger.propagate = False
from routes import datasets
from routes import tokenizer
from routes import training
from routes import chat
from routes import memory_search


app = FastAPI()
app.mount("/static", StaticFiles(directory=config.WEB_DIR), name="static")
app.include_router(datasets.api_router)
app.include_router(datasets.view_router)
app.include_router(tokenizer.api_router)
app.include_router(tokenizer.view_router)
app.include_router(training.api_router)
app.include_router(training.view_router)
app.include_router(chat.api_router)
app.include_router(chat.view_router)
app.include_router(memory_search.api_router)
app.include_router(memory_search.view_router)


@app.get("/")
def index():
    return FileResponse(config.WEB_DIR / "chat.html")


@app.get("/playroom")
@app.get("/playroom/")
def playroom():
    return FileResponse(config.WEB_DIR / "playroom.html")


@app.get("/control-panel")
@app.get("/control-panel/")
def control_panel():
    return FileResponse(config.WEB_DIR / "index.html")


# @app.get("/test")
# def test():
#     from corpus.dataset_repository import DatasetRepository
#     repo = DatasetRepository()

#     data = repo.list_datasets()
#     ds_name = "WildChat-50M"
#     data = repo.get_dataset(ds_name)
#     if not data.is_normalized():
#         repo.normalize_dataset(ds_name)
#         data = repo.get_dataset(ds_name)
#     data = data.get_rows(False, "train", 20, 0)
#     return {
#         "status": "ok",
#         "data": data,
#     }


@app.get("/api/status")
def status():
    return {
        "training": False,
        "model": "scout-dev",
        "uptime": "unknown"
    }
