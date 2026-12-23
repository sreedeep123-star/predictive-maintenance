"""Background training jobs with progress persisted to the database."""

from __future__ import annotations

import threading
import traceback
from datetime import datetime, timezone

from app.db import PredictionRecord, SessionLocal, TrainingRun
from pm_engine.logging_config import get_logger
from pm_engine.pipeline.train import run_training
from pm_engine.serving import Registry

log = get_logger(__name__)

_train_lock = threading.Lock()


def is_busy() -> bool:
    return _train_lock.locked()


def _update(run_id: int, **fields) -> None:
    with SessionLocal() as s:
        run = s.get(TrainingRun, run_id)
        for k, v in fields.items():
            setattr(run, k, v)
        s.commit()


def persist_predictions(run_id: int, subset: str, registry: Registry) -> int:
    svc = registry.get(subset)
    with SessionLocal() as s:
        n = 0
        for unit, p in svc.predictions.items():
            for model in ("lightgbm", "lstm"):
                s.add(PredictionRecord(run_id=run_id, subset=subset, unit=unit, model=model,
                                       predicted_rul=p[model], true_rul=p["true_rul"],
                                       last_cycle=p["last_cycle"]))
                n += 1
        s.commit()
    return n


def _worker(run_id: int, subset: str, registry: Registry) -> None:
    with _train_lock:
        _update(run_id, status="running", stage="starting", progress=0.0)

        def progress(stage: str, frac: float) -> None:
            _update(run_id, stage=stage, progress=round(frac, 3))

        try:
            meta = run_training(subset, registry.settings, progress)
            registry.invalidate(subset)
            _update(run_id, status="succeeded", finished_at=datetime.now(timezone.utc),
                    champion=meta["metrics"]["champion"], metrics=meta["metrics"],
                    config=meta["config"], progress=1.0, stage="done")
            persist_predictions(run_id, subset, registry)
        except Exception as exc:
            log.exception("training failed", extra={"subset": subset})
            _update(run_id, status="failed", finished_at=datetime.now(timezone.utc),
                    error=f"{exc}\n{traceback.format_exc(limit=5)}")


def start_training(subset: str, registry: Registry) -> int:
    with SessionLocal() as s:
        run = TrainingRun(subset=subset, status="queued", progress=0.0)
        s.add(run)
        s.commit()
        run_id = run.id
    threading.Thread(target=_worker, args=(run_id, subset, registry), daemon=True).start()
    return run_id
