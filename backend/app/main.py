"""FastAPI application exposing the predictive maintenance engine."""

from __future__ import annotations

import io
import math
import time
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import training_jobs
from app.db import DataQualityRecord, MaintenanceSchedule, SessionLocal, TrainingRun, get_session, init_db
from app.schemas import DownloadRequest, PredictRequest, ScheduleRequest, Subset, TrainingRunOut
from pm_engine import __version__
from pm_engine.config import SUBSETS, get_settings
from pm_engine.data.download import download_cmapss, missing_files
from pm_engine.data.loader import load_subset
from pm_engine.data.schema import SUBSET_FACTS, file_names
from pm_engine.data.validation import (
    DataValidationError,
    read_raw_table,
    validate_rul_table,
    validate_sensor_table,
)
from pm_engine.logging_config import configure_logging, get_logger
from pm_engine.scheduling.cost_model import CostParams
from pm_engine.scheduling.optimizer import ScheduleConstraints, auto_capacity
from pm_engine.serving import ArtifactsNotFound, Registry

settings = get_settings()
configure_logging(settings.log_level)
log = get_logger("pm_engine.api")
registry = Registry(settings)


def _sanitize(obj):
    """Replace NaN/inf (invalid JSON) with None, recursively."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        return _sanitize(obj.item())
    return obj


def sync_artifacts_to_db() -> None:
    """Register models trained via the CLI so the API history is complete."""
    with SessionLocal() as s:
        for subset in SUBSETS:
            if not registry.is_trained(subset):
                continue
            try:
                svc = registry.get(subset)
            except Exception as exc:
                log.warning("could not load artifacts", extra={"subset": subset, "error": str(exc)})
                continue
            trained_at = svc.meta["trained_at"]
            exists = s.scalars(select(TrainingRun).where(TrainingRun.subset == subset)).all()
            if any((r.config or {}).get("trained_at") == trained_at for r in exists):
                continue
            run = TrainingRun(subset=subset, status="succeeded", stage="imported from artifacts",
                              progress=1.0, champion=svc.champion, metrics=svc.metrics,
                              config={**svc.meta["config"], "trained_at": trained_at},
                              started_at=datetime.fromisoformat(trained_at),
                              finished_at=datetime.fromisoformat(trained_at))
            s.add(run)
            s.commit()
            training_jobs.persist_predictions(run.id, subset, registry)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.paths.ensure()
    init_db()
    sync_artifacts_to_db()
    yield


app = FastAPI(
    title="Predictive Maintenance & Cost-Aware Scheduling Engine",
    version=__version__,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def access_log(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("request", extra={"method": request.method, "path": request.url.path,
                               "status": response.status_code,
                               "ms": round((time.perf_counter() - t0) * 1000, 1)})
    return response


@app.exception_handler(ArtifactsNotFound)
async def _no_artifacts(_: Request, exc: ArtifactsNotFound):
    return JSONResponse(status_code=404, content={"detail": str(exc), "code": "not_trained"})


@app.exception_handler(DataValidationError)
async def _invalid_data(_: Request, exc: DataValidationError):
    return JSONResponse(status_code=422, content=_sanitize({"detail": str(exc),
                                                            "report": exc.report.to_dict()}))


# ---------------------------------------------------------------- health
@app.get("/api/health")
def health(session: Session = Depends(get_session)):
    session.execute(select(1))
    return {"status": "ok", "version": __version__,
            "trained_subsets": [s for s in SUBSETS if registry.is_trained(s)],
            "training_in_progress": training_jobs.is_busy()}


# --------------------------------------------------------------- datasets
@app.get("/api/datasets")
def list_datasets():
    out = []
    for s in SUBSETS:
        missing = missing_files(settings.paths.raw_dir, (s,))
        entry = {"subset": s, "files_present": not missing, "missing_files": missing,
                 "trained": registry.is_trained(s), "facts": SUBSET_FACTS[s]}
        if entry["trained"]:
            try:
                svc = registry.get(s)
                entry.update(trained_at=svc.meta["trained_at"], champion=svc.champion,
                             test_rmse={m: svc.metrics["test"][m]["rmse"] for m in ("lightgbm", "lstm")})
            except Exception as exc:
                entry["load_error"] = str(exc)
        out.append(entry)
    return _sanitize(out)


@app.post("/api/datasets/download")
def download(req: DownloadRequest):
    result = download_cmapss(settings.paths.raw_dir, tuple(req.subsets))
    if result["failed"]:
        raise HTTPException(502, detail={"message": "Some files could not be downloaded; "
                                                    "upload them manually.", **result})
    return result


def _store_report(subset: str, kind: str, source: str, report: dict) -> None:
    with SessionLocal() as s:
        s.add(DataQualityRecord(subset=subset, file_kind=kind, source=source,
                                is_valid=report["is_valid"], report=_sanitize(report)))
        s.commit()


@app.get("/api/datasets/{subset}/quality")
def data_quality(subset: Subset):
    data = load_subset(settings.paths.raw_dir, subset, strict=False)
    reports = {k: r.to_dict() for k, r in data.reports.items()}
    for k, r in reports.items():
        _store_report(subset, k, "disk", r)
    return _sanitize(reports)


@app.post("/api/datasets/{subset}/upload")
async def upload_dataset(subset: Subset, train: UploadFile = File(...), test: UploadFile = File(...),
                         rul: UploadFile = File(...)):
    """Validate an uploaded train/test/RUL triple; it replaces the subset only if fully valid."""
    blobs = {"train": await train.read(), "test": await test.read(), "rul": await rul.read()}
    reports: dict[str, dict] = {}
    try:
        tr_df, tr_rep = validate_sensor_table(read_raw_table(io.BytesIO(blobs["train"])), "train", subset)
        te_df, te_rep = validate_sensor_table(read_raw_table(io.BytesIO(blobs["test"])), "test", subset)
        _, rul_rep = validate_rul_table(read_raw_table(io.BytesIO(blobs["rul"])), te_df, subset)
    except Exception as exc:
        raise HTTPException(422, detail=f"Could not parse uploaded files: {exc}") from exc
    for k, r in (("train", tr_rep), ("test", te_rep), ("rul", rul_rep)):
        reports[k] = r.to_dict()
        _store_report(subset, k, "upload", reports[k])
    if not all(r["is_valid"] for r in reports.values()):
        return JSONResponse(status_code=422, content=_sanitize({"accepted": False, "reports": reports}))
    names = file_names(subset)
    for k, blob in blobs.items():
        (settings.paths.raw_dir / names[k]).write_bytes(blob)
    registry.invalidate(subset)
    return _sanitize({"accepted": True, "reports": reports,
                      "note": "Files stored. Retrain the subset to use them."})


# -------------------------------------------------------------------- EDA
@app.get("/api/eda/{subset}")
def eda(subset: Subset):
    return _sanitize(registry.get(subset).eda)


# --------------------------------------------------------------- training
def _run_out(r: TrainingRun, with_metrics: bool = False) -> dict:
    return TrainingRunOut(
        id=r.id, subset=r.subset, status=r.status, stage=r.stage, progress=r.progress,
        champion=r.champion, error=r.error, started_at=r.started_at.isoformat(),
        finished_at=r.finished_at.isoformat() if r.finished_at else None,
        metrics=r.metrics if with_metrics else None,
    ).model_dump()


@app.post("/api/training/{subset}", status_code=202)
def train(subset: Subset):
    if training_jobs.is_busy():
        raise HTTPException(409, detail="A training job is already running.")
    if missing_files(settings.paths.raw_dir, (subset,)):
        raise HTTPException(400, detail=f"Dataset files for {subset} are missing. Download or upload first.")
    run_id = training_jobs.start_training(subset, registry)
    return {"run_id": run_id}


@app.get("/api/training/runs")
def training_runs(subset: Subset | None = None, session: Session = Depends(get_session)):
    q = select(TrainingRun).order_by(TrainingRun.id.desc()).limit(50)
    if subset:
        q = q.where(TrainingRun.subset == subset)
    return [_run_out(r) for r in session.scalars(q)]


@app.get("/api/training/runs/{run_id}")
def training_run(run_id: int, session: Session = Depends(get_session)):
    r = session.get(TrainingRun, run_id)
    if r is None:
        raise HTTPException(404, "run not found")
    return _sanitize(_run_out(r, with_metrics=True))


# ----------------------------------------------------------------- models
@app.get("/api/models/{subset}")
def model_report(subset: Subset):
    svc = registry.get(subset)
    m = svc.meta
    return _sanitize({
        "subset": subset,
        "trained_at": m["trained_at"],
        "metrics": svc.metrics,
        "config": m["config"],
        "preprocessor": m["preprocessor"],
        "windows": m["windows"],
        "lstm": m["lstm"],
        "lightgbm": m["lightgbm"],
        "timings_s": m["timings_s"],
        "split": {k: len(v) for k, v in m["split"].items()},
        "validation_samples": svc.validation_samples,
        "test_predictions": list(svc.predictions.values()),
        "residuals": {k: v.summary() for k, v in svc.residuals.items()},
    })


@app.get("/api/explain/{subset}/global")
def global_explanation(subset: Subset):
    return _sanitize(registry.get(subset).shap_global)


# ------------------------------------------------------------ predictions
@app.get("/api/fleet/{subset}")
def fleet(subset: Subset, model: str | None = Query(None)):
    svc = registry.get(subset)
    try:
        engines = svc.fleet(model)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    counts: dict[str, int] = {}
    for e in engines:
        counts[e["risk_level"]] = counts.get(e["risk_level"], 0) + 1
    return _sanitize({"subset": subset, "model": svc.resolve_model(model), "champion": svc.champion,
                      "risk_counts": counts, "engines": engines})


@app.get("/api/units/{subset}/{unit}")
def unit_detail(subset: Subset, unit: int, model: str | None = Query(None)):
    svc = registry.get(subset)
    try:
        return _sanitize(svc.unit_detail(unit, model))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/predict/{subset}")
def predict(subset: Subset, req: PredictRequest):
    svc = registry.get(subset)
    return _sanitize(svc.predict_records(req.rows))


# ------------------------------------------------------------- scheduling
@app.post("/api/schedule/{subset}")
def schedule(subset: Subset, req: ScheduleRequest, session: Session = Depends(get_session)):
    svc = registry.get(subset)
    params = CostParams(**req.cost.model_dump())
    c = req.constraints
    constraints = ScheduleConstraints(
        max_maintenance_per_period=c.max_maintenance_per_period or auto_capacity(len(svc.predictions)),
        period_length_cycles=c.period_length_cycles,
        planning_horizon_cycles=c.planning_horizon_cycles,
        blocked_periods=tuple(c.blocked_periods),
        min_lead_cycles=c.min_lead_cycles,
    )
    try:
        result = _sanitize(svc.schedule(params, constraints, req.model))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    summary = {k: result[k] for k in ("solver", "age_replacement", "expected", "backtest", "n_deferred")}
    rec = MaintenanceSchedule(subset=subset, model=result["model"], cost_params=result["cost_params"],
                              constraints=result["constraints"], summary=summary,
                              plans=[{k: v for k, v in p.items() if k != "curve"} for p in result["plans"]])
    session.add(rec)
    session.commit()
    result["schedule_id"] = rec.id
    return result


@app.get("/api/schedules")
def schedules(subset: Subset | None = None, session: Session = Depends(get_session)):
    q = select(MaintenanceSchedule).order_by(MaintenanceSchedule.id.desc()).limit(20)
    if subset:
        q = q.where(MaintenanceSchedule.subset == subset)
    return [{"id": r.id, "subset": r.subset, "model": r.model, "created_at": r.created_at.isoformat(),
             "cost_params": r.cost_params, "constraints": r.constraints,
             "savings_vs_run_to_failure": ((r.summary.get("backtest") or {})
                                           .get("savings_vs_run_to_failure")),
             "savings_vs_fixed_age": (r.summary.get("backtest") or {}).get("savings_vs_fixed_age")}
            for r in session.scalars(q)]
