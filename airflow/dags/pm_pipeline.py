"""Airflow orchestration of the predictive-maintenance pipeline (optional profile).

download -> validate (fails the run on any data error) -> train each subset in parallel.
The API picks up new artifacts automatically (it reloads when run_meta.json changes).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.decorators import dag, task

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


@dag(
    dag_id="predictive_maintenance_pipeline",
    schedule="@weekly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["predictive-maintenance", "cmapss"],
)
def pm_pipeline():
    @task
    def download() -> dict:
        from pm_engine.config import get_settings
        from pm_engine.data.download import download_cmapss

        s = get_settings()
        s.paths.ensure()
        report = download_cmapss(s.paths.raw_dir, tuple(SUBSETS))
        if report["failed"]:
            raise RuntimeError(f"Could not obtain files: {report['failed']}")
        return {k: v for k, v in report.items() if k != "source"}

    @task
    def validate(subset: str) -> dict:
        from pm_engine.config import get_settings
        from pm_engine.data.loader import load_subset

        data = load_subset(get_settings().paths.raw_dir, subset, strict=True)
        return {k: {"is_valid": r.is_valid, "warnings": sum(i.severity == "warning" for i in r.issues)}
                for k, r in data.reports.items()}

    @task(execution_timeout=timedelta(hours=2))
    def train(subset: str, _validation: dict) -> dict:
        from pm_engine.config import get_settings
        from pm_engine.logging_config import configure_logging
        from pm_engine.pipeline.train import run_training

        configure_logging("INFO")
        meta = run_training(subset, get_settings())
        return {"subset": subset, "champion": meta["metrics"]["champion"],
                "test_rmse": {m: meta["metrics"]["test"][m]["rmse"] for m in ("lightgbm", "lstm")}}

    downloaded = download()
    for s in SUBSETS:
        v = validate.override(task_id=f"validate_{s}")(s)
        downloaded >> v
        train.override(task_id=f"train_{s}")(s, v)


pm_pipeline()
