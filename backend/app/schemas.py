"""Pydantic request/response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from pm_engine.config import SUBSETS, get_settings

Subset = Literal["FD001", "FD002", "FD003", "FD004"]
ModelName = Literal["lightgbm", "lstm"]

_cost = get_settings().cost


class DownloadRequest(BaseModel):
    subsets: list[Subset] = Field(default_factory=lambda: list(SUBSETS))


class CostParamsIn(BaseModel):
    preventive_cost: float = Field(_cost.preventive_cost, ge=0)
    failure_cost: float = Field(_cost.failure_cost, ge=0)
    downtime_cost_per_cycle: float = Field(_cost.downtime_cost_per_cycle, ge=0)
    planned_downtime_cycles: float = Field(_cost.planned_downtime_cycles, ge=0)
    unplanned_downtime_cycles: float = Field(_cost.unplanned_downtime_cycles, ge=0)
    inspection_cost: float = Field(_cost.inspection_cost, ge=0)
    inspection_interval_cycles: int = Field(_cost.inspection_interval_cycles, ge=1)

    @model_validator(mode="after")
    def failure_exceeds_preventive(self):
        fail = self.failure_cost + self.unplanned_downtime_cycles * self.downtime_cost_per_cycle
        prev = self.preventive_cost + self.planned_downtime_cycles * self.downtime_cost_per_cycle
        if fail <= prev:
            raise ValueError("Total failure cost must exceed total preventive cost.")
        return self


class ConstraintsIn(BaseModel):
    max_maintenance_per_period: int | None = Field(
        _cost.max_maintenance_per_period or None, ge=1, le=500,
        description="Engines that can be serviced per period; omit for auto (5% of fleet).",
    )
    period_length_cycles: int = Field(_cost.period_length_cycles, ge=1, le=50)
    planning_horizon_cycles: int = Field(_cost.planning_horizon_cycles, ge=5, le=400)
    blocked_periods: list[int] = Field(default_factory=list)
    min_lead_cycles: int = Field(0, ge=0)

    @model_validator(mode="after")
    def horizon_covers_period(self):
        if self.planning_horizon_cycles < self.period_length_cycles:
            raise ValueError("Planning horizon must be at least one period long.")
        return self


class ScheduleRequest(BaseModel):
    model: ModelName | None = None
    cost: CostParamsIn = Field(default_factory=CostParamsIn)
    constraints: ConstraintsIn = Field(default_factory=ConstraintsIn)


class PredictRequest(BaseModel):
    rows: list[list[float]] = Field(
        ..., description="Raw C-MAPSS rows: unit, cycle, 3 settings, 21 sensors (26 values each)."
    )

    @field_validator("rows")
    @classmethod
    def non_empty(cls, v):
        if not v:
            raise ValueError("rows must not be empty")
        return v


class TrainingRunOut(BaseModel):
    id: int
    subset: str
    status: str
    stage: str | None
    progress: float
    champion: str | None
    error: str | None
    started_at: str
    finished_at: str | None
    metrics: dict | None = None
