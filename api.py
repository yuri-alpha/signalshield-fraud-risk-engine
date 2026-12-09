"""FastAPI demo. It returns APPROVE/REVIEW recommendations, never payment actions."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from signalshield.engine import load_engine, score_transaction

app = FastAPI(
    title="SignalShield API",
    description="Synthetic-data fraud risk scoring and review recommendations.",
    version="0.1.0",
)
model, policy = load_engine()


class Transaction(BaseModel):
    amount: float = Field(gt=0)
    account_age_days: float = Field(ge=0)
    transactions_1h: int = Field(ge=0)
    devices_30d: int = Field(ge=1)
    merchant_risk: float = Field(ge=0, le=1)
    is_international: int = Field(ge=0, le=1)
    is_new_device: int = Field(ge=0, le=1)
    distance_from_last_km: float = Field(ge=0)
    chargebacks_90d: int = Field(ge=0)
    known_compromised_device: int = Field(ge=0, le=1)
    event_hour: int = Field(ge=0, le=23)


@app.get("/health")
def health():
    return {"status": "ok", "model": policy["model_name"], "policy_version": policy["policy_version"]}


@app.post("/score")
def score(payload: Transaction):
    try:
        return score_transaction(model, policy, payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
