"""Transaction contract shared by the REST and CSV interfaces."""

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

MAX_BATCH = 500
Amount = Annotated[float, Field(strict=True, gt=0, le=1_000_000, allow_inf_nan=False)]
Score = Annotated[float, Field(ge=0, le=1)]


class Transaction(BaseModel):
    """One authorization request. Historical inputs must exclude the current event."""

    model_config = ConfigDict(extra="forbid", strict=True)
    timestamp: AwareDatetime = Field(description="ISO 8601 event time with timezone, 2000–2100")
    amount: Amount = Field(description="Transaction amount in USD")
    avg_amount_30d: Amount = Field(description="Mean USD amount in the preceding 30 days")
    transactions_1h: int = Field(ge=0, le=10_000, description="Prior events in the last hour")
    account_age_days: int = Field(ge=0, le=50_000)
    distance_km: float = Field(ge=0, le=20_100, description="Distance from home in kilometers")
    new_device: bool
    international: bool
    channel: Literal["online", "store", "atm"]
    merchant_category: Literal["retail", "travel", "grocery", "electronics", "services"]

    @field_validator("timestamp", mode="before")
    @classmethod
    def parse_timestamp(cls, value: object) -> datetime:
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                raise ValueError("Invalid ISO 8601 timestamp") from None
        if not isinstance(value, datetime) or not 2000 <= value.year <= 2100:
            raise ValueError("Expected an ISO 8601 timestamp in 2000–2100")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH)


class Factor(BaseModel):
    feature: str
    impact: float = Field(ge=-1, le=1, description="Score minus score with a reference value")


class Prediction(BaseModel):
    risk_score: Score = Field(description="Model score, not a calibrated probability of fraud")
    flagged: bool = Field(description="Whether the score meets the review threshold")
    factors: list[Factor]
