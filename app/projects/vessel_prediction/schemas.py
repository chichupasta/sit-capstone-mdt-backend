"""Request bodies. extra="allow" keeps old clients working if they send additional fields."""
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

Number = Union[int, float]


class _Base(BaseModel):
    model_config = ConfigDict(extra="allow")


class HistoryRequest(_Base):
    startTimestamp: Number
    endTimestamp: Number
    limit: Optional[int] = Field(default=None, ge=1)
    minLat: Optional[float] = None
    maxLat: Optional[float] = None
    minLon: Optional[float] = None
    maxLon: Optional[float] = None
    vesselTypes: Optional[List[str]] = None


class PredictionRequest(_Base):
    vesselID: Union[str, int]
    currentTimestamp: Number
    limit: Optional[int] = Field(default=None, ge=1)
    minutesAhead: Union[Number, List[Number], None] = None
    history: Optional[List[Dict[str, Any]]] = None      # data source "http" only: caller supplies pings
    includeFuture: Optional[bool] = None
    requestId: Optional[str] = None


class IntegrationRequest(PredictionRequest):
    model: Literal["xgb", "tcn"] = "xgb"
