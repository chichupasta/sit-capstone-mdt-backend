from fastapi import APIRouter, Depends

from app.core.security import require_key
from . import service
from .schemas import EchoRequest, EchoResponse

router = APIRouter(tags=["template"], dependencies=[Depends(require_key)])


@router.post("/echo", response_model=EchoResponse)
def echo(body: EchoRequest):
    return service.echo(body)
