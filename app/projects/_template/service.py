"""Business logic. Plain Python in, plain Python out; raise AppError subclasses for failures."""
from app.core.errors import NotFoundError
from .schemas import EchoRequest, EchoResponse


def echo(req: EchoRequest) -> EchoResponse:
    if req.text == "missing":
        raise NotFoundError("Example of a 404 raised from the service.")
    return EchoResponse(text=req.text, length=len(req.text))
