"""Errors the business code can raise without knowing anything about HTTP."""


class AppError(Exception):
    status_code = 500

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class NotFoundError(AppError):
    status_code = 404


class UnprocessableError(AppError):     # input is valid JSON but cannot be used (e.g. too little history)
    status_code = 422


class UpstreamError(AppError):          # another backend answered badly
    status_code = 502


class UpstreamTimeout(AppError):        # another backend did not answer in time
    status_code = 504
