from litestar import Request, Response
from litestar.exceptions import HTTPException, ValidationException
from litestar.exceptions.responses import create_exception_response
from litestar.status_codes import (
    HTTP_404_NOT_FOUND,
    HTTP_409_CONFLICT,
    HTTP_502_BAD_GATEWAY,
    HTTP_503_SERVICE_UNAVAILABLE,
    HTTP_504_GATEWAY_TIMEOUT,
)

from src.clients.errors import UpstreamError, UpstreamTimeoutError, UpstreamUnavailableError
from src.services.tasks import (
    InvalidTaskSubmissionError,
    TaskConflictError,
    TaskNotFoundError,
    TaskPublishUnconfirmedError,
    TaskResultUnavailableError,
    TaskUnavailableError,
)
from src.telemetry import record_error


def upstream_error(request: Request, error: UpstreamError) -> Response:
    if isinstance(error, UpstreamTimeoutError):
        status = HTTP_504_GATEWAY_TIMEOUT
    elif isinstance(error, UpstreamUnavailableError):
        status = HTTP_503_SERVICE_UNAVAILABLE
    else:
        status = HTTP_502_BAD_GATEWAY
    return create_exception_response(request, HTTPException(status_code=status, detail=str(error)))


def task_unavailable(request: Request, error: TaskUnavailableError) -> Response:
    record_error(error)
    headers = {"Retry-After": str(request.app.state.settings.retry_after_seconds)}
    if error.task_id is not None:
        headers["X-Task-Id"] = str(error.task_id)
    status = (
        HTTP_504_GATEWAY_TIMEOUT
        if isinstance(error, TaskPublishUnconfirmedError)
        else HTTP_503_SERVICE_UNAVAILABLE
    )
    return create_exception_response(
        request, HTTPException(status_code=status, detail=str(error), headers=headers)
    )


def task_conflict(request: Request, error: TaskConflictError) -> Response:
    return create_exception_response(
        request, HTTPException(status_code=HTTP_409_CONFLICT, detail=str(error))
    )


def task_not_found(request: Request, error: TaskNotFoundError) -> Response:
    return create_exception_response(
        request, HTTPException(status_code=HTTP_404_NOT_FOUND, detail=str(error))
    )


def task_result_unavailable(_request: Request, error: TaskResultUnavailableError) -> Response:
    return Response(
        content={"detail": "task result is unavailable", "status": error.status},
        status_code=HTTP_409_CONFLICT,
    )


def invalid_task_submission(request: Request, error: InvalidTaskSubmissionError) -> Response:
    return create_exception_response(request, ValidationException(detail=str(error)))


EXCEPTION_HANDLERS = {
    InvalidTaskSubmissionError: invalid_task_submission,
    UpstreamError: upstream_error,
    TaskUnavailableError: task_unavailable,
    TaskConflictError: task_conflict,
    TaskNotFoundError: task_not_found,
    TaskResultUnavailableError: task_result_unavailable,
}
