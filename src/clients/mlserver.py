import math
from urllib.parse import quote

import httpx

from src.clients.errors import (
    UpstreamBadResponseError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from src.schemas.indexing import SPECTER_DIMENSION
from src.schemas.search import PatentMatch


async def _infer(http: httpx.AsyncClient, model_name: str, inputs: list[dict]) -> httpx.Response:
    try:
        response = await http.post(
            f"/v2/models/{quote(model_name, safe='')}/infer", json={"inputs": inputs}
        )
        response.raise_for_status()
        return response
    except httpx.TimeoutException as exc:
        raise UpstreamTimeoutError("MLServer request timed out") from exc
    except httpx.RequestError as exc:
        raise UpstreamUnavailableError("MLServer is unavailable") from exc
    except httpx.HTTPStatusError as exc:
        error_type = (
            UpstreamUnavailableError
            if exc.response.status_code in (404, 503)
            else UpstreamBadResponseError
        )
        raise error_type("MLServer inference failed") from exc


def _text_input(name: str, values: list[str]) -> dict:
    return {"name": name, "datatype": "BYTES", "shape": [len(values)], "data": values}


def _float_output(response: httpx.Response, name: str, shape: list[int]) -> list[float]:
    try:
        (output,) = [item for item in response.json()["outputs"] if item["name"] == name]
        data = output["data"]
        if (
            output["datatype"] != "FP32"
            or output["shape"] != shape
            or not isinstance(data, list)
            or len(data) != math.prod(shape)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in data)
        ):
            raise ValueError(f"Invalid {name} tensor")
        return [float(value) for value in data]
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise UpstreamBadResponseError(f"MLServer returned invalid {name}") from exc


class SpecterEncoderClient:
    def __init__(self, http: httpx.AsyncClient, model_name: str) -> None:
        self.http = http
        self.model_name = model_name

    async def encode(self, text: str) -> list[float]:
        response = await _infer(self.http, self.model_name, [_text_input("text", [text])])
        return _float_output(response, "embeddings", [1, SPECTER_DIMENSION])


class EttinRerankerClient:
    def __init__(self, http: httpx.AsyncClient, model_name: str) -> None:
        self.http = http
        self.model_name = model_name

    async def rerank(self, query: str, patents: list[PatentMatch]) -> list[float]:
        if not patents:
            return []
        response = await _infer(
            self.http,
            self.model_name,
            [
                _text_input("query", [query] * len(patents)),
                _text_input("title", [patent.title for patent in patents]),
                _text_input("abstract", [patent.abstract for patent in patents]),
            ],
        )
        return _float_output(response, "scores", [len(patents)])
