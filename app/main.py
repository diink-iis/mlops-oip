"""OIP v2 HTTP/JSON service. The model is loaded once per worker, offline."""
import asyncio
from contextlib import asynccontextmanager
import json
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool

from app.model import Model, MODEL_NAME, MODEL_VERSION
from app.protocol import ProtocolError, validate_request

MAX_BODY_BYTES = 128 * 1024
MAX_PENDING_PER_WORKER = 32
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    app.state.model = Model()
    app.state.inference_slot = asyncio.Semaphore(1)
    app.state.pending = 0
    yield
    app.state.model = None


class ProtocolJSONResponse(JSONResponse):
    def render(self, content):
        # Escaped Unicode also safely round-trips arbitrary JSON request IDs.
        return json.dumps(content, ensure_ascii=True, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")


app = FastAPI(title="MNIST Open Inference Protocol", version="1.0.0", lifespan=lifespan,
              default_response_class=ProtocolJSONResponse)


@app.exception_handler(ProtocolError)
async def protocol_error(request, exc):
    return JSONResponse({"error": str(exc)}, status_code=exc.status)


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse({"error": "Invalid request"}, status_code=400)


@app.exception_handler(Exception)
async def internal_error(request, exc):
    logger.error("Inference service error", exc_info=exc)
    return JSONResponse({"error": "Internal server error"}, status_code=500)


def get_model(request, model_name=None, model_version=None):
    if model_name is not None and model_name != MODEL_NAME:
        raise ProtocolError("Unknown model", 404)
    if model_version is not None and model_version != MODEL_VERSION:
        raise ProtocolError("Unknown model version", 404)
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise ProtocolError("Model is not ready", 503)
    return model


@app.get("/v2")
@app.get("/v2/", include_in_schema=False)
async def server_metadata():
    return {"name": "mlops-oip", "version": "1.0.0", "extensions": []}


@app.get("/v2/health/live")
async def live():
    return {"live": True}


@app.get("/v2/health/ready")
async def ready(request: Request):
    get_model(request)
    # The upstream REST markdown names this field 'live', also for readiness.
    return {"live": True}


@app.get("/v2/models/{model_name}/ready")
@app.get("/v2/models/{model_name}/versions/{model_version}/ready")
async def model_ready(request: Request, model_name: str, model_version: str | None = None):
    get_model(request, model_name, model_version)
    return {"name": MODEL_NAME, "ready": True}


@app.get("/v2/models/{model_name}")
@app.get("/v2/models/{model_name}/versions/{model_version}")
async def model_metadata(request: Request, model_name: str, model_version: str | None = None):
    return get_model(request, model_name, model_version).metadata()


def reject_non_json_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


async def read_json(request):
    media_type = request.headers.get("content-type", "application/json").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise ProtocolError("Content-Type must be application/json", 415)
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            length = int(content_length)
        except ValueError:
            raise ProtocolError("Invalid Content-Length") from None
        if length > MAX_BODY_BYTES:
            raise ProtocolError("Request body too large", 413)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise ProtocolError("Request body too large", 413)
        body.extend(chunk)
    try:
        return json.loads(body, parse_constant=reject_non_json_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ProtocolError("Malformed JSON") from None


@app.post("/v2/models/{model_name}/infer")
@app.post("/v2/models/{model_name}/versions/{model_version}/infer")
async def infer(request: Request, model_name: str, model_version: str | None = None):
    model = get_model(request, model_name, model_version)
    if request.app.state.pending >= MAX_PENDING_PER_WORKER:
        raise ProtocolError("Server busy; retry later", 503)
    request.app.state.pending += 1
    try:
        body = await read_json(request)
        values, include_output = validate_request(body, model)
        outputs = []
        if include_output:
            # One evaluator call per worker avoids shared mutable runtime state.
            # Moving CPU work off the event loop keeps health probes responsive.
            async with request.app.state.inference_slot:
                data = await run_in_threadpool(model.predict, values)
            outputs = [{**model.output, "data": data}]
        response = {"model_name": MODEL_NAME, "model_version": MODEL_VERSION, "outputs": outputs}
        if "id" in body:
            response["id"] = body["id"]
        return response
    finally:
        request.app.state.pending -= 1
