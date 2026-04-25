from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import CONFIG
from .logging import configure_logging
from .metrics import REQUEST_COUNT, REQUEST_LATENCY
from .routes.classify import router as classify_router
from .routes.generate import router as generate_router
from .routes.retrieve import router as retrieve_router
from .routes.verify import router as verify_router
from .routes.risk import router as risk_router
from .routes.rewrite import router as rewrite_router
from .routes.pipeline import router as pipeline_router


configure_logging(CONFIG.log_level)

app = FastAPI(title=CONFIG.app_name)

if CONFIG.cors_origins.strip() == "*":
    allow_origins = ["*"]
else:
    allow_origins = [origin.strip() for origin in CONFIG.cors_origins.split(",") if origin.strip()]

# Always ensure localhost frontend origins are allowed
_frontend_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
for _fo in _frontend_origins:
    if _fo not in allow_origins and "*" not in allow_origins:
        allow_origins.append(_fo)

# Starlette forbids allow_credentials=True when allow_origins=["*"]
_is_wildcard = allow_origins == ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=not _is_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    endpoint = request.url.path
    REQUEST_COUNT.labels(endpoint=endpoint).inc()
    with REQUEST_LATENCY.labels(endpoint=endpoint).time():
        return await call_next(request)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


app.include_router(classify_router)
app.include_router(generate_router)
app.include_router(retrieve_router)
app.include_router(verify_router)
app.include_router(risk_router)
app.include_router(rewrite_router)
app.include_router(pipeline_router)
