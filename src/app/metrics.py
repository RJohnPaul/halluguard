from prometheus_client import Counter, Histogram


REQUEST_COUNT = Counter(
    "requests_total",
    "Total HTTP requests",
    ["endpoint"],
)

REQUEST_LATENCY = Histogram(
    "request_latency_seconds",
    "Latency per endpoint",
    ["endpoint"],
)
