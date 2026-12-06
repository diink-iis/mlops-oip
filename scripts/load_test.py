"""Closed-loop HTTP benchmark, using only the Python standard library."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import http.client
import json
import math
from pathlib import Path
import platform
import random
import statistics
import threading
import time
from urllib.parse import urlsplit
import urllib.request


def percentile(values, quantile):
    return sorted(values)[max(0, math.ceil(len(values) * quantile) - 1)] if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--output", type=Path, default=Path("reports/load.json"))
    parser.add_argument("--environment", default="Unspecified; record CPU/RAM limits separately")
    args = parser.parse_args()
    if args.concurrency < 1 or args.duration <= 0:
        parser.error("concurrency and duration must be positive")
    with urllib.request.urlopen(args.url + "/v2/models/mnist", timeout=10) as response:
        metadata = json.load(response)
    rng = random.Random(42)
    payloads = [json.dumps({"inputs": [{**tensor, "data": [rng.random() for _ in range(math.prod(tensor["shape"]))]}
                                     for tensor in metadata["inputs"]]}, separators=(",", ":")).encode()
                for _ in range(16)]
    parsed = urlsplit(args.url)
    connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    path = parsed.path.rstrip("/") + f"/v2/models/{metadata['name']}/infer"

    def connect():
        return connection_type(parsed.hostname, parsed.port, timeout=10)

    def validate_response(data):
        body = json.loads(data)
        if body.get("model_name") != metadata["name"] or len(body.get("outputs", [])) != len(metadata["outputs"]):
            return False
        for output, spec in zip(body["outputs"], metadata["outputs"]):
            if any(output.get(key) != spec[key] for key in ("name", "datatype", "shape")):
                return False
            values = output.get("data", [])
            if len(values) != math.prod(spec["shape"]) or not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                return False
        return True

    # Warm up model and HTTP path before timing.
    connection = connect()
    for index in range(20):
        connection.request("POST", path, payloads[index % len(payloads)], {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200 or not validate_response(response.read()):
            raise RuntimeError("Warmup failed")
    connection.close()
    barrier = threading.Barrier(args.concurrency + 1)
    started = [0.0]

    def worker(index):
        connection = connect()
        latencies, successful_latencies = [], []
        statuses, errors = Counter(), Counter()
        barrier.wait()
        try:
            while time.perf_counter() - started[0] < args.duration:
                before = time.perf_counter()
                valid = False
                try:
                    connection.request("POST", path, payloads[index % len(payloads)], {"Content-Type": "application/json"})
                    response = connection.getresponse()
                    data = response.read()
                    statuses[str(response.status)] += 1
                    valid = response.status == 200 and validate_response(data)
                    if not valid:
                        errors[f"HTTP {response.status} or invalid response"] += 1
                except (OSError, http.client.HTTPException, ValueError, TypeError) as exc:
                    errors[type(exc).__name__] += 1
                    connection.close()
                    connection = connect()
                elapsed = (time.perf_counter() - before) * 1000
                latencies.append(elapsed)
                if valid:
                    successful_latencies.append(elapsed)
                index += 1
        finally:
            connection.close()
        return latencies, successful_latencies, statuses, errors

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(worker, index) for index in range(args.concurrency)]
        started[0] = time.perf_counter()
        barrier.wait()
        results = [future.result() for future in futures]
    duration = time.perf_counter() - started[0]
    latencies = [value for result in results for value in result[0]]
    success = [value for result in results for value in result[1]]
    statuses, errors = Counter(), Counter()
    for result in results:
        statuses.update(result[2])
        errors.update(result[3])
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": args.environment, "client_platform": platform.platform(),
        "url": args.url, "model_metadata": metadata, "mode": "closed-loop; HTTP keep-alive",
        "concurrency": args.concurrency, "requested_duration_seconds": args.duration,
        "elapsed_seconds": duration, "requests": len(latencies), "successes": len(success),
        "errors": dict(errors), "http_statuses": dict(statuses),
        "requests_per_second": len(latencies) / duration, "successes_per_second": len(success) / duration,
        "successful_latency_ms": {
            "mean": statistics.mean(success) if success else None,
            "p50": percentile(success, 0.50), "p95": percentile(success, 0.95),
            "p99": percentile(success, 0.99), "max": max(success, default=None),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "model_metadata"}, indent=2))
    if errors or not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
