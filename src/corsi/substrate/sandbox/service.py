# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Authenticated, finite HTTP control scope for a containerized Broker."""

import hmac
import json
import logging
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from corsi.substrate.telemetry.log_redaction import redact_text, secrets_from

from .broker import Broker, BrokerUncertain, scope_token
from .payload import MAX_BYTES

_logger = logging.getLogger(__name__)
_EXPIRY_WARNING_INTERVAL = 60


def handler(broker):
    secrets = secrets_from(getattr(broker, "gateways", None), {"secret": getattr(broker, "secret", None)})

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):  # noqa: N802
            self.connection.settimeout(10)
            status = 200
            try:
                operation = self.path.removeprefix("/v1/")
                if not self.path.startswith("/v1/") or operation not in {
                    "create",
                    "start",
                    "wait",
                    "logs",
                    "delete",
                    "health",
                    "artifact",
                    "release_artifacts",
                    "worker_history",
                }:
                    raise ValueError("Unsupported Broker operation")
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("Chunked control requests are not accepted")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES * 2:
                    raise ValueError("Invalid Broker request size")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("Expected Broker request object")
                run_id, execution_id = request.get("run_id"), request.get("execution_id")
                if any(not isinstance(v, str) or not v or len(v) > 512 for v in (run_id, execution_id)):
                    raise ValueError("Invalid Broker scope")
                expected = "Bearer " + scope_token(broker.secret, run_id, execution_id)
                if not hmac.compare_digest(self.headers.get("Authorization", ""), expected):
                    status, result = 403, dict(error="Broker authorization failed")
                elif operation == "create":
                    result = broker.create(request)
                elif operation == "health" and set(request) == {"run_id", "execution_id"}:
                    result = broker.health() if hasattr(broker, "health") else {}
                elif operation == "artifact":
                    if set(request) != {"run_id", "execution_id", "artifact_id", "offset", "limit"}:
                        raise ValueError("Unexpected Broker artifact arguments")
                    result = broker.artifact(**request)
                elif operation == "worker_history":
                    required = {"run_id", "execution_id", "sequence"}
                    if not required <= request.keys() <= required | {"response"}:
                        raise ValueError("Unexpected Worker history arguments")
                    result = broker.worker_history(**request)
                else:
                    if set(request) != {"run_id", "execution_id"}:
                        raise ValueError("Unexpected Broker control arguments")
                    result = getattr(broker, operation)(run_id, execution_id)
            except BrokerUncertain:
                status, result = (
                    409,
                    dict(error="Execution state is uncertain; reconcile owned resources"),
                )
            except TimeoutError:
                status, result = 408, dict(error="Sandbox deadline reached")
            except (ValueError, TypeError, KeyError):
                status, result = 400, dict(error="Invalid sandbox request")
            except Exception:
                # The client sees only a generic failure; the Broker's own log keeps the cause, redacted.
                _logger.warning(
                    "Broker %s failed: %s",
                    redact_text(self.path, secrets)[:64],
                    redact_text(traceback.format_exc(), secrets),
                )
                status, result = (
                    503,
                    dict(error="Broker operation failed; retain execution identity"),
                )
            raw = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except OSError:
                pass  # The execution journal, not the response, owns the result.

    return Handler


def expire(broker, stopped):
    """A lost client cannot extend a persisted task deadline."""
    last_warning = {}
    secrets = secrets_from(getattr(broker, "gateways", None), {"secret": getattr(broker, "secret", None)})
    while not stopped.wait(0.2):
        now = time.monotonic()
        last_warning = {
            path: warned_at for path, warned_at in last_warning.items() if now - warned_at < _EXPIRY_WARNING_INTERVAL
        }
        for path in broker.directory.glob("*.json"):
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            if record.get("cleanup_confirmed"):
                try:
                    broker.expire_artifacts(record)
                except OSError:
                    pass  # Retry removal on the next sweep.
                continue
            deadline = record.get("deadline")
            if type(deadline) not in (int, float) or not deadline <= time.time():
                continue
            run_id, execution_id = record.get("run_id"), record.get("execution_id")
            if not all(isinstance(value, str) and value for value in (run_id, execution_id)):
                continue
            try:
                if record["status"] in ("running", "starting"):
                    outcome = broker.wait(run_id, execution_id)
                    if "result" not in outcome:
                        continue
                broker.delete(run_id, execution_id)
            except Exception:
                # Missing business results must not leave an expired task alive.
                # delete still checks recorded ownership and confirms termination.
                try:
                    broker.delete(run_id, execution_id)
                except Exception:
                    if path in last_warning:
                        continue
                    last_warning[path] = time.monotonic()
                    try:
                        _logger.warning(
                            "Expired sandbox cleanup failed (run_id=%r, execution_id=%r)",
                            redact_text(run_id, secrets)[:512],
                            redact_text(execution_id, secrets)[:512],
                        )
                    except Exception:
                        # A diagnostic failure must not interrupt expiry for other tasks.
                        continue


def main():
    configuration = json.loads(Path(os.environ["CORSI_BROKER_CONFIG"]).read_text())
    secret = Path(os.environ["CORSI_BROKER_SECRET_FILE"]).read_text().strip()
    broker = Broker(
        os.environ.get("CORSI_BROKER_STATE", "/state"),
        secret,
        configuration["gateways"],
        configuration["images"],
    )
    stopped = threading.Event()
    watcher = threading.Thread(target=expire, args=(broker, stopped), daemon=True)
    watcher.start()
    try:
        with ThreadingHTTPServer((os.environ.get("CORSI_BROKER_BIND", "127.0.0.1"), 8081), handler(broker)) as server:
            server.serve_forever()
    finally:
        stopped.set()
        watcher.join(timeout=10)


if __name__ == "__main__":
    main()
