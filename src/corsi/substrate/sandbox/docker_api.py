# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Docker transport for the trusted Linux Broker only."""

import http.client
import json
import socket
from contextlib import contextmanager, suppress

from .payload import MAX_BYTES


class DockerError(RuntimeError):
    def __init__(self, status, message=""):
        self.status = status
        #: Docker's own reason (its response's ``message``), cut short; empty when it gave none.
        self.message = message
        super().__init__(f"Docker operation failed (HTTP {status})" + (f": {message}" if message else ""))


def _reason(raw):
    """The ``message`` of a Docker error response, at most 300 characters."""
    try:
        message = json.loads(raw).get("message")
    except (ValueError, AttributeError):
        return ""
    return message[:300] if isinstance(message, str) else ""


class _Connection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect("/var/run/docker.sock")


class DockerAPI:
    @contextmanager
    def stream(self, path, *, method="GET", timeout=30, on_connect=None):
        connection = _Connection("localhost", timeout=timeout)
        try:
            if on_connect is not None:
                connection.connect()
                transport = connection.sock

                def interrupt():
                    with suppress(OSError):
                        transport.shutdown(socket.SHUT_RDWR)

                on_connect(interrupt)
            connection.request(method, path)
            response = connection.getresponse()
            if not 200 <= response.status < 300:
                raise DockerError(response.status)
            yield response
        finally:
            connection.close()

    @staticmethod
    def request(method, path, body=None, *, archive=False):
        connection = _Connection("localhost", timeout=120)  # local: slow Docker host
        try:
            payload = body if archive else json.dumps(body).encode() if body is not None else None
            connection.request(
                method,
                path,
                payload,
                {"Content-Type": "application/x-tar" if archive else "application/json"},
            )
            response = connection.getresponse()
            raw = response.read(MAX_BYTES * 2 + 1)
            if len(raw) > MAX_BYTES * 2:
                raise ValueError("Docker response exceeds sandbox limit")
            if not 200 <= response.status < 300:
                raise DockerError(response.status, _reason(raw))
            return raw
        finally:
            connection.close()

    def json(self, method, path, body=None):
        raw = self.request(method, path, body)
        return json.loads(raw) if raw else {}
