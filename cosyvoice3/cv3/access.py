"""What a request has to pass before it reaches a route: the check of its key and the limits for its body."""

from __future__ import annotations

import asyncio
import hmac
import os
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import JSONResponse


def api_key() -> bytes:
    """From VOICE_SERVICE_API_KEY, otherwise from the file that VOICE_SERVICE_API_KEY_FILE names; empty without one."""
    if key := os.fsencode(os.environ.get("VOICE_SERVICE_API_KEY", "")).strip():
        return key
    try:
        return Path(os.environ.get("VOICE_SERVICE_API_KEY_FILE", "")).read_bytes().strip()
    except OSError:  # also when the variable is not set
        return b""


class Authentication:
    """Everything but /health needs the header "Authorization: Bearer KEY", and is refused as long as no key is
    configured.  The key is looked up for every request, so that a new one is valid without a restart."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        app = self.app
        if scope["type"] == "http" and scope["path"].rstrip("/") != "/health":
            scheme, _, given = dict(scope["headers"]).get(b"authorization", b"").partition(b" ")
            if not (key := api_key()):
                app = JSONResponse({"detail": "Voice service authentication is not configured"}, 503)
            elif scheme.lower() != b"bearer" or not hmac.compare_digest(given.strip(), key):
                app = JSONResponse({"detail": "Unauthorized"}, 401, {"WWW-Authenticate": "Bearer"})
        await app(scope, receive, send)


class BodyLimits:
    """A body is read to its end before a route sees the request.  So that this cannot fill the memory or the disk,
    there is a limit for its size, which is larger for uploads (`multipart`) than for others (`plain`), and for the
    number of requests at a time.  Bodies that stop arriving are given up."""

    SECONDS = 30  # without any progress

    def __init__(self, app, *, plain: int, multipart: int, requests: int):
        self.app, self.plain, self.multipart, self.free = app, plain, multipart, requests

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] == "GET":
            return await self.app(scope, receive, send)
        if not self.free:
            return await JSONResponse({"detail": "too many requests at the same time"}, 503)(scope, receive, send)
        upload = dict(scope["headers"]).get(b"content-type", b"").lower().startswith(b"multipart/")
        left, more = self.multipart if upload else self.plain, True

        async def limited():
            nonlocal left, more
            try:
                async with asyncio.timeout(self.SECONDS if more else None):
                    message = await receive()
            except TimeoutError:
                raise HTTPException(503, "the request body does not arrive") from None
            more = message.get("more_body", False)
            left -= len(message.get("body", b""))
            if left < 0:
                raise HTTPException(413, "request body is too large")
            return message

        self.free -= 1
        try:
            await self.app(scope, limited, send)
        finally:
            self.free += 1
