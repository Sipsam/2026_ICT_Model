"""Bounded, in-memory handling of multipart uploads."""

import asyncio
from collections.abc import AsyncGenerator
from typing import Protocol

from fastapi import Request
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.datastructures import FormData
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from .errors import APIError

MAX_DETAILS_BYTES = 32 * 1024


class UploadLimits(Protocol):
    @property
    def max_request_bytes(self) -> int: ...

    @property
    def upload_timeout_seconds(self) -> float: ...


class UploadParser(MultiPartParser):
    def __init__(self, request: Request, settings: UploadLimits, max_files: int) -> None:
        # The total body is bounded before it reaches the parser. Keep private
        # pixels and metadata out of the OS spool directory.
        self.spool_max_size = settings.max_request_bytes
        self.complete = False
        super().__init__(request.headers, _bounded_stream(request, settings.max_request_bytes),
                         max_files=max_files, max_fields=1, max_part_size=MAX_DETAILS_BYTES)

    async def parse(self) -> FormData:
        try:
            form = await super().parse()
            if not self.complete:
                raise APIError("malformed_request")
            return form
        except BaseException:
            # Starlette closes these on MultiPartException only. Other aborts can
            # leave an unfinished file outside the returned FormData.
            for file in self._files_to_close_on_error:
                if not file.closed:
                    file.close()
            raise

    def on_part_begin(self) -> None:
        super().on_part_begin()
        self._header_bytes = 0

    def _count_header_bytes(self, size: int) -> None:
        self._header_bytes += size
        if self._header_bytes > 8192:
            raise MultiPartException("Multipart headers exceed their size limit.")

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._count_header_bytes(end - start)
        super().on_header_field(data, start, end)

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._count_header_bytes(end - start)
        super().on_header_value(data, start, end)

    def on_end(self) -> None:
        self.complete = True


async def _bounded_stream(request: Request, limit: int) -> AsyncGenerator[bytes, None]:
    size = 0
    async for data in request.stream():
        size += len(data)
        if size > limit:
            raise APIError("request_too_large")
        for start in range(0, len(data), 64 * 1024):
            yield data[start:start + 64 * 1024]


async def read_form(request: Request, settings: UploadLimits, max_files: int) -> FormData:
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal():
            raise APIError("malformed_request")
        if len(length) > 12 or int(length) > settings.max_request_bytes:
            raise APIError("request_too_large")
    try:
        media_type, options = parse_options_header(request.headers.get("content-type"))
        if media_type.lower() != b"multipart/form-data":
            raise APIError("unsupported_media_type")
        if not 1 <= len(options.get(b"boundary", b"")) <= 70:
            raise APIError("malformed_request")
        parser = UploadParser(request, settings, max_files)
        async with asyncio.timeout(settings.upload_timeout_seconds):
            form = await parser.parse()
    except TimeoutError:
        raise APIError("upload_timeout") from None
    except (MultiPartException, MultipartParseError, ClientDisconnect, ValueError):
        raise APIError("malformed_request") from None
    return form
