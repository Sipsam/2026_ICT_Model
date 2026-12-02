"""Bind and request address checks for the visual service."""

import re
from dataclasses import dataclass, field
from hmac import compare_digest
from ipaddress import ip_address
from pathlib import Path

from starlette.requests import Request

PROXY_TOKEN_HEADER = "x-ict-proxy-token"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_DNS_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"


@dataclass(frozen=True)
class ReverseProxySettings:
    public_host: str
    token: str = field(repr=False)

    def __post_init__(self) -> None:
        if (len(self.public_host) > 253 or not re.fullmatch(rf"(?:{_DNS_LABEL}\.)+{_DNS_LABEL}", self.public_host)
                or not re.search(r"[a-z]", self.public_host.rsplit(".", 1)[-1])):
            raise ValueError("Use a lowercase public DNS name without a scheme, port or path.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.token):
            raise ValueError("The proxy token must be a 32-byte lowercase hex value.")

    @classmethod
    def from_file(cls, public_host: str, token_file: Path) -> "ReverseProxySettings":
        try:
            with token_file.open(encoding="ascii") as source:
                token = source.read(67).rstrip("\r\n")
        except (OSError, UnicodeError):
            raise ValueError("Cannot read the proxy token file.") from None
        return cls(public_host, token)

    def allows(self, request: Request) -> bool:
        if request.client is None or request.client.host != "127.0.0.1":
            return False
        hosts = request.headers.getlist("host")
        if hosts != [self.public_host] and hosts != [f"{self.public_host}:443"]:
            return False
        tokens = request.headers.getlist(PROXY_TOKEN_HEADER)
        if len(tokens) != 1 or not tokens[0].isascii() or not compare_digest(tokens[0], self.token):
            return False
        origins = request.headers.getlist("origin")
        if origins or request.method not in SAFE_METHODS:
            return origins == [f"https://{self.public_host}"]
        return True


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False
