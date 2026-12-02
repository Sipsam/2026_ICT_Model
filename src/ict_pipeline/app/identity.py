"""Identity captured when a request is authorized."""

from dataclasses import dataclass
from typing import Literal

Role = Literal["admin", "reviewer", "operator", "viewer"]
AccountStatus = Literal["pending", "active", "rejected", "disabled"]


@dataclass(frozen=True)
class Actor:
    id: str
    role: Role
    display_name: str
    request_id: str
