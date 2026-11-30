# Copyright 2026 INTOSYN
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the LICENSE and NOTICE files.
from __future__ import annotations
import base64
import re
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from .common import canonical, digest, strict_keys

class PackError(ValueError):
    pass


def verify_pack(data: bytes, trusted_keys: dict[str, str], max_bytes: int = 16*1024*1024) -> dict:
    import json
    if len(data) > max_bytes:
        raise PackError("The experiment pack exceeds the size limit")
    try:
        envelope = json.loads(data, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        strict_keys(envelope, {"payload", "key_id", "signature"})
        raw_key = base64.b64decode(trusted_keys[envelope["key_id"]], validate=True)
        sig = base64.b64decode(envelope["signature"], validate=True)
        Ed25519PublicKey.from_public_bytes(raw_key).verify(sig, canonical(envelope["payload"]))
        payload = envelope["payload"]
        strict_keys(payload, {"schema", "pack_id", "backend", "provenance", "data"},
                    {"created_utc", "reference_receipt"})
        if payload["schema"] != "aritheia.pack.v1":
            raise PackError("Unsupported experiment pack version")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", payload["pack_id"]):
            raise PackError("Invalid experiment pack ID")
        if payload["backend"] not in {"fixed_mm_v1", "private_core_v1"}:
            raise PackError("An experiment pack may not run code or load arbitrary modules")
        if payload["provenance"] not in {"software_fixture", "publisher_validated"}:
            raise PackError("An experiment pack must state its provenance")
        if payload["provenance"] == "publisher_validated" and not payload.get("reference_receipt"):
            raise PackError("A publisher-validated reference lacks the publisher's validation receipt")
        return payload
    except PackError:
        raise
    except Exception as e:
        raise PackError("The experiment pack failed the signature, trust-root or format check") from e


def load_pack(path: str | Path, keys: dict[str, str], limit: int) -> tuple[dict, str]:
    p = Path(path)
    with p.open("rb") as f:
        data = f.read(limit + 1)
    return verify_pack(data, keys, limit), digest(data)


def cached_pack(cache: Path, keys: dict[str, str], limit: int) -> Path | None:
    if not cache.exists():
        return None
    for p in sorted(cache.glob("*.agpack"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            load_pack(p, keys, limit)
            return p
        except (OSError, PackError):
            continue
    return None
