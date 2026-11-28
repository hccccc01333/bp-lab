"""Camp response decryption helpers (XXTEA).

The Camp API returns some authenticated responses as base64(XXTEA(json)).
The key is the ``userKey`` recovered from the login ``encodeRes``.  This is
the standard XXTEA block cipher; the implementation is kept dependency-free
for the local scraper.
"""

from __future__ import annotations

import base64
import json

_MASK = 0xFFFFFFFF
_DELTA = 0x9E3779B9


def _to_uint32_array(buf: bytes, include_length: bool) -> list[int]:
    words: list[int] = []
    for i in range(0, len(buf), 4):
        chunk = buf[i : i + 4]
        words.append(
            (chunk[0] if len(chunk) > 0 else 0)
            | ((chunk[1] if len(chunk) > 1 else 0) << 8)
            | ((chunk[2] if len(chunk) > 2 else 0) << 16)
            | ((chunk[3] if len(chunk) > 3 else 0) << 24)
        )
    if include_length:
        words.append(len(buf))
    return words


def _to_buffer(words: list[int], include_length: bool) -> bytes:
    size = len(words) << 2
    if include_length:
        length = words[-1]
        if length < 0 or length > size - 4:
            return b""
        size = length
    out = bytearray(size)
    for i in range(size):
        out[i] = (words[i >> 2] >> ((i & 3) << 3)) & 0xFF
    return bytes(out)


def _normalize_key(key: bytes) -> list[int]:
    words = _to_uint32_array(key, False)
    while len(words) < 4:
        words.append(0)
    return words


def _mx(sum_: int, y: int, z: int, p: int, e: int, key: list[int]) -> int:
    a = ((z >> 5) ^ ((y << 2) & _MASK)) & _MASK
    b = ((y >> 3) ^ ((z << 4) & _MASK)) & _MASK
    c = (a + b) & _MASK
    d = ((sum_ ^ y) + (key[(p & 3) ^ e] ^ z)) & _MASK
    return (c ^ d) & _MASK


def xxtea_decrypt(data: bytes, key: bytes) -> bytes:
    if not data:
        return b""
    words = _to_uint32_array(data, False)
    key_words = _normalize_key(key)
    n = len(words)
    last = n - 1
    rounds = 6 + 52 // n
    total = (rounds * _DELTA) & _MASK
    y = words[0]
    while total != 0:
        e = (total >> 2) & 3
        for i in range(last, 0, -1):
            z = words[i - 1]
            words[i] = (words[i] - _mx(total, y, z, i, e, key_words)) & _MASK
            y = words[i]
        z = words[last]
        words[0] = (words[0] - _mx(total, y, z, 0, e, key_words)) & _MASK
        y = words[0]
        total = (total - _DELTA) & _MASK
    return _to_buffer(words, True)


def decode_payload(raw: bytes | str, user_key: str) -> bytes:
    """Decode base64(XXTEA(json)) with the Camp userKey."""
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    cipher = base64.b64decode(raw.strip())
    return xxtea_decrypt(cipher, user_key.encode("utf-8"))


def parse_json_response(raw: bytes | str, user_key: str | None = None) -> dict:
    """Parse a Camp response: plain JSON first, encrypted XXTEA fallback."""
    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
        text = raw
    else:
        raw_bytes = raw
        text = raw.decode("utf-8", "ignore")
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    if not user_key:
        raise ValueError(f"response is not JSON and no userKey was supplied: {text[:120]!r}")
    decrypted = decode_payload(raw_bytes, user_key).decode("utf-8", "replace").rstrip("\x00")
    try:
        payload = json.loads(decrypted)
    except json.JSONDecodeError as exc:
        raise ValueError(f"XXTEA decrypted response is not JSON: {decrypted[:200]!r}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"decrypted response is not an object: {type(payload).__name__}")
    return payload
