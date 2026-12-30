"""OpenAI 호환 엔드포인트(vLLM 등) 클라이언트. 설정하지 않으면 LLM 없이 동작한다."""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import urllib.request
from urllib.parse import urlsplit


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# 프록시와 리다이렉트를 끄면 검사한 주소 밖으로 문서가 나갈 경로가 줄어든다.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def assert_internal(url: str) -> None:
    """문서가 외부로 나가지 않도록 사설망 주소만 허용한다."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("AGR_LLM_URL은 http(s) 주소여야 합니다")
    for info in socket.getaddrinfo(parts.hostname, parts.port or 80, type=socket.SOCK_STREAM):
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not (ip.is_private or ip.is_loopback):
            raise ValueError(f"공인 주소의 LLM은 차단됩니다: {parts.hostname}")


class LLM:
    def __init__(self, url: str, model: str, key: str = "", timeout: float = 60):
        self.url, self.model, self.key, self.timeout = url.rstrip("/"), model, key, timeout

    @classmethod
    def from_env(cls) -> LLM | None:
        url = os.environ.get("AGR_LLM_URL")
        if not url:
            return None
        return cls(url, os.environ.get("AGR_LLM_MODEL", "default"), os.environ.get("AGR_LLM_KEY", ""))

    def chat(self, system: str, user: str) -> str:
        assert_internal(self.url)
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 600,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(), headers)
        with _opener.open(req, timeout=self.timeout) as res:
            return json.load(res)["choices"][0]["message"]["content"]
