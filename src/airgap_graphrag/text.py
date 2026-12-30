"""한국어 텍스트 처리: 정규화, 조사 분리, 토큰화, 자모 유사도."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

# 긴 조사를 먼저 시도한다.
JOSA = ("으로", "에서", "에게", "까지", "부터", "은", "는", "이", "가", "을", "를", "에", "의", "와", "과", "로", "도", "만")
JOSA_RE = "|".join(JOSA)
_WORD = re.compile(r"[A-Za-z]{3}-\d{4}-\d{4,}|[0-9A-Za-z]+|[가-힣]+")
_CORP = re.compile(r"\(주\)|㈜|주식회사")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def strip_josa(word: str) -> str:
    for josa in JOSA:
        if word.endswith(josa) and len(word) - len(josa) >= 2:
            return word[: -len(josa)]
    return word


def words(text: str) -> list[str]:
    """조사를 뗀 단어 단위 토큰."""
    return [strip_josa(w) for w in _WORD.findall(nfc(text).lower())]


def tokens(text: str) -> list[str]:
    """색인용 토큰. 형태소 분석기 없이 쓰기 위해 한글은 글자 bigram을 함께 넣는다."""
    out: list[str] = []
    for w in words(text):
        out.append(w)
        if "가" <= w[0] <= "힣" and len(w) > 2:
            out.extend(w[i : i + 2] for i in range(len(w) - 1))
    return out


def name_key(name: str) -> str:
    """법인 표기, 공백, 대소문자 차이를 없앤 비교용 키."""
    return re.sub(r"\s+", "", _CORP.sub("", nfc(name))).lower()


def jamo_similarity(a: str, b: str) -> float:
    da, db = unicodedata.normalize("NFD", a), unicodedata.normalize("NFD", b)
    return SequenceMatcher(None, da, db, autojunk=False).ratio()
