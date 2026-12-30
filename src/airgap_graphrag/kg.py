"""지식그래프 구축: 개체명 인식(NER), 관계 추출(RE), 개체 통합(ER)."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass

from .store import load_json
from .text import JOSA_RE, jamo_similarity, name_key, sentences

ER_THRESHOLD = 0.92
_RIGHT = rf"(?=(?:{JOSA_RE})?(?![가-힣A-Za-z0-9]))"
_LEFT = r"(?<![가-힣A-Za-z0-9])"
_NEGATION = re.compile(r"않|없|아니|부인")
_SUBJECT = {"은", "는", "이", "가"}


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    surface: str
    type: str
    josa: str = ""


class Extractor:
    """규칙 기반 추출기. 1차로 말뭉치에서 이름 사전을 만들고 2차로 전체 언급을 찾는다."""

    def __init__(self, texts: list[str], ontology: dict | None = None):
        self.onto = ontology or load_json("ontology.json")
        self.names: dict[str, str] = {}
        self.alias_pairs: list[tuple[str, str, str]] = []
        self._discover(texts)
        ordered = sorted(self.names, key=len, reverse=True)
        self._names_re = (
            re.compile(_LEFT + "(" + "|".join(map(re.escape, ordered)) + ")" + _RIGHT) if ordered else None
        )
        self._vuln_re = re.compile(rf"(?<![A-Z0-9]){self.onto['vuln_pattern']}(?!\d)")

    def _discover(self, texts: list[str]) -> None:
        suffix = "|".join(self.onto["org_suffixes"])
        corp = r"(?:\(주\)\s?|㈜\s?|주식회사\s)?"
        solid = re.compile(rf"(?<![가-힣A-Za-z0-9)]){corp}[가-힣A-Za-z0-9]{{2,}}?(?:{suffix}){_RIGHT}")
        spaced = re.compile(rf"{_LEFT}[가-힣A-Za-z0-9]{{2,}} (?:{suffix}){_RIGHT}")
        stop = set(self.onto["org_stopwords"])
        for text in texts:
            for m in solid.finditer(text):
                if name_key(m[0]) in stop:
                    continue
                self.names[m[0]] = "ORG"
                # "정식명(영문명, 이하 약칭)" 형태의 명시적 별칭
                paren = re.match(r"\(([^)]+)\)", text[m.end() :])
                if paren and "이하" in paren[1]:
                    for alias in paren[1].split(","):
                        alias = alias.strip().removeprefix("이하").strip(" ‘’'\"")
                        if len(alias) >= 2:
                            self.names[alias] = "ORG"
                            self.alias_pairs.append(("ORG", m[0], alias))
            for type_, cues in self.onto["quoted_types"].items():
                for m in re.finditer(rf"(?:{'|'.join(cues)})\s?[‘'“\"]([^’'”\"]{{2,30}})[’'”\"]", text):
                    self.names[m[1]] = type_
        # 띄어 쓴 표기("푸른고래 전자")는 붙여 쓴 이름이 실제로 있을 때만 인정한다.
        known = {name_key(n) for n in self.names}
        for text in texts:
            for m in spaced.finditer(text):
                if name_key(m[0]) in known:
                    self.names[m[0]] = "ORG"
        for loc in self.onto["locations"]:
            self.names.setdefault(loc, "LOC")

    def mentions(self, text: str) -> list[Mention]:
        found = [(m.start(), m.end(), m[0], "VULN") for m in self._vuln_re.finditer(text)]
        if self._names_re:
            found += [(m.start(1), m.end(1), m[1], self.names[m[1]]) for m in self._names_re.finditer(text)]
        found.sort()
        out = []
        for start, end, surface, type_ in found:
            tail = re.sub(r"^(?:[’'”\"]|\([^)]*\))+", "", text[end:])
            josa = re.match(rf"(?:{JOSA_RE})(?![가-힣])", tail)
            out.append(Mention(start, end, surface, type_, josa[0] if josa else ""))
        # "A와 B를", "A와 라이브러리 ‘B’를"에서 A도 B의 격을 물려받는다.
        cues = "|".join(c for group in self.onto["quoted_types"].values() for c in group)
        for i in range(len(out) - 2, -1, -1):
            cur, nxt = out[i], out[i + 1]
            gap = text[cur.end : nxt.start]
            if cur.type == nxt.type and re.fullmatch(
                rf"[’'”\"]?(?:와|과|,| 및)\s?(?:(?:{cues})\s?)?[‘'“\"]?", gap
            ):
                out[i] = Mention(cur.start, cur.end, cur.surface, cur.type, nxt.josa)
        return out

    def relations(self, text: str) -> list[tuple[Mention, str, Mention]]:
        out = []
        for sent in sentences(text):
            subjects: list[Mention] = []
            for clause in re.split(r"(?<=[고며만나]),\s", sent):
                ms = self.mentions(clause)
                own = [m for m in ms if m.josa in _SUBJECT]
                subjects = own or subjects  # 이어지는 절에서 생략된 주어
                if _NEGATION.search(clause):
                    continue
                for rule in self.onto["relations"]:
                    if not re.search(rule["trigger"], clause):
                        continue
                    for s in subjects:
                        for d in ms:
                            if (
                                s.type in rule["src"]
                                and d.type in rule["dst"]
                                and d.josa in rule["dst_josa"]
                                and s.surface != d.surface
                            ):
                                out.append((s, rule["name"], d))
        return out


def resolve(surfaces: Counter, alias_pairs: list[tuple[str, str, str]]) -> dict[tuple[str, str], str]:
    """(유형, 표기) → 개체 ID. 정규화 일치, 명시적 별칭, 자모 유사도로 묶는다."""
    keys = list(surfaces)
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a, b):
        parent[find(a)] = find(b)

    for type_, a, b in alias_pairs:
        if (type_, a) in parent and (type_, b) in parent:
            union((type_, a), (type_, b))
    blocks: dict[tuple[str, str], list] = defaultdict(list)
    for k in keys:
        norm = name_key(k[1])
        # 글자 bigram을 하나라도 공유하는 쌍만 비교한다.
        for gram in {norm[i : i + 2] for i in range(len(norm) - 1)}:
            blocks[(k[0], gram)].append((k, norm))
    for (type_, _), members in blocks.items():
        for i, (a, na) in enumerate(members):
            for b, nb in members[i + 1 :]:
                if find(a) == find(b):
                    continue
                # 식별자(취약점 번호)와 지명은 한 글자만 달라도 다른 개체다.
                fuzzy = type_ not in ("VULN", "LOC") and min(len(na), len(nb)) >= 5
                if na == nb or (fuzzy and jamo_similarity(na, nb) >= ER_THRESHOLD):
                    union(a, b)
    groups = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)
    ids = {}
    for members in groups.values():
        best = max(members, key=lambda k: (surfaces[k], len(k[1]), k[1]))
        for k in members:
            ids[k] = f"{best[0]}:{name_key(best[1])}"
    return ids


def clear(conn: sqlite3.Connection) -> None:
    for table in ("l2_edges", "l2_mentions", "l2_entities"):
        conn.execute(f"DELETE FROM {table}")


def build(conn: sqlite3.Connection) -> dict:
    clear(conn)
    chunks = conn.execute("SELECT id, text FROM l1_chunks ORDER BY id").fetchall()
    ex = Extractor([c["text"] for c in chunks])
    found = [(c["id"], ex.mentions(c["text"]), ex.relations(c["text"])) for c in chunks]
    surfaces = Counter((m.type, m.surface) for _, ms, _ in found for m in ms)
    ids = resolve(surfaces, ex.alias_pairs)
    names: dict[str, tuple[int, str, str]] = {}
    for (type_, surface), eid in ids.items():
        names[eid] = max(names.get(eid, (0, "", "")), (surfaces[(type_, surface)], surface, type_))
    conn.executemany("INSERT INTO l2_entities VALUES (?,?,?)", [(e, t, s) for e, (_, s, t) in names.items()])
    for cid, ms, rels in found:
        conn.executemany(
            "INSERT INTO l2_mentions VALUES (?,?,?)", [(ids[(m.type, m.surface)], m.surface, cid) for m in ms]
        )
        for s, rel, d in rels:
            src, dst = ids[(s.type, s.surface)], ids[(d.type, d.surface)]
            if src != dst:
                conn.execute("INSERT OR IGNORE INTO l2_edges VALUES (?,?,?,?)", (src, rel, dst, cid))
    edges = conn.execute("SELECT COUNT(*) FROM l2_edges").fetchone()[0]
    return {"entities": len(names), "mentions": sum(surfaces.values()), "edges": edges}
