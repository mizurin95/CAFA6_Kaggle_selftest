"""Ontology parsed from go-basic.obo; Propagation follows is_a and part_of only."""
from __future__ import annotations

from pathlib import Path

ASPECTS = ("MF", "BP", "CC")  # the one definition; fixed order
ASPECT_ROOTS = {"BP": "GO:0008150", "CC": "GO:0005575", "MF": "GO:0003674"}
PROPAGATION_RELATIONS = frozenset({"is_a", "part_of"})
_NAMESPACE_TO_ASPECT = {
    "biological_process": "BP",
    "cellular_component": "CC",
    "molecular_function": "MF",
}


class GoGraph:
    """Valid (non-obsolete) GO terms, their Aspect and propagation parents."""

    def __init__(self, parents: dict[str, frozenset[str]], aspects: dict[str, str]):
        self._parents = parents
        self._aspects = aspects
        self._ancestors: dict[str, frozenset[str]] = {}
        self.roots = dict(ASPECT_ROOTS)

    @classmethod
    def from_obo(cls, path: str | Path) -> "GoGraph":
        parents: dict[str, set[str]] = {}
        aspects: dict[str, str] = {}
        in_term = False
        cur: dict | None = None

        def flush():
            if cur and cur["id"] and not cur["obsolete"] and cur["ns"] in _NAMESPACE_TO_ASPECT:
                parents[cur["id"]] = cur["parents"]
                aspects[cur["id"]] = _NAMESPACE_TO_ASPECT[cur["ns"]]

        with open(path) as fh:
            for raw in fh:
                line = raw.strip()
                if line.startswith("["):
                    flush()
                    in_term = line == "[Term]"
                    cur = {"id": None, "ns": None, "obsolete": False, "parents": set()} if in_term else None
                elif cur is not None and line:
                    key, _, val = line.partition(": ")
                    if key == "id":
                        cur["id"] = val
                    elif key == "namespace":
                        cur["ns"] = val
                    elif key == "is_obsolete":
                        cur["obsolete"] = val == "true"
                    elif key == "is_a":
                        cur["parents"].add(val.split()[0])
                    elif key == "relationship":
                        rel, target = val.split()[:2]
                        if rel in PROPAGATION_RELATIONS:
                            cur["parents"].add(target)
            flush()
        valid = set(aspects)
        return cls({t: frozenset(p & valid) for t, p in parents.items()}, aspects)

    def __contains__(self, term: str) -> bool:
        return term in self._aspects

    def __len__(self) -> int:
        return len(self._aspects)

    @property
    def terms(self) -> frozenset[str]:
        return frozenset(self._aspects)

    def aspect(self, term: str) -> str:
        """Aspect ('BP', 'CC' or 'MF') of a valid term; KeyError otherwise."""
        return self._aspects[term]

    def parents(self, term: str) -> frozenset[str]:
        """Direct propagation parents (is_a / part_of) of a valid term; KeyError otherwise."""
        return self._parents[term]

    def ancestors(self, term: str) -> frozenset[str]:
        """All proper ancestors reachable via is_a / part_of (excludes the term)."""
        if term not in self._parents:
            raise KeyError(term)
        cached = self._ancestors.get(term)
        if cached is not None:
            return cached
        result: set[str] = set()
        stack = list(self._parents[term])
        while stack:
            t = stack.pop()
            if t in result:
                continue
            result.add(t)
            hit = self._ancestors.get(t)
            if hit is not None:
                result |= hit
            else:
                stack.extend(self._parents[t])
        out = frozenset(result)
        self._ancestors[term] = out
        return out
