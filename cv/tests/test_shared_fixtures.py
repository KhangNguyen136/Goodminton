"""The committed fixtures for packages/shared must match what Python computes now."""

import json

import pytest

import shared_fixtures

HINT = ("packages/shared/test/fixtures/python.json is out of date. If the court model or "
        "geometry changed on purpose, rerun `uv run python shared_fixtures.py` (in cv/) and "
        "update packages/shared/src (court.ts, geometry.ts) to match.")


def _same(a, b, path="") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), f"{path}: keys differ. {HINT}"
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"{path}: length differs. {HINT}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        # Fitted homographies (and what they project) come from cv2.findHomography, which
        # differs by ~2e-5 relative between OpenCV versions (5.0 on macOS, 5.1 elsewhere in
        # uv.lock). 1e-4, as on the TypeScript side; a real model change moves far more.
        fitted = path.startswith(".homographies") and (".H" in path or "probe_image" in path)
        rel, abs_ = (1e-4, 1e-8) if fitted else (1e-9, 1e-12)
        assert a == pytest.approx(b, rel=rel, abs=abs_), f"{path}: {a} != {b}. {HINT}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}. {HINT}"


def test_committed_fixtures_match_python():
    assert shared_fixtures.FIXTURE_PATH.exists(), HINT
    committed = json.loads(shared_fixtures.FIXTURE_PATH.read_text(encoding="utf-8"))
    _same(committed, shared_fixtures.build())
