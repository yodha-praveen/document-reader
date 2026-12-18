from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app
from src.postprocess import clean_fields


def test_clean_fields_regex_and_filtering():
    raw = ["BEERAKA YODHA PRAVEEN", "Email: user@example.com | +91 9876543210 | CGPA: 8.50/10 (2023 - 2027)"]
    neural = {"SKILL": ["Python", "xy", "the", "FastAPI"], "DEGREE": ["BEERAKA YODHA PRAVEEN"]}
    out = clean_fields(raw, neural)
    assert out["EMAIL"] == ["user@example.com"]
    assert out["PHONE"] == ["+91 9876543210"]
    assert out["GPA"] == ["8.50/10"]
    assert out["DATE"] == ["2023 - 2027"]
    assert out["NAME"] == ["BEERAKA YODHA PRAVEEN"]
    assert out["SKILL"] == ["Python", "FastAPI"]
    assert "DEGREE" not in out


def test_api_endpoints():
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Document Reader" in r_home.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        img_path = sorted(Path("data/resumes_scan").glob("*.png"))[0]
        with open(img_path, "rb") as f:
            r_ok = client.post(
                "/analyze",
                files={"file": (img_path.name, f, "image/png")},
                data={"job_description": "seeking ml engineer with python fastapi"},
            )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["mode"] == "image_ocr"
        assert "NAME" in body["fields"]
        assert 0 <= body["match_score_pct"] <= 100

        r_bad = client.post(
            "/analyze",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r_bad.status_code == 400