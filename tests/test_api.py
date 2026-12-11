import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest
from fastapi.testclient import TestClient

from app import app
from preprocess import preprocess


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # context manager runs the lifespan (loads the model)
        yield c


def test_preprocess_removes_noise_keeps_negation():
    out = preprocess("@united I didn't get my bag!!! https://t.co/x #awful 123")
    assert "united" not in out and "http" not in out and "123" not in out
    assert "not" in out and "awful" in out


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.mark.parametrize("text,label", [
    ("Thank you so much, amazing crew and a great flight!", "positive"),
    ("Worst airline ever. Lost my bag and the staff were rude.", "negative"),
])
def test_predict_single(client, text, label):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    assert r.json()["sentiment"] == label


def test_predict_batch(client):
    r = client.post("/predict", json={"texts": ["great service", "terrible delay"]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2


@pytest.mark.parametrize("body", [
    {}, {"text": ""}, {"text": 5}, {"texts": []}, {"texts": [""]},
    {"text": "a", "texts": ["b"]}, {"text": "x" * 1001},
])
def test_bad_input(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_non_json(client):
    assert client.post("/predict", content="hi").status_code == 422


def test_docs_and_ui(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/").status_code == 200
