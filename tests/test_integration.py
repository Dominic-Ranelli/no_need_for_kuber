import os
import time
import httpx
import numpy as np
import pytest

BASE_URL = os.getenv("API_URL", "http://localhost:8080")

PAYLOAD = {
    "age": 34.0,
    "avg_glucose_level": 85.2,
    "bmi": 22.1,
    "gender": "Male",
    "work_type": "Private",
    "ever_married": "No",
    "residence_type": "Urban",
    "smoking_status": "never smoked",
}


def test_live_health_and_predict():
    with httpx.Client(base_url=BASE_URL) as client:
        health = client.get("/health")
        assert health.status_code == 200

        pred = client.post("/predict", json=PAYLOAD)
        assert pred.status_code == 200


def test_live_end_to_end_latency():
    times = []
    with httpx.Client(base_url=BASE_URL) as client:
        for _ in range(100):
            start = time.perf_counter()
            res = client.post("/predict", json=PAYLOAD)
            assert res.status_code == 200
            times.append((time.perf_counter() - start) * 1000)

    p50 = np.percentile(times, 50)
    p95 = np.percentile(times, 95)
    print(f"Live request p50 = {p50:.2f}ms | p95 = {p95:.2f}ms")
    assert p95 < 500
