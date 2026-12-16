import os
import requests

BASE_URL = os.getenv("API_URL", "http://127.0.0.1:9696")

sample_high = {
    "age": 42,
    "workclass": "Private",
    "fnlwgt": 159449,
    "education": "Bachelors",
    "education_num": 13,
    "marital_status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital_gain": 5178,
    "capital_loss": 0,
    "hours_per_week": 45,
    "native_country": "United-States",
}

sample_low = {
    "age": 22,
    "workclass": "Private",
    "fnlwgt": 201490,
    "education": "HS-grad",
    "education_num": 9,
    "marital_status": "Never-married",
    "occupation": "Handlers-cleaners",
    "relationship": "Own-child",
    "race": "White",
    "sex": "Male",
    "capital_gain": 0,
    "capital_loss": 0,
    "hours_per_week": 30,
    "native_country": "United-States",
}


def main() -> None:
    health_resp = requests.get(f"{BASE_URL}/health", timeout=5)
    print("Health:", health_resp.status_code, health_resp.json())
    assert health_resp.status_code == 200

    for label, payload in [("high_profile", sample_high), ("low_profile", sample_low)]:
        resp = requests.post(f"{BASE_URL}/predict", json=payload, timeout=5)
        print(f"{label}:", resp.status_code, resp.json())
        assert resp.status_code == 200


if __name__ == "__main__":
    main()
