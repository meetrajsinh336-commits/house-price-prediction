"""End-to-end API smoke tests."""
import json
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8000"

def test(path, method="GET", data=None):
    url = f"{BASE}{path}"
    body = json.dumps(data).encode() if data else None
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())

def run_tests():
    # Test 1: Health
    status, data = test("/health")
    print(f"[1] GET /health -> {status}")
    assert status == 200, f"Health check failed: {data}"
    assert data["status"] == "healthy"
    print(f"    Status: {data['status']}, Model loaded: {data['model_loaded']}")

    # Test 2: Root
    status, data = test("/")
    print(f"\n[2] GET / -> {status}")
    assert status == 200
    print(f"    {data}")

    # Test 3: Predict with minimal fields
    pred = {"LotArea": 8450, "OverallQual": 7, "YearBuilt": 2003, "GrLivArea": 1710}
    status, data = test("/predict", "POST", pred)
    print(f"\n[3] POST /predict (minimal) -> {status}")
    assert status == 200, f"Prediction failed: {data}"
    assert "predicted_price" in data
    price = data["predicted_price"]
    assert 50000 < price < 500000, f"Price ${price} out of expected range"
    print(f"    Price: ${price:,.2f}")

    # Test 4: Batch predict
    batch = {"houses": [pred, {**pred, "LotArea": 5000}]}
    status, data = test("/predict/batch", "POST", batch)
    print(f"\n[4] POST /predict/batch -> {status}")
    assert status == 200
    assert data["count"] == 2
    print(f"    Count: {data['count']}")
    print(f"    Prices: ${data['predictions'][0]:,.2f}, ${data['predictions'][1]:,.2f}")

    # Test 5: Full feature payload
    full = {
        **pred,
        "1stFlrSF": 856, "2ndFlrSF": 854, "TotalBsmtSF": 856,
        "GarageArea": 548, "FullBath": 2, "HalfBath": 1,
        "BedroomAbvGr": 3, "TotRmsAbvGrd": 8, "Fireplaces": 1,
        "GarageCars": 2, "KitchenQual": "TA", "ExterQual": "TA",
        "BsmtQual": "TA", "HeatingQC": "TA", "GarageFinish": "RFn",
        "CentralAir": "Y", "Neighborhood": "NAmes", "MSZoning": "RL",
    }
    status, data = test("/predict", "POST", full)
    print(f"\n[5] POST /predict (full features) -> {status}")
    assert status == 200
    print(f"    Price: ${data['predicted_price']:,.2f}")

    # Test 6: Input validation (missing required field)
    status, data = test("/predict", "POST", {"LotArea": 100})
    print(f"\n[6] POST /predict (bad input) -> {status}")
    assert status == 422, f"Expected 422, got {status}"

    # Test 7: Invalid value
    status, data = test("/predict", "POST", {**pred, "OverallQual": 99})
    print(f"\n[7] POST /predict (invalid OverallQual=99) -> {status}")
    assert status == 422

    print("\n=== ALL 7 TESTS PASSED ===")

if __name__ == "__main__":
    run_tests()
