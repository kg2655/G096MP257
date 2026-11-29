from fastapi.testclient import TestClient
from app.main import app
import app.main as main_module

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status" : "ok"}

def test_valid_prediction(monkeypatch):
    class MockModel:
        def predict(self, dataframe):
            assert len(dataframe) == 1
            assert list(dataframe.columns) == main_module.FEATURE_COLUMNS
            return [125000.0]

    monkeypatch.setattr(main_module, "model", MockModel())
    payload = {
        "flats_occupied" : 100,
        "temp_c" : 35.0,
        "garden_area_m2" : 500.0,
        "tank_level_morning_pct" : 70.0,
        "leak_complaints" : 2,
        "supply_hours" : 8.0,
        "supply_source" : "municipal",
        "tower" : "Tower A"
    }

    response = client.post("/predict", json = payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == 125000.0

def test_temperature_validation():
    payload = {
        "flats_occupied" : 100,
        "temp_c" : 80.0,
        "garden_area_m2" : 500.0,
        "tank_level_morning_pct" : 70.0,
        "leak_complaints" : 2,
        "supply_hours" : 8.0,
        "supply_source" : "municipal",
        "tower" : "Tower A"
    }
    response = client.post("/predict", json = payload)
    assert response.status_code == 422

def test_negative_garden_area():
    payload = {
        "flats_occupied" : 100,
        "temp_c" : 35.0,
        "garden_area_m2" : -50.0,
        "tank_level_morning_pct" : 70.0,
        "leak_complaints" : 2,
        "supply_hours" : 8.0,
        "supply_source" : "municipal",
        "tower" : "Tower A"
    }
    response = client.post("/predict", json = payload)
    assert response.status_code == 422