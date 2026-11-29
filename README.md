# SCSE3040 MLOps Mini Project — MP257

## Project Overview

| Field | Details |
|---|---|
| Group | G096 |
| Problem | MP257 — Housing Society Water Demand (Surat) |
| Batch | 61 |
| Faculty | Gaurav Tripathi |

This project builds an end-to-end MLOps pipeline to predict a housing society's daily water consumption in litres. It is a regression task evaluated using Mean Absolute Error (MAE).

The project includes data validation, model training, experiment tracking, model monitoring, automated API testing, containerization, and Kubernetes deployment.

## Team

| Enrollment number | Member |
|---|---|
| S24CSEU2020 | Rahul Rautela |
| S24CSEU2595 | Kannu Goyal |
| S24CSEU0780 | Garvit Maheshwari |

## Data

| File | Rows | Dates | Purpose |
|---|---:|---|---|
| `data/raw/train.csv` | 1,000 | Jan–Jun 2026 | Training data; includes `litres_per_day` target |
| `data/raw/later.csv` | 300 | Jul–Aug 2026 | Monitoring and retraining data; includes target |
| `data/raw/holdout_features.csv` | 250 | Sep 2026 | Final prediction inputs; target is not provided |

The DVC metadata for `train.csv` and `later.csv` is versioned in Git. The CSV files are excluded from Git. No shared DVC storage remote is configured, so each group member must obtain the supplied dataset files separately.

## Technology Stack

- **Python** — Core programming language
- **FastAPI** — REST API for model predictions
- **Scikit-learn** — Machine learning model and preprocessing pipeline
- **Docker** — Application containerization
- **Kubernetes** — Container orchestration and deployment
- **GitHub Actions** — Automated CI pipeline
- **Docker Hub** — Container image registry
- **Pytest** — Automated API testing
- **MLflow** — Experiment tracking and model registry
- **DVC** — Dataset version control

## Local Setup

Use Windows PowerShell from the repository root.

Create a virtual environment:

```powershell
python -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Data and Modeling Pipeline

After placing all three supplied CSV files in `data/raw/`, run:

```powershell
.\.venv\Scripts\python.exe src\water_demand\data_checks.py
.\.venv\Scripts\python.exe src\water_demand\modeling.py
.\.venv\Scripts\python.exe src\water_demand\monitoring.py
```

The first command validates and cleans the training data. The second compares model candidates, logs results to MLflow, registers the best model, and assigns the `champion` alias. The third performs monitoring and retraining evaluation and generates holdout predictions.

**Note:** The repository contains previously generated MLflow results and a populated `mlflow.db`. Rerunning modeling and monitoring commands can create new model versions and update recorded results.

## FastAPI Application

The project exposes a REST API that loads the champion model and provides water-demand predictions.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API health |
| POST | `/predict` | Generates a water-demand prediction |
| GET | `/docs` | Opens interactive Swagger API documentation |

### Run the API Locally

From the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open:

- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### Prediction Request

Example JSON request:

```json
{
  "flats_occupied": 100,
  "temp_c": 35,
  "garden_area_m2": 500,
  "tank_level_morning_pct": 70,
  "leak_complaints": 2,
  "supply_hours": 8,
  "supply_source": "municipal",
  "tower": "Tower A"
}
```

The API validates incoming input and returns the predicted daily water demand.

Example response:

```json
{
  "prediction": 30743.61
}
```

The prediction value is illustrative and depends on the model version being used.

## Automated Testing

The API includes automated tests covering:

- Health endpoint response
- Successful prediction request
- Rejection of invalid temperature values
- Rejection of negative garden area values

Run the tests:

```powershell
python -m pytest -v
```

## Docker Deployment

The API is containerized using the root-level `Dockerfile`.

### Build the Docker Image

```powershell
docker build -t mp257-api:1.0 .
```

### Run the Container

```powershell
docker run -d -p 8000:8000 --name mp257-container mp257-api:1.0
```

### Verify the Container

```powershell
docker ps
```

Open http://localhost:8000/docs to access the API.

To stop the container:

```powershell
docker stop mp257-container
```

## Docker Hub

The application image is published to Docker Hub:

`avimem/mp257-api:latest`

The GitHub Actions workflow builds and publishes two image tags on pushes:

- `latest`
- The corresponding Git commit SHA

## Kubernetes Deployment

The application is deployed on a local Kubernetes cluster using Docker Desktop Kubernetes.

The deployment configuration is maintained in:

- `k8s/deployment.yaml`
- `k8s/service.yaml`

### Apply Kubernetes Manifests

```powershell
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

### Verify Deployment

```powershell
kubectl get deployments
kubectl get pods
kubectl get services
```

The deployment is configured with four replicas and includes:

- Readiness probes using `/health`
- Liveness probes using `/health`
- CPU and memory resource requests and limits

### Access the Kubernetes Service

Forward the Kubernetes service to local port 8080:

```powershell
kubectl port-forward service/mp257-api-service 8080:80
```

Access the application:

- API documentation: http://localhost:8080/docs
- Health check: http://localhost:8080/health

Kubernetes deployment is performed manually by applying the manifests. GitHub Actions does not automatically deploy to Kubernetes.

## Continuous Integration with GitHub Actions

The CI workflow is located at:

`.github/workflows/ci.yml`

It runs on pushes to `main` and `feature/api-deployment`, and pull requests targeting `main`.

The workflow performs the following tasks:

1. Checks out the repository.
2. Sets up Python 3.13.
3. Installs project dependencies.
4. Runs automated tests using Pytest.
5. Configures Docker Buildx.
6. Authenticates with Docker Hub on push events.
7. Builds and publishes the Docker image to Docker Hub.

### Required GitHub Repository Secrets

The following repository secrets are configured under GitHub repository settings:

| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub account username |
| `DOCKERHUB_TOKEN` | Docker Hub access token |

The Docker Hub token must never be committed to the repository.

## Monitoring and Logging

The API uses application logging to record important events, including successful model loading and incoming HTTP requests.

Kubernetes monitoring includes:

- Pod status and restart counts
- Deployment availability
- Readiness and liveness probe results
- Application logs through `kubectl logs`

Useful commands:

```powershell
kubectl get pods
kubectl get deployments
kubectl logs deployment/mp257-api --all-pods=true
kubectl describe deployment mp257-api
```

CPU and memory usage through `kubectl top` requires a functioning Kubernetes Metrics Server.

## Project Responsibilities

The API and deployment work includes:

- Developing the FastAPI prediction service
- Implementing request validation and error handling
- Writing automated API tests
- Creating the Docker image
- Publishing the image to Docker Hub
- Configuring Kubernetes deployment and service manifests
- Configuring readiness and liveness probes
- Implementing GitHub Actions CI and Docker image publishing
- Documenting deployment and verification procedures

## Repository Structure

```text
G096MP257/
│
├── app/
│   └── main.py
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── models/
│   └── model.joblib
│
├── src/
│   └── water_demand/
│
├── tests/
│   └── test_api.py
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── params.yaml
├── README.md
└── .gitignore
```

Some generated files, datasets, and MLflow artifacts may not be included in this simplified structure.