# health-ml-deploy

An end-to-end example of taking an ML model to production: a **breast cancer diagnostic-support classifier** that is trained by a pipeline with a quality gate, served by a **FastAPI** service in **Docker**, and deployed to **Kubernetes** through **GitHub Actions**.

The model itself is deliberately simple. The point of the project is everything around it: reproducible training, versioned artifacts, validated inputs, safe rollouts, and a pipeline that proves every change deploys and works on a real Kubernetes cluster.

> Demo project on a public research dataset (Wisconsin Diagnostic Breast Cancer, bundled with scikit-learn). Not a medical device.

## Architecture

```mermaid
flowchart LR
    subgraph CI["build: every PR / push"]
        A[lint + tests] --> B[train<br/>quality gate]
        B --> C[docker build]
        C --> D[container<br/>smoke test]
    end
    subgraph CD["deploy-k8s"]
        E[kind cluster] --> F[load image]
        F --> G[apply manifests]
        G --> H{rollout OK?}
        H -- no --> I[auto rollback]
        H -- yes --> J[smoke test<br/>via Service]
    end
    D -- same image tarball --> F
```

## What's in it

| Path | What it does |
|---|---|
| `src/ml_service/data.py` | Loads the data, validates schema/nulls/ranges, stratified train/val/test split, dataset fingerprint |
| `src/ml_service/train.py` | Compares two models with 5-fold CV, tunes the decision threshold for recall, evaluates on held-out test, **fails if the quality gate isn't met**, saves the model + `metadata.json` |
| `src/ml_service/model.py` | Loads the artifact (verifying its SHA-256 first), validates inputs, flags out-of-distribution inputs |
| `src/ml_service/api.py` | FastAPI: `/v1/predict`, `/v1/model`, `/health/live`, `/health/ready`, request IDs, JSON logs |
| `tests/` | Data, training, model and API tests (24 tests) |
| `Dockerfile` | Multi-stage, slim, non-root image with the model baked in |
| `k8s/` | Kustomize manifests: Deployment (probes, resource limits, hardened security context), Service, HPA, PodDisruptionBudget |
| `scripts/local_k8s.py` | One command to create a local cluster, build, deploy, check the rollout and smoke-test; the CI runs the same script |
| `.github/workflows/ci-cd.yml` | Lint, test, train, build and smoke-test the container, then deploy to a Kubernetes cluster and test it |

## Run the API locally

Windows (cmd):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements-dev.txt
pytest
set PYTHONPATH=src
python -m ml_service.train --output-dir models
set MODEL_DIR=models
uvicorn ml_service.api:app --app-dir src --port 8000
```

macOS / Linux: `make install test serve`.

Open http://localhost:8000/docs to try `/v1/predict`, or send `scripts/sample_request.json`. Example response:

```json
{
  "model_version": "1.0.12+3f9c2ab",
  "decision_threshold": 0.3286,
  "predictions": [
    {"probability_malignant": 1.0, "label": "malignant", "out_of_distribution": false, "ood_features": []},
    {"probability_malignant": 0.0744, "label": "benign",    "out_of_distribution": false, "ood_features": []}
  ]
}
```

## Run on Kubernetes (local, free)

Prerequisites: [Docker Desktop](https://www.docker.com/products/docker-desktop/) running, plus `kind` and `kubectl`. On Windows:

```cmd
winget install Kubernetes.kind
winget install Kubernetes.kubectl
```

Then, with the virtual environment active:

```cmd
python scripts/local_k8s.py up
```

This creates a kind cluster (first time only), installs metrics-server for the autoscaler, trains the model, builds the image, loads it into the cluster, applies `k8s/`, waits for the rollout (rolling back if it fails), and smoke-tests the API through the Kubernetes Service.

```cmd
python scripts/local_k8s.py status     :: pods, ReplicaSets, Service, HPA, PDB
python scripts/local_k8s.py predict    :: send the sample request through the Service
python scripts/local_k8s.py down       :: delete the cluster
```

Things worth trying for a demo:

- Run `up` again: Kubernetes does a rolling update to the new image tag with zero downtime (watch with `kubectl get pods -n ml-service -w`).
- `kubectl rollout undo deployment/ml-service -n ml-service` goes back to the previous model in seconds.
- `kubectl delete pod -n ml-service <pod>`: the Deployment replaces it, and the PodDisruptionBudget keeps one serving.

## Design decisions

**Training**
- **Quality gate in CI.** Training exits non-zero if test ROC-AUC < 0.95 or recall < 0.90, so a worse model can't be deployed, and a failed run never writes an artifact.
- **Threshold tuned for recall, not 0.5.** Missing a malignant case costs far more than a false alarm. The threshold is the highest one that still reaches 97% recall on the validation set, and it is then checked on a separate test set the tuning never saw.
- **Lineage in `metadata.json`.** Model version, git SHA, data fingerprint, metrics, feature schema, training ranges and library versions travel with every model, and `/v1/model` exposes them.
- **Reproducible.** Fixed seeds, exact pins for the ML libraries (a joblib model must be loaded with the scikit-learn version that trained it), and a test that retrains and compares results.

**Serving**
- **Integrity check before loading.** Pickle/joblib files can run code when loaded, so the service refuses any artifact whose SHA-256 doesn't match the one recorded at training time.
- **Strict input validation.** Missing, unknown, non-finite or negative features return a 422 listing every problem, rather than a confusing model error.
- **Out-of-distribution flag.** Each prediction says if any input falls outside the range seen in training, a cheap first signal that the model is being used on data it wasn't built for.
- **Liveness vs readiness.** If the model fails to load, the pod stays alive (so logs are visible) but never becomes ready, so Kubernetes sends it no traffic.

**Deployment**
- **Build once, deploy the same image.** CI builds and smoke-tests one image, and the Kubernetes job deploys that exact image instead of rebuilding.
- **Model baked into the image.** One immutable image tag = one code version + one model version, which makes rollbacks a single command.
- **Zero-downtime rollouts.** `maxUnavailable: 0` plus a readiness probe means old pods only go once new ones serve. A failed rollout is undone automatically.
- **Every change is deployed in CI.** The pipeline deploys to a real Kubernetes cluster and calls the API through the Service, so broken manifests or probes fail the build, not production.
- **Cloud-portable.** The manifests are plain Kubernetes: the same `k8s/` folder deploys to AKS, EKS or GKE once the image is pushed to that cloud's registry.
- **Hardened pods.** Non-root, read-only root filesystem, all Linux capabilities dropped, resource requests/limits, HPA on CPU, and a PodDisruptionBudget for node maintenance.

## What I'd add next

- **Managed cluster:** push the image to a cloud registry and deploy the same manifests to AKS/EKS/GKE, with OIDC login from GitHub Actions (no stored secrets).
- **Monitoring:** Prometheus metrics (latency, request volume, prediction distribution) and a Grafana dashboard with alerts.
- **Drift detection:** a scheduled job comparing live inputs and predictions against the training distribution, triggering retraining.
- **Model registry:** MLflow to store and promote models separately from images.
- **Progressive delivery:** canary or shadow deployments to compare a new model against the current one on live traffic.
- **Access control:** an ingress with TLS and authentication before exposing the API publicly.
