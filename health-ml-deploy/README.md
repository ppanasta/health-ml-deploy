# health-ml-deploy

An end-to-end example of taking an ML model to production: a **breast cancer diagnostic-support classifier** that is trained by a pipeline with a quality gate, served by a **FastAPI** service in **Docker**, and deployed to **Azure Kubernetes Service** through **GitHub Actions**.

The model itself is deliberately simple. The point of the project is everything around it: reproducible training, versioned artifacts, validated inputs, safe rollouts, and no stored cloud secrets.

> Demo project on a public research dataset (Wisconsin Diagnostic Breast Cancer, bundled with scikit-learn). Not a medical device.

## Architecture

```mermaid
flowchart LR
    subgraph CI["GitHub Actions: every PR / push"]
        A[lint + tests] --> B[train<br/>quality gate]
        B --> C[docker build]
        C --> D[container<br/>smoke test]
    end
    subgraph CD["main only, env: production"]
        E[OIDC login<br/>to Azure] --> F[push image<br/>to ACR]
        F --> G[kubectl apply<br/>to AKS]
        G --> H{rollout OK?}
        H -- no --> I[auto rollback]
        H -- yes --> J[post-deploy<br/>smoke test]
    end
    D -- same image tarball --> E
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
| `infra/` | `bootstrap.sh` creates ACR + AKS + GitHub OIDC identity; `teardown.sh` deletes it all |
| `.github/workflows/ci-cd.yml` | CI on every PR, CD to AKS on `main` |

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
make install        # deps + dev tools
make test           # 24 tests
make train          # writes models/model.joblib + models/metadata.json
make serve          # API on http://localhost:8000 (docs at /docs)
make predict        # in another terminal: sends scripts/sample_request.json
```

With Docker: `make docker-run`, then `make predict`.

Example response:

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

## Deploy to Azure

1. `az login`, then `GITHUB_REPO=<you>/health-ml-deploy ./infra/bootstrap.sh` (~5 min).
2. Add the variables it prints to the `production` environment in GitHub (the script can do this for you with `gh`). Optionally add yourself as a required reviewer on that environment for a manual approval step.
3. Push to `main`. The pipeline tests, trains, builds, pushes to ACR and rolls out to AKS.
4. Try it: `kubectl port-forward -n ml-service svc/ml-service 8080:80`, then send `scripts/sample_request.json` to `localhost:8080/v1/predict`.
5. When done: `./infra/teardown.sh` (the cluster costs roughly €40/month if left running).

## Design decisions

**Training**
- **Quality gate in CI.** Training exits non-zero if test ROC-AUC < 0.95 or recall < 0.90, so a worse model can't reach production, and a failed run never writes an artifact.
- **Threshold tuned for recall, not 0.5.** Missing a malignant case costs far more than a false alarm. The threshold is the highest one that still reaches 97% recall on the validation set, and it is then checked on a separate test set the tuning never saw.
- **Lineage in `metadata.json`.** Model version, git SHA, data fingerprint, metrics, feature schema, training ranges and library versions travel with every model, and `/v1/model` exposes them.
- **Reproducible.** Fixed seeds, exact pins for the ML libraries (a joblib model must be loaded with the scikit-learn version that trained it), and a test that retrains and compares results.

**Serving**
- **Integrity check before loading.** Pickle/joblib files can run code when loaded, so the service refuses any artifact whose SHA-256 doesn't match the one recorded at training time.
- **Strict input validation.** Missing, unknown, non-finite or negative features return a 422 listing every problem, rather than a confusing model error.
- **Out-of-distribution flag.** Each prediction says if any input falls outside the range seen in training, a cheap first signal that the model is being used on data it wasn't built for.
- **Liveness vs readiness.** If the model fails to load, the pod stays alive (so logs are visible) but never becomes ready, so Kubernetes sends it no traffic.

**Deployment**
- **Build once, promote.** CI builds and smoke-tests one image, and the release job pushes that exact image instead of rebuilding.
- **Model baked into the image.** One immutable image tag = one code version + one model version, which makes rollbacks a single command.
- **Zero-downtime rollouts.** `maxUnavailable: 0` plus a readiness probe means old pods only go once new ones serve. A failed rollout is undone automatically.
- **No secrets in GitHub.** GitHub authenticates to Azure with OIDC federated credentials, and the identity can only push to this registry and read this cluster's credentials.
- **Hardened pods.** Non-root, read-only root filesystem, all Linux capabilities dropped, resource requests/limits, HPA on CPU, and a PodDisruptionBudget for node maintenance.

## What I'd add next

- **Monitoring:** Prometheus metrics (latency, request volume, prediction distribution) and a Grafana dashboard / Azure Monitor alerts.
- **Drift detection:** a scheduled job comparing live inputs and predictions against the training distribution, triggering retraining.
- **Model registry:** MLflow or Azure ML to store and promote models separately from images.
- **Progressive delivery:** canary or shadow deployments to compare a new model against the current one on live traffic.
- **Access control:** an ingress with TLS and authentication before exposing the API publicly.
