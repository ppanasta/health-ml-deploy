"""Deploy the model service to a local Kubernetes cluster (kind) and test it.

Works the same on Windows (cmd/PowerShell), macOS and Linux, and is also what
the CI pipeline runs. Needs Docker Desktop, kind and kubectl on PATH.

  python scripts/local_k8s.py up        train, build, deploy, smoke test
  python scripts/local_k8s.py status    pods, service, autoscaler
  python scripts/local_k8s.py predict   send scripts/sample_request.json
  python scripts/local_k8s.py down      delete the cluster

CI uses:  up --image ml-service:<sha> --no-build   (image already built and loaded)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = os.getenv("KIND_CLUSTER", "ml-demo")
NAMESPACE = "ml-service"
DEPLOYMENT = "ml-service"
LOCAL_PORT = 8080
METRICS_SERVER = (
    "https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml"
)


def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def run(*cmd: str, input: str | None = None, check: bool = True, capture: bool = False):
    return subprocess.run(
        cmd, cwd=ROOT, input=input, text=True, check=check, capture_output=capture
    )


def require(*tools: str) -> None:
    missing = [t for t in tools if shutil.which(t) is None]
    if missing:
        sys.exit(f"Missing tools on PATH: {', '.join(missing)} (see README: Run on Kubernetes)")


def ensure_cluster() -> None:
    clusters = run("kind", "get", "clusters", capture=True).stdout.split()
    if CLUSTER in clusters:
        print(f"cluster '{CLUSTER}' already exists")
    else:
        step(f"Creating kind cluster '{CLUSTER}' (first time takes 1-2 minutes)")
        run("kind", "create", "cluster", "--name", CLUSTER, "--wait", "120s")
    run("kubectl", "config", "use-context", f"kind-{CLUSTER}")


def ensure_metrics_server() -> None:
    """The autoscaler needs CPU metrics; kind doesn't ship metrics-server."""
    found = run(
        "kubectl",
        "get",
        "deployment",
        "metrics-server",
        "-n",
        "kube-system",
        check=False,
        capture=True,
    )
    if found.returncode == 0:
        return
    step("Installing metrics-server (for the HorizontalPodAutoscaler)")
    run("kubectl", "apply", "-f", METRICS_SERVER)
    # kind's kubelets use self-signed certs
    patch = '[{"op":"add","path":"/spec/template/spec/containers/0/args/-",'
    patch += '"value":"--kubelet-insecure-tls"}]'
    run(
        "kubectl",
        "patch",
        "deployment",
        "metrics-server",
        "-n",
        "kube-system",
        "--type=json",
        "-p",
        patch,
    )


def train_and_build(image: str) -> None:
    step("Training model (quality gate applies)")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run(
        [sys.executable, "-m", "ml_service.train", "--output-dir", "models"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    step(f"Building image {image}")
    run("docker", "build", "-t", image, ".")


def load_image(image: str) -> None:
    step(f"Loading {image} into the cluster")
    run("kind", "load", "docker-image", image, "--name", CLUSTER)


def deploy(image: str) -> None:
    step("Applying Kubernetes manifests")
    manifests = run("kubectl", "kustomize", "k8s", capture=True).stdout
    manifests = manifests.replace("image: ml-service:latest", f"image: {image}")
    if f"image: {image}" not in manifests:
        sys.exit("could not set the image in the rendered manifests")
    run("kubectl", "apply", "-f", "-", input=manifests)

    step("Waiting for the rollout")
    ok = run(
        "kubectl",
        "rollout",
        "status",
        f"deployment/{DEPLOYMENT}",
        "-n",
        NAMESPACE,
        "--timeout=180s",
        check=False,
    )
    if ok.returncode != 0:
        print("Rollout failed. Recent pod state:", flush=True)
        run("kubectl", "get", "pods", "-n", NAMESPACE, "-o", "wide", check=False)
        run("kubectl", "describe", "pods", "-n", NAMESPACE, "-l", "app=ml-service", check=False)
        history = run(
            "kubectl",
            "rollout",
            "history",
            f"deployment/{DEPLOYMENT}",
            "-n",
            NAMESPACE,
            check=False,
            capture=True,
        ).stdout
        revisions = [ln for ln in history.splitlines() if ln[:1].isdigit()]
        if len(revisions) > 1:  # there is a previous version to go back to
            step("Rolling back to the previous version")
            run("kubectl", "rollout", "undo", f"deployment/{DEPLOYMENT}", "-n", NAMESPACE)
        sys.exit(1)


def _request(path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{LOCAL_PORT}{path}",
        data=data,
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


class PortForward:
    def __enter__(self):
        self.proc = subprocess.Popen(
            ["kubectl", "port-forward", "-n", NAMESPACE, f"svc/{DEPLOYMENT}", f"{LOCAL_PORT}:80"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            try:
                _request("/health/live")
                return self
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(1)
        self.proc.terminate()
        sys.exit("port-forward did not come up")

    def __exit__(self, *exc):
        self.proc.terminate()


def smoke_test() -> None:
    step("Smoke test through the Kubernetes service")
    sample = json.loads((ROOT / "scripts" / "sample_request.json").read_text())
    with PortForward():
        ready = _request("/health/ready")
        print("ready:", ready)
        result = _request("/v1/predict", sample)
    labels = [p["label"] for p in result["predictions"]]
    print("model", result["model_version"], "->", labels)
    if labels != ["malignant", "benign"]:
        sys.exit(f"unexpected predictions: {labels}")
    print("\nSmoke test passed.")


def cmd_up(args) -> None:
    require("docker", "kind", "kubectl")
    image = args.image or f"ml-service:local-{datetime.now():%Y%m%d%H%M%S}"
    ensure_cluster()
    ensure_metrics_server()
    if not args.no_build:
        train_and_build(image)
    load_image(image)
    deploy(image)
    smoke_test()
    print(
        f"\nTry it yourself:\n  kubectl port-forward -n {NAMESPACE} svc/{DEPLOYMENT} "
        f"{LOCAL_PORT}:80\n  then open http://localhost:{LOCAL_PORT}/docs"
    )


def cmd_status(_args) -> None:
    require("kubectl")
    for what in ("deployment,rs,pods -o wide", "svc,hpa,pdb"):
        run("kubectl", "get", *what.split(), "-n", NAMESPACE, check=False)


def cmd_predict(_args) -> None:
    require("kubectl")
    sample = json.loads((ROOT / "scripts" / "sample_request.json").read_text())
    with PortForward():
        print(json.dumps(_request("/v1/predict", sample), indent=2))


def cmd_down(_args) -> None:
    require("kind")
    run("kind", "delete", "cluster", "--name", CLUSTER)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="train, build, deploy and smoke test")
    up.add_argument("--image", help="image tag to deploy (default: new local tag)")
    up.add_argument("--no-build", action="store_true", help="skip training and docker build")
    up.set_defaults(func=cmd_up)
    sub.add_parser("status").set_defaults(func=cmd_status)
    sub.add_parser("predict").set_defaults(func=cmd_predict)
    sub.add_parser("down").set_defaults(func=cmd_down)
    args = p.parse_args()
    try:
        args.func(args)
    except subprocess.CalledProcessError as e:
        sys.exit(f"command failed ({e.returncode}): {' '.join(map(str, e.cmd))}")


if __name__ == "__main__":
    main()
