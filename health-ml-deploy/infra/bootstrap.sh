#!/usr/bin/env bash
# One-time Azure setup: resource group, container registry, AKS cluster, and a
# GitHub OIDC identity so the pipeline can deploy without stored secrets.
#
# Usage:
#   az login
#   GITHUB_REPO=<owner>/<repo> ./infra/bootstrap.sh
#
# Cost: one Standard_B2s node + Basic ACR, roughly €40/month if left running.
# Tear down after the demo with ./infra/teardown.sh
set -euo pipefail

: "${GITHUB_REPO:?Set GITHUB_REPO=<owner>/<repo>}"
LOCATION="${LOCATION:-westeurope}"
RG="${RG:-rg-ml-demo}"
AKS="${AKS:-aks-ml-demo}"
ACR="${ACR:-acrmldemo$(openssl rand -hex 3)}"   # must be globally unique, lowercase alphanumeric
APP_NAME="${APP_NAME:-gh-ml-demo-deploy}"

SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
TENANT_ID="$(az account show --query tenantId -o tsv)"

echo "==> Resource group $RG ($LOCATION)"
az group create -n "$RG" -l "$LOCATION" -o none

echo "==> Container registry $ACR"
az acr create -g "$RG" -n "$ACR" --sku Basic -o none
ACR_ID="$(az acr show -n "$ACR" --query id -o tsv)"

echo "==> AKS cluster $AKS (takes ~5 minutes)"
az aks create -g "$RG" -n "$AKS" \
  --node-count 1 --node-vm-size Standard_B2s \
  --attach-acr "$ACR" \
  --enable-managed-identity --generate-ssh-keys \
  --tier free -o none
AKS_ID="$(az aks show -g "$RG" -n "$AKS" --query id -o tsv)"

echo "==> Entra ID app + federated credential for GitHub Actions"
APP_ID="$(az ad app create --display-name "$APP_NAME" --query appId -o tsv)"
az ad sp create --id "$APP_ID" -o none 2>/dev/null || true
az ad app federated-credential create --id "$APP_ID" --parameters "{
  \"name\": \"github-production\",
  \"issuer\": \"https://token.actions.githubusercontent.com\",
  \"subject\": \"repo:${GITHUB_REPO}:environment:production\",
  \"audiences\": [\"api://AzureADTokenExchange\"]
}" -o none

echo "==> Least-privilege role assignments"
# Push images to this registry only, and fetch credentials for this cluster only.
az role assignment create --assignee "$APP_ID" --role AcrPush --scope "$ACR_ID" -o none
az role assignment create --assignee "$APP_ID" \
  --role "Azure Kubernetes Service Cluster User Role" --scope "$AKS_ID" -o none

cat <<EOF

Done. Add these as GitHub *variables* on the 'production' environment
(Settings > Environments > production > Environment variables):

  AZURE_CLIENT_ID=$APP_ID
  AZURE_TENANT_ID=$TENANT_ID
  AZURE_SUBSCRIPTION_ID=$SUBSCRIPTION_ID
  ACR_NAME=$ACR
  AKS_RESOURCE_GROUP=$RG
  AKS_CLUSTER_NAME=$AKS
EOF

if command -v gh >/dev/null 2>&1; then
  read -r -p "Set them now with the gh CLI? [y/N] " ok
  if [[ "$ok" =~ ^[Yy]$ ]]; then
    gh api -X PUT "repos/$GITHUB_REPO/environments/production" >/dev/null
    for kv in "AZURE_CLIENT_ID=$APP_ID" "AZURE_TENANT_ID=$TENANT_ID" \
              "AZURE_SUBSCRIPTION_ID=$SUBSCRIPTION_ID" "ACR_NAME=$ACR" \
              "AKS_RESOURCE_GROUP=$RG" "AKS_CLUSTER_NAME=$AKS"; do
      gh variable set "${kv%%=*}" --env production --repo "$GITHUB_REPO" --body "${kv#*=}"
    done
    echo "GitHub variables set."
  fi
fi
