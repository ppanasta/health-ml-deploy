#!/usr/bin/env bash
# Delete everything bootstrap.sh created so the demo stops costing money.
set -euo pipefail
RG="${RG:-rg-ml-demo}"
APP_NAME="${APP_NAME:-gh-ml-demo-deploy}"

az group delete -n "$RG" --yes --no-wait
APP_ID="$(az ad app list --display-name "$APP_NAME" --query '[0].appId' -o tsv)"
[[ -n "$APP_ID" ]] && az ad app delete --id "$APP_ID"
echo "Deletion of $RG started (runs in the background, ~5-10 minutes)."
