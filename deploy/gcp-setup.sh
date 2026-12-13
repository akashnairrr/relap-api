#!/usr/bin/env bash
# One-time Google Cloud setup for the live ReLap API on Cloud Run. Run it once in Cloud Shell:
#
#   bash deploy/gcp-setup.sh YOUR_PROJECT_ID
#
# Before running: create the project in the Google Cloud console and link a billing account to it.
# It asks for the Neon database address and keeps it in Secret Manager; nothing secret is printed.
# At the end it prints the three GitHub variables that .github/workflows/ci.yml needs to deploy.
# Safe to run again: steps that already exist are skipped.
set -euo pipefail

PROJECT_ID="${1:?Usage: bash deploy/gcp-setup.sh YOUR_PROJECT_ID}"
REGION="europe-west1"           # Belgium: a cheaper Cloud Run region, close to Spain
GITHUB_REPO="akashnairrr/relap-api"
AR_REPO="relap"
SECRET="relap-database-url"
RUN_SA="relap-api-run"
DEPLOY_SA="relap-deployer"
POOL="github"
PROVIDER="relap-api"

gcloud config set project "$PROJECT_ID" >/dev/null
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUN_SA_EMAIL="$RUN_SA@$PROJECT_ID.iam.gserviceaccount.com"
DEPLOY_SA_EMAIL="$DEPLOY_SA@$PROJECT_ID.iam.gserviceaccount.com"

echo "Turning on the services ReLap uses"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com \
  iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com

echo "Image registry: $AR_REPO in $REGION, keeping the 2 newest images"
gcloud artifacts repositories describe "$AR_REPO" --location="$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$AR_REPO" --repository-format=docker --location="$REGION" \
    --description="ReLap API images"
policy="$(mktemp)"
cat >"$policy" <<'JSON'
[
  {"name": "delete-old", "action": {"type": "Delete"}, "condition": {"tagState": "any", "olderThan": "1d"}},
  {"name": "keep-newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}}
]
JSON
gcloud artifacts repositories set-cleanup-policies "$AR_REPO" --location="$REGION" --policy="$policy" --no-dry-run >/dev/null
rm -f "$policy"

echo "Database address in Secret Manager ($SECRET)"
if ! gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
  echo "Paste the Neon address in ReLap's form: postgresql+asyncpg://USER:PASSWORD@HOST/DB?ssl=require"
  read -r -s -p "DATABASE_URL: " db_url
  echo
  case "$db_url" in postgresql+asyncpg://*) ;; *) echo "It must start with postgresql+asyncpg://" >&2; exit 1 ;; esac
  printf '%s' "$db_url" | gcloud secrets create "$SECRET" --replication-policy=automatic --data-file=-
  unset db_url
fi

echo "Service accounts: $RUN_SA runs the API, $DEPLOY_SA deploys it from GitHub"
gcloud iam service-accounts describe "$RUN_SA_EMAIL" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$RUN_SA" --display-name="ReLap API (runtime)"
gcloud iam service-accounts describe "$DEPLOY_SA_EMAIL" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$DEPLOY_SA" --display-name="ReLap API (GitHub deploys)"

gcloud secrets add-iam-policy-binding "$SECRET" --member="serviceAccount:$RUN_SA_EMAIL" \
  --role=roles/secretmanager.secretAccessor >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$DEPLOY_SA_EMAIL" \
  --role=roles/run.admin --condition=None >/dev/null
gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --location="$REGION" \
  --member="serviceAccount:$DEPLOY_SA_EMAIL" --role=roles/artifactregistry.writer >/dev/null
gcloud iam service-accounts add-iam-policy-binding "$RUN_SA_EMAIL" \
  --member="serviceAccount:$DEPLOY_SA_EMAIL" --role=roles/iam.serviceAccountUser >/dev/null

echo "GitHub sign-in without keys: only $GITHUB_REPO's main branch can deploy"
gcloud iam workload-identity-pools describe "$POOL" --location=global >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools create "$POOL" --location=global --display-name="GitHub Actions"
gcloud iam workload-identity-pools providers describe "$PROVIDER" --location=global \
  --workload-identity-pool="$POOL" >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" --location=global \
    --workload-identity-pool="$POOL" --display-name="relap-api main" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="assertion.repository == '$GITHUB_REPO' && assertion.ref == 'refs/heads/main'"
gcloud iam service-accounts add-iam-policy-binding "$DEPLOY_SA_EMAIL" --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository/$GITHUB_REPO" \
  >/dev/null

cat <<OUT

Done. Add these as repository variables in GitHub (relap-api > Settings > Secrets and variables > Actions > Variables):

  GCP_PROJECT_ID    $PROJECT_ID
  GCP_DEPLOY_SA     $DEPLOY_SA_EMAIL
  GCP_WIF_PROVIDER  projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER

The next push to main (or a re-run of the latest CI run on main) deploys the API.
OUT
