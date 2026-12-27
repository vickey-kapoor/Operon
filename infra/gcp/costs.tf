# The daily record of the billed cost (KAN-545, .github/workflows/cloud-costs.yml): an identity of its own that can
# only read the billing export. The dataset `billing_export` is made by hand first (the export needs it, see README.md).

resource "google_service_account" "cost_reader" {
  account_id   = "operon-cost-reader"
  display_name = "Operon billed-cost reader (GitHub Actions)"

  depends_on = [google_project_service.apis]
}

# Only jobs written in cloud-costs.yml on main may act as it.
resource "google_service_account_iam_member" "cost_reader_wif" {
  service_account_id = google_service_account.cost_reader.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.workflow_ref/vickey-kapoor/Operon/.github/workflows/cloud-costs.yml@refs/heads/main"
}

# Read the export's tables, and nothing else's.
resource "google_bigquery_dataset_iam_member" "cost_reader_data" {
  dataset_id = "billing_export"
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.cost_reader.email}"
}

# Run the query itself.
resource "google_project_iam_member" "cost_reader_jobs" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.cost_reader.email}"
}

output "cost_reader_email" {
  description = "Repo variable GCP_COST_SERVICE_ACCOUNT."
  value       = google_service_account.cost_reader.email
}
