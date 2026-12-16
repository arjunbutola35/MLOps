# End-to-End MLOps & Kubernetes Delivery Pipeline (`iris-api`)

> **Production-Minded Machine Learning Deployment & Cloud-Native Operations Lab**  
> Built by **Arjun Singh** — Cloud Infrastructure, DevOps & MLOps Operations Engineer (~9 Years in IT Infrastructure, Linux, AWS & 24×7 Production Operations)

---

## 🎯 Project Overview (Why This Exists)
Training a machine learning model in a notebook is only the first step—getting it safely into production, versioning its data, automating deployments, securing credentials, and monitoring live health are the real engineering challenges.

This repository demonstrates an **end-to-end MLOps and DevOps delivery workflow** that takes a Python `scikit-learn` classification service from raw data and experiment tracking all the way to automated **Kubernetes** deployment, **GitOps** synchronization, **External Secrets** management, and **Prometheus/Grafana** observability.

---

## 🏗️ End-to-End Architecture & Workflow

```text
[Dataset (iris.csv)] ──► DVC + AWS S3 Remote (IAM Role Auth)
         │
         ▼
[Model Training (train.py)] ──► MLflow (Experiment Tracking & Model Registry)
         │
         ▼
[FastAPI Inference App] ──► pytest + Docker Build ──► GitHub Actions CI ──► GHCR
                                                                              │
         ┌────────────────────────────────────────────────────────────────────┘
         ▼
[GitOps Repo / Helm Chart] ──► Argo CD Sync ──► Kubernetes Cluster (Minikube)
                                                      │
                       ┌──────────────────────────────┼──────────────────────────────┐
                       ▼                              ▼                              ▼
         [External Secrets Operator]      [FastAPI Pods / Service]       [Prometheus & Grafana]
         (Secure Credential Sync)         (Live /predict & /health)      (/metrics & Dashboards)
```

---

## 🛠️ Key Capabilities Demonstrated

| Domain | Tools & Implementation | Operational Value |
| :--- | :--- | :--- |
| **Data & Model Versioning** | **DVC**, **AWS S3**, **IAM Roles**, **MLflow** | Tracks datasets in S3 without bloating Git; logs training metrics and registers versioned `iris-classifier` artifacts in MLflow. |
| **Inference Microservice** | **Python**, **FastAPI**, **Uvicorn**, **scikit-learn**, **joblib** | Exposes clean REST endpoints (`/predict`, `/health`, `/metrics`) with lightweight, reproducible model loading. |
| **Automated CI Pipeline** | **GitHub Actions**, **pytest**, **Docker**, **GHCR** | Automatically runs unit tests and builds/pushes versioned container images on every code change. |
| **Kubernetes & GitOps** | **Kubernetes (Minikube)**, **Helm**, **Argo CD** | Packages Kubernetes manifests cleanly via Helm (`helm/iris-api`) and enforces declarative, self-healing deployments with Argo CD. |
| **Secrets Management** | **External Secrets Operator (ESO)**, **SecretStore**, **RBAC** | Eliminates hardcoded secrets in Git by dynamically syncing credentials into Kubernetes namespaces (`iris-demo`) via least-privilege `ServiceAccount` roles. |
| **Observability & SRE** | **Prometheus**, **Grafana**, `kubectl`, `curl` | Instruments API latency, request counts, and pod health metrics for real-time monitoring and incident troubleshooting. |
| **Infrastructure & Config** | **Terraform**, **Ansible**, **Linux**, **AWS (EC2, S3, IAM)** | Applies Infrastructure-as-Code and automated server configuration practices alongside cloud-native container workflows. |

---

## 📂 Repository Structure

```text
MLOps/
├── .github/workflows/       # GitHub Actions CI pipeline (pytest, Docker build & GHCR push)
├── app/                     # FastAPI inference service, Prometheus instrumentation & tests
├── data/                    # DVC-tracked dataset pointers (backed by AWS S3 remote)
├── helm/iris-api/           # Helm chart & values.yaml for Kubernetes deployment
├── k8s/                     # Kubernetes manifests, namespaces & External Secrets configs
├── train.py                 # Model training script with MLflow experiment logging
├── Dockerfile               # Container image definition for the FastAPI service
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## 🚀 Quick Verification & Operational Workflow

1. **Train & Log Model Runs:**
   ```bash
   python train.py
   ```
   *Logs parameters, accuracy metrics, and registered model artifacts to MLflow while syncing dataset versions to AWS S3 via `dvc push`.*

2. **Run Local API & Automated Tests:**
   ```bash
   pytest
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

3. **Verify Live Kubernetes Deployment & Observability:**
   ```bash
   kubectl get pods,svc,externalsecret -n iris-demo
   curl -s http://<service-endpoint>/health
   curl -s http://<service-endpoint>/metrics
   ```

---

## 👨‍💻 About the Author
**Arjun Singh** — *Cloud Infrastructure, DevOps & MLOps Operations Engineer*  
* **Background:** ~9 years of hands-on experience in 24×7 Production Operations, Linux/Unix Administration (2,000+ servers), AWS Cloud Infrastructure, Monitoring, and SLA-driven Incident Management.
* **Contact:** Arjunbutola35@gmail.com | [GitHub](https://github.com/arjunbutola35/MLOps)