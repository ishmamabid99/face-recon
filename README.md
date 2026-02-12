# Face Verification API

A production-ready, CPU-optimized facial recognition API built with FastAPI, InsightFace, and ONNX Runtime. Designed for horizontal scaling in Kubernetes environments.

## Features

- 🚀 **CPU-Optimized**: Uses ONNX Runtime CPU execution provider with thread limiting
- 🔒 **Production-Ready**: Includes health checks, structured logging, and error handling
- ☸️ **Kubernetes-Native**: Comes with deploymen, service, and HPA manifests
- 📊 **Observable**: Structured JSON logging with request tracking
- ⚡ **Performant**: Singleton model loading, connection pooling, and Gunicorn workers

## Quick Start

### Prerequisites

- Python 3.11+
- Docker (for containerized deployment)
- Kubernetes cluster (for K8s deployment)

### Local Development

1. **Clone and setup environment:**

```bash
cd face-verification-api
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Run the API:**

```bash
# Development mode
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production mode (with Gunicorn)
gunicorn app.main:app -c gunicorn_conf.py
```

3. **Access the API:**
   - API docs: http://localhost:8000/docs
  - Swagger alias: http://localhost:8000/swagger
   - Health check: http://localhost:8000/api/v1/health

OpenAPI schema:
- http://localhost:8000/openapi.json

### Docker Deployment

```bash
# Build the image
docker build -t face-verification-api:latest .

# Run the container
docker run -d \
  --name face-api \
  -p 8000:8000 \
  -e GUNICORN_WORKERS=2 \
  -e LOG_LEVEL=INFO \
  face-verification-api:latest
```

### Kubernetes Deployment

```bash
# Apply all manifests
kubectl apply -f k8s/

# Or individually
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml

### Model cache (InsightFace)

InsightFace downloads and caches its models under a local cache directory (by default `~/.insightface`).

- **Docker Compose** persists the cache via a named volume mounted at `/home/appuser/.insightface`.
- **Kubernetes** mounts the cache directory at `/home/appuser/.insightface`.
  - The default manifest uses `emptyDir`, which is fast but **not persistent across pod restarts**.
  - For persistence, apply the PVC in `k8s/pvc.yaml` and use `k8s/deployment-with-pvc-cache.yaml`.
    - If you need **replicas > 1** with a single shared cache, your cluster typically needs a **RWX** StorageClass.
    - With common **RWO** storage, use a single replica or switch to a StatefulSet with per-pod PVCs.

# Check deployment status
kubectl get pods -l app=face-verification-api
kubectl get hpa face-verification-api-hpa
```

### DigitalOcean (DOKS) notes: internal microservice access

If this API is a **cluster-internal microservice** (only other services in the same Kubernetes cluster need to call it), you typically do **not** need an Ingress or a public IP.

- Keep the Service as `ClusterIP` (default in `k8s/service.yaml`).
- Other workloads call it via Kubernetes DNS:

  - Same namespace: `http://face-verification-api/api/v1/health`
  - Cross-namespace: `http://face-verification-api.<namespace>.svc.cluster.local/api/v1/verify`

To further restrict which pods can reach it, apply the provided NetworkPolicy:

```bash
kubectl apply -f k8s/networkpolicy.yaml
```

If you actually need **external** access (north-south traffic), use an Ingress controller whose Service is `type: LoadBalancer` on DOKS. Be aware this generally provisions a **public** DigitalOcean Load Balancer; if you need private-only access from outside the cluster, you’ll usually solve that via VPN/bastion/private networking rather than exposing the service publicly.

### Exposing publicly on DOKS (recommended: LoadBalancer)

If you need to access this API from an external network, the simplest and most common approach on DOKS is a **Service of type `LoadBalancer`**.

- Apply the public service manifest (instead of `k8s/service.yaml`):

```bash
kubectl apply -f k8s/service-loadbalancer.yaml
```

- Wait for the external IP:

```bash
kubectl get svc face-verification-api -w
```

- Then test:

```bash
curl -i http://<EXTERNAL-IP>/api/v1/health
```

`NodePort` can also expose a service, but it’s usually a worse fit in cloud clusters: you must open firewall rules to node IPs, node IPs can change, and you’re effectively bypassing a managed load balancer.

### Ingress (domain access)

An example host-based Ingress is provided in `k8s/ingress.yaml`.

For **kind** local testing, you also need an Ingress controller (recommended: `ingress-nginx`):

```bash
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml
kubectl -n ingress-nginx wait --for=condition=Available deploy/ingress-nginx-controller --timeout=120s

kubectl apply -f k8s/ingress.yaml
```

Then either:

- Port-forward the controller for local access:

```bash
kubectl -n ingress-nginx port-forward svc/ingress-nginx-controller 8080:80
```

and add a local hosts entry (edit the host in `k8s/ingress.yaml` to match):

```text
127.0.0.1 face-verification.local
```

Now you can hit: `http://face-verification.local:8080/api/v1/health`

## API Usage

### Verify Two Faces

```bash
curl -X POST "http://localhost:8000/api/v1/verify" \
  -H "Content-Type: multipart/form-data" \
  -F "base_image=@photo1.jpg" \
  -F "check_image=@photo2.jpg"
```

**Response:**

```json
{
  "match": true,
  "similarity_score": 0.67,
  "distance": 0.33,
  "threshold": 0.45,
  "embedding_dimension": 512,
  "face_detected_base": true,
  "face_detected_check": true,
  "processing_time_ms": 82.5,
  "model": "buffalo_l",
  "provider": "onnxruntime-cpu",
  "version": "1.0.0"
}
```

### Health Check

```bash
curl http://localhost:8000/api/v1/health
```

**Response:**

```json
{
  "status": "ok",
  "model_loaded": true
}
```

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OMP_NUM_THREADS` | `1` | OpenMP threads (keep at 1 for CPU optimization) |
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `GUNICORN_WORKERS` | `(CPU * 2) + 1` | Number of Gunicorn workers |
| `SIMILARITY_THRESHOLD` | `0.45` | Default similarity threshold for matching |

## Project Structure

```
face-verification-api/
├── app/
│   ├── main.py              # FastAPI application
│   ├── api/
│   │   └── routes.py        # API endpoints
│   ├── core/
│   │   ├── config.py        # Configuration management
│   │   ├── logging.py       # Structured logging
│   │   └── model_loader.py  # Singleton model loader
│   ├── services/
│   │   ├── face_service.py  # Face extraction
│   │   ├── similarity.py    # Embedding comparison
│   │   └── image_utils.py   # Image processing
│   ├── schemas/
│   │   └── response.py      # Pydantic schemas
│   └── dependencies.py      # FastAPI dependencies
├── tests/                   # Unit tests
├── benchmark/               # Load testing scripts
├── scripts/                 # Utility scripts
├── k8s/                     # Kubernetes manifests
├── Dockerfile
├── gunicorn_conf.py
└── requirements.txt
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov-report=html

# Run specific test file
pytest tests/test_verification.py -v
```

## CI/CD (GitHub Actions + Helm)

A GitHub Actions workflow is included at `.github/workflows/deploy.yaml`:

- Pushes to branch `stage` deploy to namespace `staging`
- Pushing a tag like `v1.2.3` deploys to namespace `prod`

Required GitHub configuration (DigitalOcean Kubernetes):

- Secret: `DIGITALOCEAN_ACCESS_TOKEN`
- Variable: `DO_CLUSTER_NAME` (your DOKS cluster name)

Optional (only if your GHCR image package is private):

- `GHCR_PULL_USERNAME`
- `GHCR_PULL_TOKEN`

The workflow builds and pushes an image to GHCR as `ghcr.io/<org-or-user>/face-verification-api:<sha-or-tag>`, runs a Kind Helm smoke test, and then deploys to DOKS via `doctl` + `helm upgrade --install` using:

- Staging values: `charts/face-verification-api/values-staging.yaml`
- Prod values: `charts/face-verification-api/values-prod.yaml`

## Benchmarking

### Using Locust

```bash
cd benchmark
locust -f locustfile.py --host=http://localhost:8000

# Headless mode
locust -f locustfile.py --host=http://localhost:8000 --headless -u 10 -r 2 -t 60s
```

### Using Async Script

```bash
python benchmark/benchmark_async.py --url http://localhost:8000 -c 10 -n 100
```

## Threshold Calibration

To find the optimal threshold for your use case:

```bash
# With real image pairs
python scripts/calibrate_threshold.py \
  --api-url http://localhost:8000 \
  --genuine-dir ./genuine_pairs \
  --impostor-dir ./impostor_pairs \
  --output calibration_distribution.json

# With simulated data (for testing)
python scripts/calibrate_threshold.py --simulate --output calibration_distribution.json
```

## Error Handling

The API returns structured error responses:

```json
{
  "error_code": "NO_FACE_DETECTED",
  "message": "No face detected in the image"
}
```

**Error Codes:**
- `INVALID_IMAGE` - Image cannot be decoded
- `NO_FACE_DETECTED` - No face found in image
- `MULTIPLE_FACES_DETECTED` - More than one face in image
- `INVALID_FILE_TYPE` - Unsupported image format
- `FILE_TOO_LARGE` - Image exceeds 10MB limit
- `INTERNAL_ERROR` - Unexpected server error

## Performance Optimization

1. **Model Loading**: Model is loaded once at startup and shared across workers
2. **Thread Limiting**: OMP_NUM_THREADS=1 prevents thread contention
3. **Image Resizing**: Images are auto-resized to max 640px
4. **Worker Configuration**: Gunicorn workers are pre-forked with model preloading

## Security Considerations

- Non-root user in Docker container
- Input validation for all uploads
- File size limits (10MB max)
- CORS configured (adjust for production)
- No sensitive data in logs

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request
