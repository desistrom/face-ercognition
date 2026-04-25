# Face Recognition Microservice

Python microservice that verifies whether two face photos belong to the same
person. Designed to integrate with a Laravel attendance system via HTTP.

---

## Model choice: Facenet512

| Model       | LFW Accuracy | Size   |
|-------------|-------------|--------|
| **Facenet512** | ~99.6 %  | ~90 MB |
| VGG-Face    | ~98.9 %     | ~550 MB|
| Facenet     | ~99.2 %     | ~90 MB |

Facenet512 was chosen because it offers the highest benchmark accuracy at a
fraction of VGG-Face's download size, which keeps the Docker image lean and
cold-start times short.

---

## Environment Variables

| Variable           | Default      | Description                                     |
|--------------------|--------------|-------------------------------------------------|
| `PORT`             | `5000`       | Port uvicorn listens on                         |
| `MODEL_NAME`       | `Facenet512` | DeepFace model (`VGG-Face`, `Facenet`, `Facenet512`) |
| `DETECTOR_BACKEND` | `opencv`     | Face detector (`opencv`, `retinaface`, `mtcnn`, `ssd`, `dlib`) |
| `LOG_LEVEL`        | `INFO`       | Python logging level                            |

> **Threshold note:** `confidence` is a raw similarity score in `[0.0, 1.0]`.
> The Laravel side decides whether `confidence >= 0.80` constitutes a match.
> This service always returns the raw value.

---

## Running Locally (without Docker)

**Prerequisites:** Python 3.11+

```bash
cd face_recognition_service

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run
PORT=5000 python -m app.main
```

The service is available at `http://localhost:5000`.

---

## Running with Docker

### Build and start

```bash
cd face_recognition_service

docker compose up --build
```

> The first build downloads the Facenet512 weights (~90 MB) and bakes them
> into the image. Subsequent starts are instantaneous.

### Stop

```bash
docker compose down
```

### Run in background

```bash
docker compose up -d --build
```

---

## API Reference

### `GET /health`

Liveness probe.

```
HTTP 200
{"status": "ok"}
```

### `POST /verify`

Verify two face photos.

**Request:** `multipart/form-data`

| Field             | Type | Required | Description                        |
|-------------------|------|----------|------------------------------------|
| `reference_photo` | file | yes      | Reference face image (JPEG / PNG)  |
| `check_in_photo`  | file | yes      | Check-in face image (JPEG / PNG)   |

**Responses:**

```
HTTP 200 — faces matched or compared successfully
{"match": true,  "confidence": 0.92}
{"match": false, "confidence": 0.61}

HTTP 400 — no face detected in one or both photos
{"match": false, "confidence": 0.0, "error": "No face detected in photo."}

HTTP 500 — unexpected internal error
{"error": "Internal server error."}
```

---

## curl Examples

### Health check

```bash
curl http://localhost:5000/health
```

### Verify two photos

```bash
curl -X POST http://localhost:5000/verify \
  -F "reference_photo=@/path/to/reference.jpg" \
  -F "check_in_photo=@/path/to/checkin.jpg"
```

### Verbose output (shows status code)

```bash
curl -s -o /dev/null -w "%{http_code}" -X POST http://localhost:5000/verify \
  -F "reference_photo=@reference.jpg" \
  -F "check_in_photo=@checkin.jpg"
```

### Pretty-print JSON response

```bash
curl -s -X POST http://localhost:5000/verify \
  -F "reference_photo=@reference.jpg" \
  -F "check_in_photo=@checkin.jpg" | python -m json.tool
```

---

## Project Structure

```
face_recognition_service/
├── app/
│   ├── main.py       # FastAPI app and route definitions
│   ├── verifier.py   # DeepFace verification logic and error handling
│   └── schemas.py    # Pydantic response models
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Integration Notes for Laravel

```php
// Laravel example (using Http facade)
$response = Http::timeout(10)->attach(
    'reference_photo', Storage::get($user->face_reference), 'reference.jpg'
)->attach(
    'check_in_photo', $checkInPhotoContents, 'checkin.jpg'
)->post(config('services.face_recognition.url') . '/verify');

$result = $response->json();

if ($response->status() === 200 && $result['confidence'] >= 0.80) {
    // Attendance confirmed
}
```

---

## Performance Notes

- DeepFace runs synchronously and is CPU-bound. The route handler delegates it
  to a thread pool via `asyncio.to_thread` so the event loop stays unblocked.
- One Uvicorn worker is intentional — the model lives in process memory.
  Scale by running multiple container replicas behind a load balancer.
- Typical inference time on a modern CPU: **1–3 s** per request.
- The `/tmp` directory is mounted as `tmpfs` (RAM) in Docker to avoid
  unnecessary disk I/O for the temporary upload files.
