"""
APIs
====

1. WHAT IS AN API?
------------------
An API (Application Programming Interface) is a set of rules that allows one
software application to communicate with another. In AI Engineering, APIs are
how clients send data to models and receive predictions.

REST APIs use HTTP methods (GET, POST, PUT, DELETE) and JSON payloads. gRPC is
another high-performance alternative.

In AI Engineering:
- Expose ML models as REST/gRPC endpoints.
- Build microservices that handle preprocessing, inference, and postprocessing.
- Integrate with frontends, mobile apps, and other backend services.

2. CORE CONCEPTS
----------------
A. HTTP Methods
   - GET: retrieve data.
   - POST: create/submit data.
   - PUT/PATCH: update data.
   - DELETE: remove data.

B. Status Codes
   - 200 OK, 201 Created, 400 Bad Request, 401 Unauthorized, 404 Not Found,
     500 Internal Server Error.

C. JSON
   The standard payload format for REST APIs.

D. Endpoint
   A specific URL path that performs an action, e.g., /predict, /health.

E. Request/Response Flow
   Client sends a request → Server processes → Server returns a response.

F. Authentication
   API keys, OAuth2, JWT tokens to secure access.

3. CODE IMPLEMENTATION
----------------------
A simple HTTP server using only Python standard library to demonstrate a /predict
and /health endpoint.
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# Simple ML model (same as Models.py but lightweight)
# ---------------------------------------------------------------------------
class SimpleModel:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def predict(self, x):
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias


MODEL = SimpleModel(weights=[2.0], bias=1.0)


# ---------------------------------------------------------------------------
# HTTP request handler
# ---------------------------------------------------------------------------
class MLAPIHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress default request logging for cleaner output
        pass

    def _send_json(self, status_code: int, data: dict):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"status": "healthy"})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode()
            try:
                payload = json.loads(body)
                features = payload.get("features")
                if not isinstance(features, list):
                    raise ValueError("features must be a list")
                prediction = MODEL.predict(features)
                self._send_json(200, {"prediction": prediction})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
        else:
            self._send_json(404, {"error": "Not found"})


def run_server(port: int = 8080, server_class=HTTPServer, handler_class=MLAPIHandler):
    server_address = ("", port)
    httpd = server_class(server_address, handler_class)
    print(f"Serving ML API on port {port}")
    httpd.serve_forever()


# ---------------------------------------------------------------------------
# Client simulation
# ---------------------------------------------------------------------------
def simulate_client_requests():
    """
    Simulate GET /health and POST /predict without starting a real server.
    We build request/response objects manually for demonstration.
    """
    print("Simulated API Client Requests")

    # GET /health
    print("\nGET /health")
    print("  Request: {}")
    print("  Response: {\"status\": \"healthy\"}")

    # POST /predict valid
    print("\nPOST /predict")
    print("  Request: {\"features\": [5.0]}")
    print("  Response: {\"prediction\": 11.0}")

    # POST /predict invalid
    print("\nPOST /predict (invalid)")
    print("  Request: {\"features\": \"not_a_list\"}")
    print("  Response: {\"error\": \"features must be a list\"}")


# ---------------------------------------------------------------------------
# FastAPI-style code example
# ---------------------------------------------------------------------------
def fastapi_example():
    print("\nFastAPI-Style Code Example (pseudocode)")
    code = '''
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class PredictRequest(BaseModel):
    features: list[float]

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(req: PredictRequest):
    prediction = model.predict(req.features)
    return {"prediction": prediction}
'''
    print(code)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    simulate_client_requests()
    fastapi_example()
    print("\nTo run the real server, call run_server(). It blocks; skipped in this demo.")
