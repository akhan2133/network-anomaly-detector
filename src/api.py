from fastapi import FastAPI

app = FastAPI(title="Network Anomaly Agent")

@app.get("/health")
def health():
    return {"status": "ok"}