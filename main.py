from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="GeoDEM Interpolation API",
    description="Backend API untuk GeoDEM Interpolation Lab",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "app": "GeoDEM Interpolation API",
        "status": "running",
        "message": "Backend is online"
    }


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.get("/methods")
def get_methods():
    return {
        "methods": [
            "IDW",
            "RBF Multiquadric",
            "RBF Thin Plate",
            "Ordinary Kriging",
            "Linear",
            "Cubic"
        ]
    }


@app.get("/demo-statistics")
def demo_statistics():
    return {
        "case_study": "Mount Tambora",
        "method": "RBF Multiquadric",
        "statistics": {
            "min_elevation": 1320,
            "max_elevation": 2635,
            "mean_elevation": 1982,
            "rmse": 12.45,
            "mae": 8.71,
            "bias": -1.22
        }
    }