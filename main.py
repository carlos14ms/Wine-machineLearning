from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import pickle
import numpy as np
import pandas as pd
from model import WineFeatures, PredictionResponse

# Inicializar FastAPI
app = FastAPI(
    title="Wine Quality Predictor",
    description="API para predecir la calidad del vino tinto",
    version="1.0.0"
)

# Configurar templates y archivos estáticos
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Cargar modelo y scaler
try:
    with open('wine_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    print("Modelo y scaler cargados exitosamente!")
except FileNotFoundError:
    print("ERROR: Primero ejecuta train_model.py para entrenar el modelo")
    model = None
    scaler = None

# Página principal
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Endpoint para predicción via formulario
@app.post("/predict", response_class=HTMLResponse)
async def predict_form(
    request: Request,
    fixed_acidity: float = Form(...),
    volatile_acidity: float = Form(...),
    citric_acid: float = Form(...),
    residual_sugar: float = Form(...),
    chlorides: float = Form(...),
    free_sulfur_dioxide: float = Form(...),
    total_sulfur_dioxide: float = Form(...),
    density: float = Form(...),
    pH: float = Form(...),
    sulphates: float = Form(...),
    alcohol: float = Form(...)
):
    if model is None or scaler is None:
        return templates.TemplateResponse("results.html", {
            "request": request,
            "prediction": "Error",
            "message": "Modelo no cargado. Ejecuta train_model.py primero."
        })
    
    # Preparar datos para predicción
    features = np.array([[
        fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
        chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
        pH, sulphates, alcohol
    ]])
    
    # Escalar características
    features_scaled = scaler.transform(features)
    
    # Realizar predicción
    prediction = model.predict(features_scaled)[0]
    
    # Interpretar resultado
    if prediction >= 7:
        quality_msg = "Excelente calidad"
    elif prediction >= 5:
        quality_msg = "Buena calidad"
    else:
        quality_msg = "Calidad regular"
    
    return templates.TemplateResponse("results.html", {
        "request": request,
        "prediction": round(prediction, 2),
        "message": quality_msg,
        "features": {
            "fixed_acidity": fixed_acidity,
            "volatile_acidity": volatile_acidity,
            "alcohol": alcohol
        }
    })

# Endpoint API para programación
@app.post("/api/predict", response_model=PredictionResponse)
async def predict_api(wine: WineFeatures):
    if model is None or scaler is None:
        return PredictionResponse(
            prediction=-1,
            features=wine.dict(),
            message="Modelo no disponible"
        )
    
    # Convertir a array
    features = np.array([[
        wine.fixed_acidity, wine.volatile_acidity, wine.citric_acid,
        wine.residual_sugar, wine.chlorides, wine.free_sulfur_dioxide,
        wine.total_sulfur_dioxide, wine.density, wine.pH,
        wine.sulphates, wine.alcohol
    ]])
    
    # Escalar y predecir
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    
    return PredictionResponse(
        prediction=round(prediction, 2),
        features=wine.dict(),
        message=f"Calidad predicha: {round(prediction, 2)}"
    )

# Health check
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)