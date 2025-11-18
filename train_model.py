import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import pickle
import warnings
warnings.filterwarnings('ignore')

def entrenar_modelo():
    # Cargar datos
    print("Cargando dataset Wine Quality Red...")
    
    # Si tienes el archivo localmente
    # df = pd.read_csv('winequality-red.csv', sep=';')
    
    # Descargar datos desde URL
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    df = pd.read_csv(url, sep=';')
    
    print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    
    # Exploración básica
    print("\nPrimeras 5 filas:")
    print(df.head())
    
    print("\nInformación del dataset:")
    print(df.info())
    
    # Preparar datos
    X = df.drop('quality', axis=1)
    y = df['quality']
    
    # Escalar características
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # Entrenar modelo
    print("\nEntrenando modelo...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluar modelo
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nResultados del modelo:")
    print(f"Error Cuadrático Medio (MSE): {mse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    # Guardar modelo y scaler
    with open('wine_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("\nModelo y scaler guardados exitosamente!")
    
    # Mostrar importancia de características
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nImportancia de características:")
    print(feature_importance)
    
    return model, scaler, feature_importance

if __name__ == "__main__":
    entrenar_modelo()