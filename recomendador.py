import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
print("David Barrera NC = 1388")
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 8: Agrupación de restaurantes por tickets y afluencia
datos_restaurantes = {
    "Local_ID": [f"RES-{i:03d}" for i in range(1, 13)],
    "Ticket_Promedio": [8, 10, 9, 11, 65, 75, 70, 80, 25, 28, 24, 30],
    "Comensales_Dia": [250, 280, 260, 290, 40, 35, 45, 30, 110, 120, 105, 115],
    "Especialidad": [
        "Comida Rápida", "Tacos", "Cafetería", "Comida Rápida",
        "Alta Cocina", "Cortes Finos", "Mariscos", "Alta Cocina",
        "Italiana", "Mexicana", "Sushi", "Italiana"
    ]
}

df = pd.DataFrame(datos_restaurantes)
df.to_csv("datos/restaurantes.csv", index=False)
print("--- DATOS ORIGINALES DE RESTAURANTES ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Ticket_Promedio", "Comensales_Dia"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de restaurantes
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada restaurante a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- RESTAURANTES AGRUPADOS POR EL MODELO ---")
print(df[["Local_ID", "Ticket_Promedio", "Comensales_Dia", "Especialidad", "Segmento"]])

# Diccionario de recomendaciones estratégicas según el perfil de cada clúster
# Nota: Con random_state=42 sobre estos datos:
# Grupo 0 -> Ticket bajo (~$9.5), Alta afluencia (~270 comensales)
# Grupo 1 -> Ticket alto (~$72.5), Baja afluencia (~37.5 comensales)
# Grupo 2 -> Ticket medio (~$26.75), Afluencia media (~112.5 comensales)
catalogo_estrategias = {
    0: "Optimización de flujo rápido, combos económicos y programas de lealtad por volumen",
    1: "Experiencias gastronómicas exclusivas, maridajes premium y atención personalizada",
    2: "Menús ejecutivos, promociones en horas valle y reservas grupales"
}

# Mapeamos la estrategia según el segmento asignado
df["Estrategia_Recomendada"] = df["Segmento"].map(catalogo_estrategias)

print("\n--- SISTEMA DE RECOMENDACIÓN ESTRATÉGICA ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Local {fila['Local_ID']} ({fila['Especialidad']} - Grupo {fila['Segmento']}) -> {fila['Estrategia_Recomendada']}")

# Visualización de los clústeres
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Comensales_Dia",
    y="Ticket_Promedio",
    hue="Segmento",
    palette="viridis",
    s=150
)

# Etiquetamos cada punto con su Local_ID para facilitar la lectura
for _, fila in df.iterrows():
    plt.text(
        fila["Comensales_Dia"] + 4,
        fila["Ticket_Promedio"],
        fila["Local_ID"],
        fontsize=9,
        alpha=0.8
    )

plt.title("Segmentación de Restaurantes por Ticket Promedio y Afluencia NC = 1388", fontsize=14)
plt.xlabel("Afluencia Diaria (Comensales por día)", fontsize=11)
plt.ylabel("Ticket Promedio ($ USD)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("David Barrera NC = 1388")
