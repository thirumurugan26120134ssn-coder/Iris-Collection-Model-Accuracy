from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("model.pkl")

class FlowerData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"message": "ML Cloud API is running"}

@app.post("/predict")
def predict(data: FlowerData):

    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    result = model.predict(features)[0]

    names = ["Setosa", "Versicolor", "Virginica"]

    return {
        "predicted_flower": names[int(result)]
    }
