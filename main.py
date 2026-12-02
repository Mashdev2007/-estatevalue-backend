
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Initialize FastAPI
app = FastAPI(
    title="US Real Estate Valuation API",
    description="Property price prediction using a trained Random Forest model",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = joblib.load(
    "saved_models/random_forest_model.pkl"
)


# Define property input fields
class PropertyInput(BaseModel):

    living_area_sqft: float = Field(gt=0)
    lot_size_sqft: float = Field(gt=0)
    bedrooms: int = Field(ge=0)
    bathrooms: float = Field(ge=0)
    year_built: int
    garage_spaces: int = Field(ge=0)

    latitude: float
    longitude: float

    sale_year: int
    sale_month: int = Field(ge=1, le=12)

    property_type: str
    state: str
    county: str
    condition: str


# Home route
@app.get("/")
def home():
    return {
        "message": "US Real Estate Valuation API is running!"
    }


# Prediction route
@app.post("/predict")
def predict_price(property: PropertyInput):

    # Convert input into DataFrame
    input_data = pd.DataFrame([property.model_dump()])

    # Predict property price
    prediction = model.predict(input_data)[0]

    return {
        "predicted_price_usd": round(float(prediction), 2),
        "currency": "USD",
        "model": "Random Forest",
        "data_notice": "Synthetic demonstration dataset; not a verified real-world valuation."
    }
