from fastapi import FastAPI
from pydantic import BaseModel

from predict import predict_one

app = FastAPI(title="Sleep Quality Predictor")


# input fields, defaults show up as the example in /docs
class Person(BaseModel):
    Gender: str = "Male"
    Age: int = 30
    Occupation: str = "Doctor"
    Sleep_Duration: float = 6.5
    Physical_Activity_Level: int = 40
    Stress_Level: int = 7
    BMI_Category: str = "Normal"
    Blood_Pressure: str = "125/80"
    Heart_Rate: int = 72
    Daily_Steps: int = 6000
    Sleep_Disorder: str = "None"


# underscores back to spaces to match the column names
@app.post("/predict")
def predict(person: Person):
    data = {k.replace("_", " "): v for k, v in person.model_dump().items()}
    return {"sleep_quality": predict_one(data)}
