
import os
import re
import json
import pickle
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = r"Z:\5th Semester\Natural Language Processing\Lab\Next_Word_Prediction"

MODEL_DIR = os.path.join(BASE_DIR, "model")

app = FastAPI(
    title="Next Word Prediction API",
    description="Next Word Prediction using LSTM",
    version="1.0"
)

print("Loading trained model...")

MODEL_PATH = os.path.join(MODEL_DIR, "next_word_model.keras")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.pkl")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Trained model not found. Run train_model.py first.")

if not os.path.exists(TOKENIZER_PATH):
    raise FileNotFoundError("Tokenizer not found. Run train_model.py first.")

if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError("Configuration file not found.")

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

MAX_SEQUENCE_LENGTH = config["max_sequence_length"]

print("Model loaded successfully!")


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@app.get("/")
def home():

    return {
        "message": "Next Word Prediction API is running",
        "model": "LSTM"
    }


@app.post("/predict")
def predict_next_word(data: TextInput):

    text = data.text.lower()

    text = re.sub(r"[^a-zA-Z']+", " ", text)
    text = " ".join(text.split())

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid sentence."
        )

    sequence = tokenizer.texts_to_sequences([text])[0]

    if not sequence:
        raise HTTPException(
            status_code=400,
            detail="No valid words found in the input."
        )

    padded_sequence = pad_sequences(
        [sequence],
        maxlen=MAX_SEQUENCE_LENGTH - 1,
        padding="pre",
        truncating="pre"
    )

    predictions = model.predict(
        padded_sequence,
        verbose=0
    )[0]

    predictions[0] = 0

    top_indices = np.argsort(predictions)[-3:][::-1]

    results = []

    for index in top_indices:

        word = tokenizer.index_word.get(int(index))

        if word and word != "<OOV>":

            results.append({
                "word": word,
                "probability": round(
                    float(predictions[index]) * 100, 2
                )
            })

    if not results:

        raise HTTPException(
            status_code=500,
            detail="Unable to generate prediction."
        )

    return {
        "input_text": text,
        "predicted_next_word": results[0]["word"],
        "top_3_predictions": results
    }
