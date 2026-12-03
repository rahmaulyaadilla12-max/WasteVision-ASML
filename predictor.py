import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

ART = Path(__file__).resolve().parent / "artifacts"

with open(ART / "metadata.json") as f:
    META = json.load(f)

CLASSES = META["classes"]
DEVICE = torch.device("cpu")

prep = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=META["normalization_mean"],
        std=META["normalization_std"]
    )
])

@st.cache_resource(max_entries=1)
def load_cnn(pct):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASSES)
    )
    model.load_state_dict(
        torch.load(
            ART / f"model_cnn_{pct}.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )
    return model.to(DEVICE).eval()

@st.cache_resource
def load_encoder():
    model = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vits14",
        trust_repo=True
    )
    return model.to(DEVICE).eval()

@st.cache_resource(max_entries=4)
def load_classifiers(pct):
    sota = joblib.load(
        ART / f"model_sota_{pct}.joblib"
    )
    fusion = joblib.load(
        ART / f"model_fusi_adaptif_{pct}.joblib"
    )
    return sota, fusion

def predict_all(image, pct):
    image = image.convert("RGB")
    cnn = load_cnn(pct)
    encoder = load_encoder()
    sota, fusion = load_classifiers(pct)

    x = prep(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        prob_cnn = torch.softmax(
            cnn(x), dim=1
        ).cpu().numpy()[0]

        z_rgb = encoder(x).cpu().numpy()

        prob_sota = sota.predict_proba(z_rgb)[0]

        alpha = float(fusion["alpha_rgb"])
        z_fusion = alpha * normalize(z_rgb)

        if alpha < 1.0:
            gray = image.convert("L").convert("RGB")
            x_gray = prep(gray).unsqueeze(0).to(DEVICE)
            z_gray = encoder(x_gray).cpu().numpy()
            z_fusion += (1-alpha) * normalize(z_gray)

        clf = fusion["classifier"]
        prob_fusion = clf.predict_proba(z_fusion)[0]

    results = []

    for name, prob, classes in [
        ("Baseline CNN", prob_cnn, range(len(CLASSES))),
        ("SOTA DINOv2", prob_sota, sota.classes_),
        ("Adaptive Fusion", prob_fusion, clf.classes_)
    ]:
        idx = int(np.argmax(prob))
        results.append({
            "Model": name,
            "Prediksi": CLASSES[int(classes[idx])],
            "Confidence (%)": float(prob[idx] * 100)
        })

    return pd.DataFrame(results), alpha
