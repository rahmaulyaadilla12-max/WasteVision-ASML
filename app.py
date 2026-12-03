import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image, ImageOps

st.set_page_config(
    page_title="WasteVision Analytics",
    page_icon="♻️",
    layout="wide"
)

ART = Path(__file__).resolve().parent / "artifacts"

@st.cache_data
def read_csv(name):
    return pd.read_csv(ART / name)

with open(ART / "metadata.json") as f:
    meta = json.load(f)

df = read_csv("evaluasi_komprehensif.csv")

names = {
    "CNN": "Baseline CNN",
    "DINOv2_LR": "SOTA DINOv2",
    "DINOv2_Fusi_Adaptif": "Adaptive Fusion"
}

df = df[df["model"].isin(names)].copy()
df["Model"] = df["model"].map(names)

colors = {
    "Baseline CNN": "#94A3B8",
    "SOTA DINOv2": "#38BDF8",
    "Adaptive Fusion": "#84CC16"
}

st.sidebar.title("♻️ WasteVision")
st.sidebar.caption("ASML Research Dashboard")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Dataset Explorer",
        "Methodology",
        "Model Performance",
        "Computational Efficiency",
        "Explainable AI",
        "Live Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.caption(
    "CNN · DINOv2 · Adaptive Fusion"
)

def chart(metric, title, kind="line"):
    plot = px.line if kind == "line" else px.bar
    kwargs = (
        {"markers": True}
        if kind == "line"
        else {"barmode": "group"}
    )

    fig = plot(
        df.sort_values("label_pct"),
        x="label_pct",
        y=metric,
        color="Model",
        color_discrete_map=colors,
        title=title,
        **kwargs
    )

    fig.update_layout(
        xaxis_title="Proporsi label latih (%)",
        legend_title="Model"
    )

    fig.update_xaxes(
        tickvals=[10, 25, 50, 100]
    )

    st.plotly_chart(fig, use_container_width=True)

if menu == "Overview":

    st.title("WasteVision Analytics")
    st.subheader("Intelligent Waste Classification")
    st.write(
        "Perbandingan CNN ResNet-18, DINOv2 "
        "dan Adaptive RGB-Grayscale Fusion."
    )

    a, b, c, d = st.columns(4)

    a.metric("Total Images", meta["n_dataset"])
    b.metric("Waste Classes", len(meta["classes"]))
    c.metric("Main Models", 3)
    d.metric(
        "Best Accuracy",
        f"{df['accuracy'].max():.2%}"
    )

    chart("macro_f1", "Label Efficiency — Macro-F1")

    st.subheader("Research Objective")
    st.write(
        "Menganalisis performa klasifikasi sampah "
        "pada kondisi keterbatasan label latih "
        "serta mengevaluasi kontribusi fusi "
        "adaptif RGB dan grayscale."
    )

elif menu == "Dataset Explorer":

    st.title("Dataset Explorer")

    a, b, c = st.columns(3)

    a.metric("Total", meta["n_dataset"])
    b.metric("Training", meta["n_train"])
    c.metric("Testing", meta["n_test"])

    data = read_csv("jumlah_foto_per_kelas.csv")

    st.subheader("Distribusi kelas sampah")
    st.dataframe(data, use_container_width=True)

    fig = px.bar(
        data,
        x=data.columns[0],
        y=data.columns[1],
        color=data.columns[0]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Proporsi Label Latih")

    st.dataframe(pd.DataFrame([
        {
            "Label (%)": p,
            "Jumlah gambar": n
        }
        for p, n
        in meta["n_train_per_fraction"].items()
    ]), use_container_width=True)

elif menu == "Methodology":

    st.title("Model Architecture")

    st.subheader("01 — Baseline CNN")
    st.info(
        "RGB → ResNet-18 from scratch "
        "→ Fully Connected Layer → 9 classes"
    )

    st.subheader("02 — SOTA DINOv2")
    st.info(
        "RGB → Frozen DINOv2 ViT-S/14 "
        "→ Logistic Regression → 9 classes"
    )

    st.subheader("03 — Adaptive Fusion")
    st.success(
        "RGB + Grayscale → DINOv2 → "
        "L2 Normalization → Adaptive Fusion "
        "→ Logistic Regression"
    )

    st.latex(
        r"z_{fusion}=\alpha z_{RGB}"
        r"+(1-\alpha)z_{gray}"
    )

    st.write(
        "Bobot optimal ditentukan melalui "
        "cross-validation pada data latih."
    )

    st.dataframe(
        read_csv("validasi_bobot_rgb.csv"),
        use_container_width=True
    )

elif menu == "Model Performance":

    st.title("Predictive Performance")

    metric = st.selectbox(
        "Evaluation metric",
        ["accuracy", "balanced_accuracy", "macro_f1"]
    )

    chart(metric, metric.replace("_", " ").title())

    st.subheader("Evaluation Results")

    st.dataframe(
        df[[
            "Model", "label_pct", "accuracy",
            "balanced_accuracy", "macro_f1"
        ]],
        use_container_width=True
    )

    st.subheader("Confusion Matrix")

    images = sorted(ART.glob("confusion_*.png"))

    if images:
        selected = st.selectbox(
            "Choose model",
            images,
            format_func=lambda p: p.stem
        )
        st.image(str(selected))

    st.subheader("Ablation Study")

    st.dataframe(
        read_csv("hasil_fusi_rgb_gray.csv"),
        use_container_width=True
    )

elif menu == "Computational Efficiency":

    st.title("Computational Efficiency")

    st.caption(
        "Benchmark penelitian menggunakan "
        "GPU Tesla T4."
    )

    chart(
        "total_seconds",
        "Training Time (seconds)",
        "bar"
    )

    chart(
        "mean_ms",
        "Inference Time (ms/image)",
        "bar"
    )

    chart(
        "trainable_parameters",
        "Trainable Parameters",
        "bar"
    )

    chart(
        "model_size_mib",
        "Model Size (MiB)",
        "bar"
    )

    st.dataframe(
        read_csv("model_complexity.csv"),
        use_container_width=True
    )

elif menu == "Explainable AI":

    st.title("Model Interpretability")

    st.subheader("Occlusion Sensitivity")

    path = ART / "occlusion_comparison.png"

    if path.exists():
        st.image(str(path))

    st.write(
        "Occlusion sensitivity mengukur perubahan "
        "probabilitas kelas ketika sebagian gambar "
        "ditutup."
    )

    st.latex(
        r"S_{ij}=P(y=c|X)-P(y=c|X_{ij}^{occ})"
    )

    st.subheader("Adaptive Fusion Weights")

    weights = pd.DataFrame([
        {
            "Label (%)": int(p),
            "RGB": a,
            "Grayscale": 1-a
        }
        for p, a in meta["alpha_rgb"].items()
    ])

    fig = px.bar(
        weights.sort_values("Label (%)"),
        x="Label (%)",
        y=["RGB", "Grayscale"],
        barmode="stack"
    )

    st.plotly_chart(fig, use_container_width=True)

elif menu == "Live Prediction":

    st.title("Live Waste Classification")

    pct = st.select_slider(
        "Proporsi label latih (%)",
        options=[10, 25, 50, 100],
        value=10
    )

    uploaded = st.file_uploader(
        "Upload gambar sampah",
        type=["jpg", "jpeg", "png", "jfif"]
    )

    actual = st.selectbox(
        "Kelas aktual (opsional)",
        ["Tidak diketahui"] + meta["classes"]
    )

    if uploaded is not None:
        image = ImageOps.exif_transpose(
            Image.open(uploaded)
        ).convert("RGB")

        st.image(image, width=350)

        if st.button(
            "Run Classification",
            type="primary"
        ):
            try:
                from predictor import predict_all

                with st.spinner(
                    "Menjalankan ketiga model..."
                ):
                    results, alpha = predict_all(
                        image, pct
                    )

                if actual != "Tidak diketahui":
                    results["Ketepatan"] = (
                        results["Prediksi"] == actual
                    ).map({
                        True: "Benar",
                        False: "Salah"
                    })

                cols = st.columns(3)

                for col, (_, row) in zip(
                    cols, results.iterrows()
                ):
                    col.metric(
                        row["Model"],
                        row["Prediksi"],
                        f"{row['Confidence (%)']:.2f}%"
                    )

                st.dataframe(
                    results,
                    use_container_width=True
                )

                fig = px.bar(
                    results,
                    x="Model",
                    y="Confidence (%)",
                    color="Model",
                    color_discrete_map=colors
                )

                st.plotly_chart(
                    fig, use_container_width=True
                )

                st.info(
                    f"Bobot inovasi: RGB {alpha:.0%} | "
                    f"Grayscale {1-alpha:.0%}"
                )

                st.caption(
                    "Confidence satu gambar bukan "
                    "akurasi keseluruhan model."
                )

            except Exception as e:
                st.error(str(e))

st.divider()
st.caption(
    "WasteVision Analytics | "
    "Applied Statistical Machine Learning"
)
