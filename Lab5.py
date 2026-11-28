"""
BSD3513 Introduction to Artificial Intelligence - Lab Report 5
Name: Loh Xiang Yi | Student ID: 123 | Lab 5
CPU-Based Image Classification Web Application using ResNet-18 & Streamlit
"""

import time
from io import BytesIO

import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

# Step 1: Configure page title and layout
st.set_page_config(
    page_title="BSD3513 Lab 5 | ResNet-18 Classifier",
    page_icon="🧠",
    layout="centered",
)

# Step 3: Enforce CPU-only execution
CPU_DEVICE = torch.device("cpu")


# Step 4 & Step 5: Load pre-trained ResNet-18 in eval mode with recommended transforms
@st.cache_resource(show_spinner="Initializing ResNet-18 on CPU...")
def init_classifier():
    weights = models.ResNet18_Weights.DEFAULT
    net = models.resnet18(weights=weights)
    net.to(CPU_DEVICE)
    net.eval()

    preprocess_fn = weights.transforms()
    class_names = weights.meta["categories"]
    total_params = sum(param.numel() for param in net.parameters())
    return net, preprocess_fn, class_names, total_params


def create_crop_preview(img: Image.Image) -> Image.Image:
    """Visualizes the 256 resize + 224 center-crop step prior to normalization."""
    preview_pipe = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ])
    return preview_pipe(img)


# Step 7 & Step 8: Convert to tensor, run no-grad inference, and apply softmax
def predict_top_k(img: Image.Image, net, preprocess_fn, class_names, k: int = 5):
    input_batch = preprocess_fn(img).unsqueeze(0).to(CPU_DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        raw_logits = net(input_batch)
        probabilities = torch.softmax(raw_logits[0], dim=0)
    latency_ms = (time.perf_counter() - t0) * 1000

    top_probs, top_idxs = torch.topk(probabilities, k)

    records = []
    for idx_pos, (prob_val, class_idx) in enumerate(
        zip(top_probs.tolist(), top_idxs.tolist()), start=1
    ):
        records.append(
            {
                "Rank": f"#{idx_pos}",
                "Category": class_names[class_idx],
                "Probability": prob_val,
                "Percentage (%)": round(prob_val * 100, 2),
            }
        )

    return pd.DataFrame(records), input_batch, latency_ms


# --- Application Header ---
st.title("🧠 Vision Classifier: ResNet-18 (CPU)")
st.caption("BSD3513 Introduction of Artificial Intelligence • Loh Xiang Yi • SD24035 • Lab 5 • Computer Vision Prototype • PyTorch + Streamlit")

model, preprocess, categories, param_count = init_classifier()

col_badge1, col_badge2, col_badge3 = st.columns(3)
col_badge1.info(f"**Device:** `{CPU_DEVICE.type.upper()}`")
col_badge2.info(f"**Parameters:** `{param_count:,}`")
col_badge3.info("**Classes:** `1,000 (ImageNet)`")

st.divider()

# Step 6: Image upload interface (JPG / PNG)
uploaded_img = st.file_uploader(
    "Select an image file (JPG, JPEG, or PNG) to classify:",
    type=["jpg", "jpeg", "png"],
)

if uploaded_img is None:
    st.warning("Awaiting image upload. Choose a JPG or PNG file above to run inference.")
    st.stop()

try:
    pil_image = Image.open(BytesIO(uploaded_img.getvalue())).convert("RGB")
except (UnidentifiedImageError, OSError) as err:
    st.error(f"Invalid image file: {err}")
    st.stop()

# Run inference
results_df, tensor_out, inference_ms = predict_top_k(
    pil_image, model, preprocess, categories, k=5
)

# --- Tabbed Output Display ---
tab_results, tab_visual, tab_pipeline = st.tabs(
    ["📊 Classification & Chart", "🖼️ Image & Crop View", "⚙️ Process Path & Complexity"]
)

with tab_results:
    top1_label = results_df.loc[0, "Category"]
    top1_prob = results_df.loc[0, "Probability"]
    top2_prob = results_df.loc[1, "Probability"]
    margin = (top1_prob - top2_prob) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Top-1 Prediction", top1_label)
    m2.metric("Top-1 Confidence", f"{top1_prob:.2%}", f"+{margin:.1f}% over #2")
    m3.metric("CPU Inference Time", f"{inference_ms:.1f} ms")

    st.write("**Top-5 Predicted Classes**")
    # Step 8: Display top-5 predicted classes and probabilities
    st.dataframe(
        results_df[["Rank", "Category", "Percentage (%)"]],
        hide_index=True,
        use_container_width=True,
    )

    top5_sum = results_df["Probability"].sum()
    st.progress(
        min(float(top5_sum), 1.0),
        text=f"Top-5 Cumulative Probability Coverage: {top5_sum:.2%}",
    )

    # Step 9: Visualize prediction probabilities using a bar chart in Streamlit
    st.write("**Probability Distribution (Top-5)**")
    chart_data = results_df.set_index("Category")[["Percentage (%)"]]
    st.bar_chart(chart_data, horizontal=True)

with tab_visual:
    c1, c2 = st.columns(2)
    with c1:
        st.image(
            pil_image,
            caption=f"Original Upload ({pil_image.width}×{pil_image.height}px)",
            use_container_width=True,
        )
    with c2:
        cropped_img = create_crop_preview(pil_image)
        st.image(
            cropped_img,
            caption="Model Input View (224×224 Center Crop)",
            use_container_width=True,
        )

with tab_pipeline:
    st.markdown(
        f"""
        ### Execution Process Path
        1. **Input Decoding:** Image decoded via `PIL` into RGB format (`{pil_image.size[0]}×{pil_image.size[1]}`).
        2. **Transform Pipeline:** Resized to `256px`, center-cropped to `224×224`, scaled to `[0, 1]`, and normalized using ImageNet mean/std.
        3. **Tensor Formatting:** Batched tensor shape `{tuple(tensor_out.shape)}` (`{tensor_out.dtype}`) placed on `{CPU_DEVICE}`.
        4. **Forward Pass (`torch.no_grad`):** Executed 18 weighted residual layers (~1.8 GFLOPs) in `eval()` mode without autograd overhead.
        5. **Softmax & Ranking:** Converted 1,000 logits into probabilities summing to `1.0` and extracted Top-5 via `torch.topk`.
        """
    )