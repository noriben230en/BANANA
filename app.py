import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

CLASSES = ["overripe", "ripe", "rotten", "unripe"]

@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 4)
    model.load_state_dict(torch.load("banana_model.pth", map_location="cpu"))
    model.eval()
    return model

tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

st.title("バナナ成熟度判定")
file = st.file_uploader("バナナの写真を選んでください", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)
    with torch.no_grad():
        probs = torch.softmax(load_model()(tf(img).unsqueeze(0)), dim=1)[0]
    for c, p in sorted(zip(CLASSES, probs.tolist()), key=lambda t: -t[1]):
        st.write(f"{c}: {p:.1%}")
