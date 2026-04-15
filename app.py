import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.models as models
from torchvision import transforms

# تحميل الموديل
model = models.densenet121(pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 4)

model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# transform
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

classes = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

# UI
st.title("🩺 Chest X-ray AI Classifier")

uploaded_file = st.file_uploader("Upload X-ray Image")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image)

    img = test_transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        probs = F.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    st.write("Prediction:", classes[pred.item()])
    st.write("Confidence:", f"{conf.item()*100:.2f}%")
