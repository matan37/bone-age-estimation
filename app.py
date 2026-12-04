import argparse

import gradio as gr
import torch

from src.dataset import get_transforms
from src.gradcam import GradCAM, overlay_cam
from src.utils import get_device, load_model

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default="checkpoints/best.pt")
parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
args = parser.parse_args()

device = get_device()
model, ckpt = load_model(args.ckpt, device)
size = ckpt["img_size"]
tf = get_transforms(size, train=False)
cam_fn = GradCAM(model, model.gradcam_layer)


def predict(image, sex):
    if image is None:
        return "Please upload a hand X-ray.", None
    img = image.convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    male = torch.tensor([[1.0 if sex == "Male" else 0.0]], device=device)
    cam, out = cam_fn(x, male)
    months = out.item() * ckpt["age_std"] + ckpt["age_mean"]
    text = f"Predicted bone age: {months:.1f} months ({months / 12:.1f} years)"
    return text, overlay_cam(img.resize((size, size)), cam[0])


demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="pil", label="Hand X-ray"),
            gr.Radio(["Male", "Female"], value="Male", label="Sex")],
    outputs=[gr.Textbox(label="Result"), gr.Image(label="Grad-CAM (regions the model focused on)")],
    title="Pediatric Bone Age Estimation",
    description="Deep learning model trained on the RSNA Pediatric Bone Age dataset. "
                "Research/portfolio project. Not for clinical use.",
)

if __name__ == "__main__":
    demo.launch(share=args.share)
