import argparse
import torch
from PIL import Image
from torchvision import transforms

from config import CHECKPOINT_DIR, CLASS_NAMES, IMAGE_SIZE
from model import build_model


def main():
    parser = argparse.ArgumentParser(description="Classify one brain CT image.")
    parser.add_argument("--image", required=True, help="Path to PNG/JPG image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = CHECKPOINT_DIR / "custom_cnn_best.pth" 
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"{checkpoint_path} not found. Run train.py first.")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint.get("class_names", CLASS_NAMES)
    model = build_model(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    with Image.open(args.image) as image:
        image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        scores = torch.softmax(model(tensor), dim=1)[0]
    predicted = int(scores.argmax().item())
    print(f"Predicted class: {class_names[predicted]}")
    print("Class scores:")
    for name, score in zip(class_names, scores.cpu().tolist()):
        print(f"{name:20s}: {score * 100:.2f}%")
    print("Educational prototype only; not a medical diagnosis.")


if __name__ == "__main__":
    main()
