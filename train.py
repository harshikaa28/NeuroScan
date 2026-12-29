import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import (
    DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, CLASS_NAMES, IMAGE_SIZE,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, MOMENTUM, WEIGHT_DECAY,
    NUM_WORKERS, RANDOM_SEED, TRAIN_FRACTION, VALIDATION_FRACTION,
)
from dataset import collect_image_paths, BrainCTDataset
from model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return train_transform, eval_transform


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, predictions, targets = 0.0, [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions.extend(outputs.argmax(1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    return total_loss / len(loader.dataset), accuracy_score(targets, predictions), targets, predictions


def main():
    set_seed(RANDOM_SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("WARNING: 100 ResNet50 epochs may take a very long time on CPU.")

    samples = collect_image_paths(DATA_DIR, CLASS_NAMES)
    paths = [x[0] for x in samples]
    labels = [x[1] for x in samples]
    print(f"Total images: {len(samples)}")
    for index, name in enumerate(CLASS_NAMES):
        print(f"{name}: {labels.count(index)}")

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.20, random_state=RANDOM_SEED, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50,
        random_state=RANDOM_SEED, stratify=temp_labels
    )

    train_samples = list(zip(train_paths, train_labels))
    val_samples = list(zip(val_paths, val_labels))
    test_samples = list(zip(test_paths, test_labels))
    print(f"Train: {len(train_samples)} | Validation: {len(val_samples)} | Test: {len(test_samples)}")

    train_tf, eval_tf = make_transforms()
    train_loader = DataLoader(
        BrainCTDataset(train_samples, train_tf), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        BrainCTDataset(val_samples, eval_tf), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=device.type == "cuda"
    )
    test_loader = DataLoader(
        BrainCTDataset(test_samples, eval_tf), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=device.type == "cuda"
    )

    model = build_model(len(CLASS_NAMES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    checkpoint_path = CHECKPOINT_DIR / "resnet50_best.pth"
    history = []

    for epoch in range(EPOCHS):
        train_loss, train_acc, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc, _, _ = run_epoch(
            model, val_loader, criterion, device
        )
        history.append({
            "epoch": epoch + 1, "train_loss": train_loss,
            "train_accuracy": train_acc, "validation_loss": val_loss,
            "validation_accuracy": val_acc,
        })
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"train loss={train_loss:.4f}, train acc={train_acc:.4f}, "
            f"val loss={val_loss:.4f}, val acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": IMAGE_SIZE,
                "best_validation_loss": best_val_loss,
            }, checkpoint_path)
            print(f"Saved best checkpoint: {checkpoint_path}")

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, y_true, y_pred = run_epoch(
        model, test_loader, criterion, device
    )
    report = classification_report(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / "test_classification_report.csv"
    )
    matrix = confusion_matrix(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES)))
    )
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        OUTPUT_DIR / "test_confusion_matrix.csv"
    )
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")
    print(f"Best model: {checkpoint_path}")
    print(f"Reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
