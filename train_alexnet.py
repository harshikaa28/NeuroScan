import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

from config import (
    DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, CLASS_NAMES, IMAGE_SIZE,
    BATCH_SIZE, EPOCHS, MOMENTUM, NUM_WORKERS, RANDOM_SEED,
)
from dataset import collect_image_paths, BrainCTDataset
from model import CustomCNN


# Separate settings and output names for this custom CNN experiment.
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MODEL_NAME = "custom_cnn"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    predictions = []
    targets = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions.extend(outputs.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(targets, predictions)
    return average_loss, accuracy, targets, predictions


def main():
    set_seed(RANDOM_SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    samples = collect_image_paths(DATA_DIR, CLASS_NAMES)
    paths = [item[0] for item in samples]
    labels = [item[1] for item in samples]

    print(f"Total images: {len(samples)}")
    for index, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name}: {labels.count(index)}")

    # Stratified 80% train, 10% validation, 10% test split.
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.20,
        random_state=RANDOM_SEED, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50,
        random_state=RANDOM_SEED, stratify=temp_labels
    )

    train_samples = list(zip(train_paths, train_labels))
    val_samples = list(zip(val_paths, val_labels))
    test_samples = list(zip(test_paths, test_labels))

    print(
        f"Train: {len(train_samples)} | "
        f"Validation: {len(val_samples)} | Test: {len(test_samples)}"
    )

    # No augmentation: the same resize and normalization are used for all splits.
    image_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        BrainCTDataset(train_samples, image_transform),
        batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        BrainCTDataset(val_samples, image_transform),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        BrainCTDataset(test_samples, image_transform),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_memory
    )

    model = CustomCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    checkpoint_path = CHECKPOINT_DIR / f"{MODEL_NAME}_best.pth"
    history_path = OUTPUT_DIR / f"{MODEL_NAME}_training_history.csv"
    report_path = OUTPUT_DIR / f"{MODEL_NAME}_test_classification_report.csv"
    confusion_path = OUTPUT_DIR / f"{MODEL_NAME}_test_confusion_matrix.csv"

    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    for epoch in range(EPOCHS):
        train_loss, train_acc, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc, _, _ = run_epoch(
            model, val_loader, criterion, device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"train loss={train_loss:.4f}, train acc={train_acc:.4f}, "
            f"val loss={val_loss:.4f}, val acc={val_acc:.4f}"
        )

        # Keep the checkpoint with the lowest validation loss.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": IMAGE_SIZE,
                "best_validation_loss": best_val_loss,
                "best_epoch": best_epoch,
                "model_name": MODEL_NAME,
            }, checkpoint_path)
            print(f"Saved best custom CNN checkpoint: {checkpoint_path}")

    pd.DataFrame(history).to_csv(history_path, index=False)

    # Evaluate the best saved checkpoint on the held-out test set.
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, y_true, y_pred = run_epoch(
        model, test_loader, criterion, device
    )

    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report).transpose().to_csv(report_path)

    matrix = confusion_matrix(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES)))
    )
    pd.DataFrame(
        matrix, index=CLASS_NAMES, columns=CLASS_NAMES
    ).to_csv(confusion_path)

    print("\nCustom CNN training completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.4f}")
    print(f"Custom CNN checkpoint: {checkpoint_path}")
    print(f"Training history: {history_path}")
    print(f"Classification report: {report_path}")
    print(f"Confusion matrix: {confusion_path}")


if __name__ == "__main__":
    main()
