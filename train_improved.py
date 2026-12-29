import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

from config import (
    DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR, CLASS_NAMES, IMAGE_SIZE,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, MOMENTUM, WEIGHT_DECAY, NUM_WORKERS, RANDOM_SEED,
)
from dataset import collect_image_paths, BrainCTDataset
from model import build_model

EARLY_STOPPING_PATIENCE = 12
LR_SCHEDULER_PATIENCE = 3
MIN_LEARNING_RATE = 1e-6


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
        transforms.RandomRotation(degrees=8),
        transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_transform, eval_transform


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, predictions, targets = 0.0, [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    samples = collect_image_paths(DATA_DIR, CLASS_NAMES)
    paths = [x[0] for x in samples]
    labels = [x[1] for x in samples]
    print(f"Total images: {len(samples)}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name}: {labels.count(i)}")

    # This is an image-level split. Patient-level splitting is preferable
    # if patient identifiers are available in the dataset.
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.20, random_state=RANDOM_SEED, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels
    )

    train_samples = list(zip(train_paths, train_labels))
    val_samples = list(zip(val_paths, val_labels))
    test_samples = list(zip(test_paths, test_labels))
    print(f"Train: {len(train_samples)} | Validation: {len(val_samples)} | Test: {len(test_samples)}")

    train_tf, eval_tf = make_transforms()
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(BrainCTDataset(train_samples, train_tf), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS, pin_memory=pin_memory)
    val_loader = DataLoader(BrainCTDataset(val_samples, eval_tf), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory)
    test_loader = DataLoader(BrainCTDataset(test_samples, eval_tf), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory)

    model = build_model(len(CLASS_NAMES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    # Retain SGD + momentum, but use a gentler learning rate and stronger weight decay.
    learning_rate = min(float(LEARNING_RATE), 0.0001)
    weight_decay = max(float(WEIGHT_DECAY), 0.001)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,
                                momentum=MOMENTUM, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=LR_SCHEDULER_PATIENCE,
        min_lr=MIN_LEARNING_RATE
    )

    checkpoint_path = CHECKPOINT_DIR / "resnet50_best.pth"
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(EPOCHS):
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "train_accuracy": train_acc,
            "validation_loss": val_loss, "validation_accuracy": val_acc,
            "learning_rate": current_lr,
        })
        print(f"Epoch [{epoch + 1}/{EPOCHS}] train loss={train_loss:.4f}, "
              f"train acc={train_acc:.4f}, val loss={val_loss:.4f}, "
              f"val acc={val_acc:.4f}, lr={current_lr:.7f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": IMAGE_SIZE,
                "best_validation_loss": best_val_loss,
                "best_epoch": best_epoch,
            }, checkpoint_path)
            print(f"Saved best checkpoint: {checkpoint_path}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping after {EARLY_STOPPING_PATIENCE} epochs without validation-loss improvement.")
            break

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, y_true, y_pred = run_epoch(model, test_loader, criterion, device)

    report = classification_report(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
    pd.DataFrame(report).transpose().to_csv(OUTPUT_DIR / "test_classification_report.csv")
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        OUTPUT_DIR / "test_confusion_matrix.csv"
    )

    print("\nTraining completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")
    print(f"Test balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.4f}")
    print(f"Best model: {checkpoint_path}")
    print(f"Reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
