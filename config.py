from pathlib import Path

ROOT_DIR = Path(r"D:\NeuroScan") 
DATA_DIR = ROOT_DIR / "data" / "TBI-6000 data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"
#D:\NeuroScan\data\TBI-6000 data\epidural
CLASS_NAMES = [
    "epidural", "intraparenchymal", "intraventricular",
    "normal", "subarachnoid", "subdural",
]

IMAGE_SIZE = 224
BATCH_SIZE = 50
EPOCHS = 100
LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
RANDOM_SEED = 42

TRAIN_FRACTION = 0.80
VALIDATION_FRACTION = 0.10
TEST_FRACTION = 0.10
