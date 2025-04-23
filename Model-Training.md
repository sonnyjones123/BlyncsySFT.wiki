## Model Training Functions
This package contains functions to train and validate whatever input model you use.

```python
# Importing training and validation pipelines, and custom Faster R-CNN function
import torch
from pathlib import Path
from BlyncsySFT.pipeline import run_training_pipeline, run_validation_pipeline
from BlyncsySFT.models import custom_faster_rcnn
```

***

### Define the project directory
The project directory is where all the training data, annotations, logging, and model checkpoints will be stored. You can set this to any directory you prefer.

```python
project_dir = Path("../guardrail-damage/")
```

***

### Custom Bounding Boxes and Normalization
You can run custom pipelines with models with custom bounding boxes and normalization values. This package also contains functions to parse and calculate those values for you.

```python
# Importing custom bounding boxes and normalization functions
from BlyncsySFT.preprocessing import custom_bounding_boxes, custom_normalization
```

```python
# Calculating custom bounding boxes
# The input the custom_bounding_boxes is the annotation file
custom_boxes = custom_bounding_boxes(project_dir / "annotations" / "train_modified.json")
```

*Output*<br>
Average width: 140.69473757585698<br>
Average height: 73.75164397791264<br>
Average area: 14339.361019974305<br>
Median aspect ratio: 1.7111929326156299<br>
Anchor Sizes: [ 46.  59.  81. 118. 179.]<br>
Ratios: [1.  1.5 2.  2.5 3. ]<be>

```python
# Calculating normalization values
# The input to the custom_normalization functions is the image folder file path
means, stds = custom_normalization(project_dir / "images" / "train")
```

***

### Define the configuration settings for training

```python
cfg = {
    "TRAINING_RUN": "01_example_sft",
    "EPOCHS": "2",
    "BATCH_SIZE": "16",
    "WORKERS": "4",
    "SAVE_EVERY": "1",

    # Hyperparameters (optional)
    "LEARNING_RATE": 1e-3,
    "MOMENTUM": 0.9,
    "WEIGHT_DECAY": 1e-4,
    "ALPHA": 0.25,
    "GAMMA": 2.0,

    # Augmentation parameters (optional)
    "USE_AUGMENTATIONS": True, # If using the custom augmentations from BlyncsySFT.augment
    "SHUFFLE_DATASET": True, # Shuffling
    "AUGMENTATION_PROB": 0.5, # Probability to augment image
    "SUBSET_SIZE": None, # Subsize of the images to use (int)
    "MIXUP_LAMBDA": 0.5,
    "RANDOM_SEED": 0, # Random seed
    "SET_RANDOM_SEED": True, # Setting random seed

    # Dataset paths relative to project_dir (optional)
    "TRAIN_IMAGE_PATH": "images/train",
    "TRAIN_ANNOT_PATH": "annotation_files/train_subset_05.json",
    "VAL_IMAGE_PATH": "images/validation",
    "VAL_ANNOT_PATH": "annotation_files/validation_modified.json",

    # Transform normalization (optional)
    "IMAGE_MEAN": [0.485, 0.456, 0.406],
    "IMAGE_STD": [0.229, 0.224, 0.225]
}
```

***

### Define the model you want to train
The custom_faster_rcnn takes in multiple args to create the Faster R-CNN. It currently takes in the backbone name and the number of output classes as required arguments. This custom function takes focal loss parameters, custom anchor boxes, and a current model state path as optional inputs.

```python
model = custom_faster_rcnn(
    backbone_name="resnet50",
    num_classes=2,
    focal_loss_args={"alpha": cfg["ALPHA"], "gamma": cfg["GAMMA"]},
    custom_anchor_args=custom_boxes
)
```

***

### Run the SFT training pipeline

```python
trained_model = run_training_pipeline(model, project_dir=project_dir, cfg=cfg, verbose=True)
```

*Output*<br>
===== Training Configuration =====<br>
Training run: model01_example_sft<br>
Loss function: focal loss<br>
Alpha: 0.25<br>
Gamma: 2.0<br>
Learning rate: 0.001<br>
Momentum: 0.9<br>
Weight decay: 0.0001<br>
Batch size: 16<br>
Epochs: 2<br>
Device: cuda<br>
===================================<br>

======== Transform Params =========<br>
Mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]<br>
===================================<br>
loading annotations into memory...<br>
Done (t=0.01s)<br>
creating index...<br>
index created!<br>
Epoch 1/2: 100%|██████████| 95/95 [01:19<00:00,  1.20it/s, loss=0.0773]<br>
Epoch [1/2] Total Loss: 22.3759, Avg Loss: 0.2355 - Time: 79.36 seconds<br>
Epoch 2/2: 100%|██████████| 95/95 [01:23<00:00,  1.14it/s, loss=0.0823]<br>
Epoch [2/2] Total Loss: 8.0248, Avg Loss: 0.0845 - Time: 163.85 seconds<br>


***

### Save the fine-tuned model

```python
torch.save(trained_model.state_dict(), project_dir / "models" / "sft_model.pth")
```

***

### Running validation on the trained model

```python
predictions = run_validation_pipeline(model, project_dir = project_dir, cfg = cfg)
```

*Output*<br>
loading annotations into memory...<br>
Done (t=0.22s)<br>
creating index...<br>
index created!<br>
Processed 1/543 batches - Elapsed time: 2.51s<br>
Processed 11/543 batches - Elapsed time: 12.64s<br>
Processed 21/543 batches - Elapsed time: 15.38s<br>
Processed 31/543 batches - Elapsed time: 18.17s<br>
Processed 41/543 batches - Elapsed time: 20.95s<br>
Processed 51/543 batches - Elapsed time: 23.76s<br>
Processed 61/543 batches - Elapsed time: 26.56s<br>
Processed 71/543 batches - Elapsed time: 29.34s<br>
Processed 81/543 batches - Elapsed time: 32.09s<br>
Processed 91/543 batches - Elapsed time: 34.85s<br>
Processed 101/543 batches - Elapsed time: 37.62s<br>
Processed 111/543 batches - Elapsed time: 40.38s<br>
Processed 121/543 batches - Elapsed time: 43.15s<br>
Processed 131/543 batches - Elapsed time: 45.92s<br>
Processed 141/543 batches - Elapsed time: 48.69s<br>
Processed 151/543 batches - Elapsed time: 51.45s<br>
Processed 161/543 batches - Elapsed time: 54.22s<br>
Processed 171/543 batches - Elapsed time: 57.00s<br>
Processed 181/543 batches - Elapsed time: 59.80s<br>
Processed 191/543 batches - Elapsed time: 62.75s<br>
Processed 201/543 batches - Elapsed time: 65.55s<br>
Processed 211/543 batches - Elapsed time: 68.53s<br>
Processed 221/543 batches - Elapsed time: 71.43s<br>
Processed 231/543 batches - Elapsed time: 74.48s<br>
Processed 241/543 batches - Elapsed time: 77.41s<br>
Processed 251/543 batches - Elapsed time: 80.23s<br>
Processed 261/543 batches - Elapsed time: 83.14s<br>
Processed 271/543 batches - Elapsed time: 86.05s<br>
Processed 281/543 batches - Elapsed time: 88.94s<br>
Processed 291/543 batches - Elapsed time: 91.89s<br>
Processed 301/543 batches - Elapsed time: 94.72s<br>
Processed 311/543 batches - Elapsed time: 97.52s<br>
Processed 321/543 batches - Elapsed time: 100.29s<br>
Processed 331/543 batches - Elapsed time: 103.21s<br>
Processed 341/543 batches - Elapsed time: 106.11s<br>
Processed 351/543 batches - Elapsed time: 108.89s<br>
Processed 361/543 batches - Elapsed time: 111.76s<br>
Processed 371/543 batches - Elapsed time: 114.55s<br>
Processed 381/543 batches - Elapsed time: 117.35s<br>
Processed 391/543 batches - Elapsed time: 120.13s<br>
Processed 401/543 batches - Elapsed time: 122.92s<br>
Processed 411/543 batches - Elapsed time: 125.73s<br>
Processed 421/543 batches - Elapsed time: 128.50s<br>
Processed 431/543 batches - Elapsed time: 131.37s<br>
Processed 441/543 batches - Elapsed time: 134.15s<br>
Processed 451/543 batches - Elapsed time: 136.94s<br>
Processed 461/543 batches - Elapsed time: 139.86s<br>
Processed 471/543 batches - Elapsed time: 142.64s<br>
Processed 481/543 batches - Elapsed time: 145.42s<br>