## Setting Up Your Environment
A couple of setup steps will help your training experience run smoothly.

### Dataset Preparation and File Structure
1. **Prepare your dataset and project structure**: Ensure your dataset is in COCO format. The directory structure should look like this:

    ```pgsql
    your_project/
    ├── images/
    │   ├── train/
    │   └── validation/
    ├── annotations/
    │   ├── train.json
    │   └── validation.json
    └── .env
    ```

### Creating Environment File
2. **Create a `.env` file**: This file should contain the following required and optional variables:

    ```bash
    TRAINING_RUN=test01
    EPOCHS=20
    BATCH_SIZE=4
    WORKERS=2
    NUM_CLASSES=2
    BACKBONE=resnet50
    SAVE_EVERY=5
    TRAIN_IMAGE_PATH=images/train
    TRAIN_ANNOT_PATH=annotations/train.json
    VAL_IMAGE_PATH=images/validation
    VAL_ANNOT_PATH=annotations/validation.json

    # Hyperparameters (optional)
    LEARNING_RATE = 1e-3
    MOMENTUM = 0.9
    WEIGHT_DECAY = 1e-4
    ALPHA = 0.25
    GAMMA = 2.0

    # Augmentation parameters (optional)
    USE_AUGMENTATIONS = True # If using the custom augmentations from BlyncsySFT.augment
    SHUFFLE_DATASET =  True # Shuffling
    AUGMENTATION_PROB = 0.5 # Probability to augment image
    SUBSET_SIZE = None # Subsize of the images to use (int)
    MIXUP_LAMBDA = 0.5
    RANDOM_SEED = # Random seed
    SET_RANDOM_SEED = True # Setting random seed

    # Dataset paths relative to project_dir (optional)
    TRAIN_IMAGE_PATH = "images/train"
    TRAIN_ANNOT_PATH = "annotations/train.json"
    VAL_IMAGE_PATH = "images/validation"
    VAL_ANNOT_PATH = "annotations/validation.json"

    # Transform normalization (optional)
    IMAGE_MEAN = [0.485, 0.456, 0.406]
    IMAGE_STD = [0.229, 0.224, 0.225]
    ```