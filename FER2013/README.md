# FER2013 Dataset (Filtered)

This folder is intended to hold the FER2013 dataset with the following modifications:

- `Fear` and `Disgust` classes have been removed
- Remaining classes: `Angry`, `Happy`, `Neutral`, `Sad`, `Surprise`
- Format: Image folder structure compatible with `ImageDataGenerator.flow_from_directory()`

**Due to dataset size and licensing, the dataset is not included.**

You can download the original dataset from:
https://www.kaggle.com/datasets/msambare/fer2013

Then preprocess it accordingly to match this structure:
FER2013/
├── train/
│ ├── Angry/
│ ├── Happy/
│ ├── Neutral/
│ ├── Sad/
│ └── Surprise/
├── test/
│ ├── Angry/
│ ├── Happy/
│ ├── Neutral/
│ ├── Sad/
│ └── Surprise/