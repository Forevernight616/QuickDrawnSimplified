# QuickDrawnSimplified


## Directories
data/raw/            # put all the raw data in here

data/processed/      # train/val/test data

src/prepare.py       # Used to preprocess data for training
src/render.py        # Used for CNN preprocessing image rendering

src/svm_hog          # Used to train and test the SVM
src/cnn              # Used to train and test the CNN
src/rnn_base         # Base class used to train and test both types of RNN

src/standard_rnn     # Creates a standard RNN using the rnn_base
src/lstm             # Creates an LSTM RNN using the rnn_base
src/rnn_runner       # Used to start training/testing both types of RNN

## Setup
```bash
conda create -n quickdraw python=3.11 -y
conda activate quickdraw
pip install numpy opencv-python scikit-learn scikit-image matplotlib jupyter torch torchvision
```


## Getting the data
The data is Google's Quick, Draw! **simplified** drawings (one `.ndjson` file per class).

1. Open the bucket: https://console.cloud.google.com/storage/browser/quickdraw_dataset/full/simplified;tab=objects?prefix=&forceOnObjectsSortingFiltering=false
2. Search for each class below (e.g. `cat.ndjson`).
3. Click the file, then click **Download**. It saves as `full_simplified_cat.ndjson`.
4. Move all 20 files into `data/raw/`.

Then run:
```bash
python src/prepare.py
python src/render.py
```
To train and test the models, run:
```bash
python src/svm_hog.py
python src/cnn.py
python src/rnn_runner.py
```

## Data
- Selected 20 classes
- Classes:
  1. alarm clock
  2. bread
  3. bucket
  4. cat
  5. clock
  6. dog
  7. eye
  8. eyeglasses
  9. face
  10. lightning
  11. moon
  12. mug
  13. pencil
  14. rain
  15. rainbow
  16. scorpion
  17. skull
  18. stop sign
  19. wine bottle
  20. wine glass
