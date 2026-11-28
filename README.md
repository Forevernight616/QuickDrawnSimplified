# QuickDrawnSimplified


## Directories
data/raw/            # put all the raw data in here

data/processed/      # train/val/test data

src/prepare.py       # Phase 2


## Setup
```bash
conda create -n quickdraw python=3.11 -y
conda activate quickdraw
pip install numpy opencv-python scikit-learn scikit-image matplotlib jupyter torch torchvision
```


## Getting the data
The data is Google's Quick, Draw! **simplified** drawings (one `.ndjson` file per class).

**Option 1: browser**
1. Open the bucket: https://console.cloud.google.com/storage/browser/quickdraw_dataset/full/simplified;tab=objects?prefix=&forceOnObjectsSortingFiltering=false
2. Search for each class below (e.g. `cat.ndjson`).
3. Click the file, then click **Download**. It saves as `full_simplified_cat.ndjson`.
4. Move all 20 files into `data/raw/`.

**Option 2: command line** (needs the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install))
```bash
gsutil -m cp "gs://quickdraw_dataset/full/simplified/cat.ndjson" data/raw/
```
Repeat for each class. Files downloaded this way are named `cat.ndjson`. Either name works with `prepare.py`.

Then run:
```bash
python src/prepare.py
```


## Data
- Selected 20 class (will probably expand this to 40)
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