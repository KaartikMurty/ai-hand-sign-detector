# AI Hand Sign Detector

A real-time sign language detector that learns from your own webcam recordings.
**Part 1** covers the American Sign Language (ASL) alphabet, including the
moving letters **J** and **Z**.

## How it works

1. **MediaPipe Hand Landmarker** finds 21 landmarks on your hand in every frame.
2. Landmarks are normalised (position- and size-independent) into feature vectors.
3. **Static letters (A-Y, except J):** an MLP classifier (scikit-learn) predicts the letter from a single frame.
4. **Moving letters (J, Z):** an ExtraTrees classifier looks at about 1.2 seconds of
   hand and fingertip movement. A `none` class (waving, other letters, idle) prevents false triggers.
5. `detect.py` smooths static predictions over several frames and only checks
   the motion model when the hand actually moves.

Because the dataset is just landmark numbers (no images), it is small, fast to
train, and runs on a normal laptop CPU.

## Setup

```bash
pip install -r requirements.txt
```

The first run downloads the MediaPipe `hand_landmarker.task` model automatically.

## Usage

**1. Record static letters** (SPACE to start, Q to quit):
```bash
python collect_data.py --language asl --label A --samples 300
```
On Windows you can record the whole alphabet with `collect_all_asl.ps1`.

**2. Train the letter model**
```bash
python train.py
```

**3. Record moving signs** (J, Z and the `none` class):
```bash
python collect_motion.py --label J --clips 40
python collect_motion.py --label Z --clips 40
python collect_motion.py --label none --clips 60
python train_motion.py
```

**4. Run live detection**
```bash
python detect.py --language asl
```

Useful options: `--threshold`, `--motion-threshold`, `--motion-confidence`.

## Project structure

| File | Purpose |
|---|---|
| `common.py` | Hand tracking, drawing, feature extraction |
| `collect_data.py` | Record samples for static signs |
| `train.py` | Train the static-sign model |
| `collect_motion.py` | Record clips for moving signs |
| `train_motion.py` | Train the motion model |
| `detect.py` | Live webcam detection |

## Notes and limitations

- Single hand only (`num_hands=1`).
- Trained on your own data, so accuracy depends on lighting, angles and variety.
  Static-letter accuracy printed by `train.py` is optimistic, because
  neighbouring frames are near-identical. Judge the model by live testing.
- Language labels are stored as `language:label` (e.g. `asl:A`), so more sign
  languages can be added with `--language`.
- Trained models are not committed. Don't load pickle/joblib files from
  sources you don't trust, since they can run arbitrary code.

## Roadmap

- [ ] More sign languages (e.g. JSL, ISL, BSL)
- [ ] Two-hand support
- [ ] Words and phrases with a sequence model
- [ ] Sentence builder UI
- [ ] Session-based evaluation for honest accuracy numbers
