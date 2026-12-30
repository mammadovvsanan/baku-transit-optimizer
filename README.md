# Baku Transit Optimizer

[Azərbaycanca](README.az.md)

Smart-city traffic analytics: a lane infrastructure audit built as a deep learning project.

## What it does

It analyses traffic camera footage and answers one question for a road segment:
"Is there physically enough room to add a bus lane here?" The answer comes from
measurement, not visual guesswork.

## How it works

- **Data:** UA-DETRAC, real traffic camera images in YOLO format
- **Model:** YOLOv8s, fine-tuned from pretrained weights on Google Colab (Tesla T4): mAP50 = 0.993, mAP50-95 = 0.835
- Each vehicle's width is measured in metres using a 4-point homography, and the
  leftover space is compared with the bus lane requirement (3.0 m)
- The scale is derived automatically from vehicle widths (about 1.8 m). Each camera
  is calibrated once and saved as JSON
- Calibration points are refined with auto-snap (Hough Line Transform)
- The decision is based on an average over the whole video, not a single frame
- If the result is positive, the proposed lane is drawn on the video

## Result

With the corrected final version, a bus lane is **not recommended** for the tested
segment (4 lanes, measured width 11.50 m): each car lane would be 2.13 m, below the 2.5 m minimum.

![Old overlay example](images/old_overlay_example.jpeg)

*The image above comes from an older, incorrect calculation. It only illustrates the visualisation and is not a real recommendation.*

## Files

- `Baku_Transit_Optimizer.ipynb`: the whole process, including mistakes and dropped ideas (in Azerbaijani)
- `colab_training.ipynb`: model training with saved outputs
- `main.py`: final version. Put your own video in the root folder as `test_video5.mp4`
- `app.py`: Streamlit dashboard (`streamlit run app.py`)

## Development history

| Step | File | Summary |
|---|---|---|
| 1 | `01_data_download_eda.py` | Download and EDA; found and fixed swapped class IDs |
| 2 | `02_split_train_valid.py` | Train/validation split (15%) |
| - | *(Colab)* | Fine-tuning; the baseline comparison did not work out |
| 3 | `03_finetuned_detection.py` | First test on dashcam footage revealed domain shift |
| - | *(code lost)* | Single-frame audit gave contradicting results, so it was dropped |
| 4 | `04_infrastructure_audit.py` | Switched to whole-video averaging |
| 5 | `05.py` | Manual 2-point calibration |
| 6 | `06.py` | Homography to correct perspective |
| 7 | `07.py` | Saved calibration (JSON) |
| 8 | `08.py` | Auto-snap calibration |
| 9 | `09.py` | Polygon filter, before/after overlay |
| 10 | `10.py` | Multi-lane calibration |
| - | *(removed)* | Speed tracking lowered FPS too much |
| final | `main.py` | Fully automatic scaling |

## Limitations

- Performance drops at other camera angles, such as dashcams (domain shift)
- `bus` is under-represented (353 vs 64,058 `car` labels) and is sometimes confused with `van`
- Homography works only on straight road segments
- Calibration points close to the horizon increase the error
- The scale assumes an average car width of 1.8 m
- Leftover space assumes 3.5 m lanes, so it may be overstated on narrower lanes
- The train/validation split is random by frame, so similar frames can appear in both and inflate mAP

## Next steps

- Compare with semantic segmentation
- Combine several cameras on one map
- Collect more `bus` data
