"""
ACNE DETECTION INFERENCE PIPELINE

This script automates the inference process using the best-performing YOLO model.
It handles image preprocessing, lesion detection, and diagnostic calculations.

FUNCTIONALITY:
1. Load production weights (e.g. best_v1.pt) defined in config.py.
2. Apply detail enhancement (optional) to improve detection on skin textures.
3. Run YOLO inference with optional:
   - Test-Time Augmentation (TTA) using multiple image variants.
   - SAHI sliced inference for improved small lesion detection.
   - Combined TTA + SAHI ensemble for maximum detection quality.
4. Merge detections and remove duplicates using Non-Maximum Suppression (NMS).
5. Calculate a normalized 'Acne Score' (0.0 - 1.0) based on:
   - Lesion quantity (count)
   - Detection confidence (model certainty)
   - Relative lesion size (box area vs. total image area)
6. Export structured results for each image.

OUTPUT STRUCTURE:
Results are saved in: Models/yolo/runs/predict/predict_[MODEL]_[TIMESTAMP]/
└── img_[IMG_NAME]/
    ├── image_clean.jpg     <-- Preprocessed input image with bounding boxes (no labels)
    ├── image0.jpg          <-- Annotated image (bounding boxes, with confidence)
    └── results.json        <-- Diagnostic report (score, time, coordinates, confidence)

USAGE:
    python Models/yolo/src/predict.py                          <-- Runs inference on all images in IMAGES_DIR
    python Models/yolo/src/predict.py --image file.jpg         <-- Runs inference on a specific file
    python Models/yolo/src/predict.py --no_preprocess          <-- Disables image detail enhancement
    python Models/yolo/src/predict.py --tta                    <-- Enables Test-Time Augmentation
    python Models/yolo/src/predict.py --sahi                   <-- Enables SAHI sliced inference
    python Models/yolo/src/predict.py --tta --sahi             <-- Runs TTA + SAHI ensemble inference
"""

import time
import json
import numpy as np
import argparse
import cv2
import shutil
import sys
import torch
import logging

from tqdm import tqdm
from ultralytics import YOLO
from pathlib import Path
from datetime import datetime

from ultralytics.engine.results import Results
from ultralytics.engine.results import Boxes
from ultralytics import settings

from torchvision.ops import nms

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.prediction import PredictionResult

# Path setup to ensure local imports work
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from image_preprocess import enhance_details
from config import (
    BEST_MODEL,
    MODEL_v3,
    MODEL_v4,
    AVAILABLE_MODELS,
    IMAGES_DIR,
    RUNS_DIR,
    CONF_THRESHOLD,
    IMG_SIZE,
)
NMS_IOU_THRESHOLD = 0.30

logging.getLogger("ultralytics").setLevel(logging.ERROR)
logging.getLogger("sahi").setLevel(logging.ERROR)

# ACNE_CLASSES = [
#     "papule",
#     "pustule",
#     "closed_comedo",
#     "open_comedo",
#     "nodule",
# ]

ALLOWED_CLASSES = {
    "acne",
    "papule",
    "pustule",
    "closed_comedo",
    "open_comedo",
    "nodule",
}

def load_model(model_path=None):
    """
    Load the selected YOLO model.
    Defaults to BEST_MODEL when no path is provided.
    """
    model_path = Path(model_path) if model_path else BEST_MODEL

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    model.overrides["verbose"] = False

    return model


def load_sahi_model(model_path=None, confidence_threshold=None):
    """
    Load the selected model wrapped for SAHI inference.
    """
    model_path = Path(model_path) if model_path else BEST_MODEL

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    threshold = (
        CONF_THRESHOLD
        if confidence_threshold is None
        else confidence_threshold
    )

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(model_path),
        confidence_threshold=threshold,
        device="cpu"
    )

    model.names = model.model.names

    return model


def calculate_score(results, face_area=None, max_count=100):
    """
    Calculate the Normalized Acne Severity Index (NASI) - old version (new is in /prod)

    NASI is a normalized acne severity metric in the range [0, 1].
    Instead of relying only on the number of detected lesions, it combines
    four complementary characteristics extracted from YOLO detections:

        1. Lesion count.
        2. Average relative lesion size.
        3. Percentage of the face covered by lesions.
        4. Mean detector confidence.

    Parameters
    ----------
    results : list[Results]
        Ultralytics YOLO prediction results.

    face_area : float, optional
        Face area expressed in pixels².
        If no face detector is available, the entire image area is used
        as a temporary approximation.

    max_count : int
        Lesion count corresponding to the maximum count score.
        Used only for logarithmic normalization.
    """
    # No inference results available.
    if not results or results[0].boxes is None:
        return 0.0

    boxes = results[0].boxes

    # No lesions detected.
    if len(boxes) == 0:
        return 0.0

    if face_area is None:
        h, w = boxes.orig_shape
        face_area = h * w

    class_weights = {
        0: 1.0,   # ogólny trądzik (v3.2)
        1: 0.7,   # closed_comedo (zaskórnik zamknięty - łagodny)
        2: 1.5,   # nodule (guzek - ciężki, głęboki stan zapalny)
        3: 0.8,   # open_comedo (zaskórnik otwarty)
        4: 1.0,   # papule (grudka - umiarkowany stan zapalny)
        5: 1.2,   # pustule (krosta - widoczny stan zapalny)
    }

    confidences = []
    areas = []
    weighted_counts = 0.0 

    for box in boxes:
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        
        weight = class_weights.get(cls_id, 0.0)
        if weight == 0.0:
            continue

        x1, y1, x2, y2 = box.xyxy[0]
        area = float((x2 - x1) * (y2 - y1))

        confidences.append(conf)
        areas.append(area / face_area)
        weighted_counts += weight

    if not confidences:
        return 0.0

    confidences = np.asarray(confidences)
    areas = np.asarray(areas)

    # Component 1 - Weighted Lesion count (Logarithmic normalization based on weighted sum)
    count_score = np.log1p(weighted_counts) / np.log1p(max_count)

    # Component 2 - Average lesion size
    size_score = np.mean(areas ** 0.6)

    # Component 3 - Lesion coverage (density)
    density_score = np.clip(
        areas.sum() / 0.12,
        0,
        1
    )

    # Component 4 - Detector confidence
    confidence_score = np.mean(np.sqrt(confidences))

    # Final NASI score combination
    nasi = (
        0.45 * count_score +
        0.20 * size_score +
        0.25 * density_score +
        0.10 * confidence_score
    )

    return round(float(np.clip(nasi, 0, 1)), 3)


def extract_detections(results, model):
    """
    Extract detection metadata into JSON-friendly format.
    """

    detections = []

    for r in results:

        if r.boxes is None:
            continue

        for box in r.boxes:

            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            detections.append({
                "class": model.names[cls_id],
                "confidence": round(conf, 3),

                # YOLO xywh format:
                # center_x, center_y, width, height
                "bbox": [round(x, 2) for x in box.xywh[0].tolist()]
            })

    return detections


def save_results(img_output_folder, image_path, final_img_path, 
                 score, detections, inference_time, model_name, tta=False, sahi=False):
    """Save inference results to JSON."""
    res_data = {
        "model": str(model_name),
        "score": score,
        "time": round(inference_time, 3),
        "tta_applied": tta,
        "sahi_applied": sahi,
        "detections": detections,
        "image": {
            "input": image_path.name,
            "output": str(final_img_path.relative_to(RUNS_DIR))
        }
    }

    with open(img_output_folder / "results.json", "w", encoding="utf-8") as f:
        json.dump(res_data, f, indent=2)

    return res_data

def create_output_folder(session_dir, image_path):
    """Create output directory for processed image."""
    folder = session_dir / f"img_{image_path.stem}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder

def sahi_to_yolo_result(prediction_result, image, names):
    """Convert SAHI PredictionResult into Ultralytics Results."""

    h, w = image.shape[:2]
    data = []

    for pred in prediction_result.object_prediction_list:

        x1 = pred.bbox.minx
        y1 = pred.bbox.miny
        x2 = pred.bbox.maxx
        y2 = pred.bbox.maxy

        conf = pred.score.value
        cls = pred.category.id
        data.append([x1, y1, x2, y2, conf, cls])

    if len(data):
        tensor = torch.tensor(data, dtype=torch.float32)
    else:
        tensor = torch.empty((0, 6), dtype=torch.float32)

    result = Results(orig_img=image, path="", names=names)
    result.boxes = Boxes(tensor, (h, w))

    return [result]

def adjust_img_size(size, stride=32):
    """
    Adjust image size to the nearest value divisible by YOLO stride.
    YOLO requires imgsz to be a multiple of the model stride.
    """
    return int(np.ceil(size / stride) * stride)

def run_sahi(image, model, tta=True):
    """
    Execute sliced prediction using SAHI.
    """
    imgs = [image, cv2.flip(image, 1)] if tta else [image]

    predictions = []

    for img in imgs:
        result = get_sliced_prediction(
            img,
            model,
            slice_height=1280,
            slice_width=1280,
            overlap_height_ratio=0.15,
            overlap_width_ratio=0.15,
            postprocess_type="NMS",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=0.25
        )

        predictions.extend(result.object_prediction_list)

    return PredictionResult(
        image=image,
        object_prediction_list=predictions
    )

def run_inference(image_path, model, session_dir, preprocess=True, tta=True, sahi=False, save_outputs=True):
    """
    Run full prediction pipeline on one image.
    Returns:
    - score
    - detections
    - inference time
    - output image path
    """

    start = time.time()

    # Load image for potential preprocessing
    img_org = cv2.imread(str(image_path))
    if img_org is None:
        return None

    img_output_folder = (create_output_folder(session_dir, image_path) if save_outputs else None)
    final_img_path = None

    # Apply enhancement if enabled
    img_input = enhance_details(img_org) if preprocess else img_org

    # Run YOLO prediction
    if sahi:
        prediction = run_sahi(img_input, model, tta)
        results = sahi_to_yolo_result(prediction, img_input, model.names)
        
        final_img_path = img_output_folder / "image0.jpg"

    elif tta:
        # Generate image variants for multi-scale prediction
        img_flipped = cv2.flip(img_input, 1)

        # Run predictions on variants
        res_scale1 = model.predict(source=img_input, imgsz=adjust_img_size(int(IMG_SIZE * 1.25)), conf=CONF_THRESHOLD, save=False, verbose=False, augment=False)
        res_scale2 = model.predict(source=img_input, imgsz=adjust_img_size(IMG_SIZE), conf=CONF_THRESHOLD, save=False, verbose=False, augment=False)
        res_flipped = model.predict(source=img_flipped, imgsz=adjust_img_size(IMG_SIZE), conf=CONF_THRESHOLD, save=False, verbose=False, augment=False)

        # Dynamic line thickness calculation for bbx based on imgsize
        h, w = img_input.shape[:2]
        dynamic_line_width = max(round(max(h, w) / 600), 1)

        predict_kwargs = (
            {
                "save": True,
                "project": str(img_output_folder),
                "name": "temp",
                "show_labels": True,
                "line_width": dynamic_line_width,
                "exist_ok": True,
            }
            if save_outputs
            else {"save": False}
        )
        results = model.predict(
            source=img_input,
            imgsz=adjust_img_size(IMG_SIZE),
            conf=CONF_THRESHOLD,
            augment=False,
            **predict_kwargs,
        )

        # Securely merge objects using tensor operations
        if results and len(results) > 0 and results[0].boxes is not None:
            main_b = results[0].boxes
            
            # Lists for individual tensor components, starting with the main inference pass
            all_data = [main_b.data]

            def process_and_collect(source_results, is_flipped=False):
                if source_results and len(source_results) > 0 and source_results[0].boxes is not None:
                    src_b = source_results[0].boxes
                    if len(src_b) > 0:
                        tensor_data = src_b.data.clone()
                        if is_flipped:
                            # Flip the X coordinates for bounding boxes from the mirror reflection
                            img_w = main_b.orig_shape[1]
                            x1 = tensor_data[:, 0].clone()
                            x2 = tensor_data[:, 2].clone()
                            tensor_data[:, 0] = img_w - x2
                            tensor_data[:, 2] = img_w - x1
                        all_data.append(tensor_data)

            process_and_collect(res_scale1)
            process_and_collect(res_scale2)
            process_and_collect(res_flipped, is_flipped=True)

            # if additional boxes collected, concatenate into one 
            if len(all_data) > 1:
                results[0].boxes.data = torch.cat(all_data, dim=0)
    else:
        # Dynamic line width calculation for the non-TTA block
        h, w = img_input.shape[:2]
        dynamic_line_width = max(round(max(h, w) / 600), 1)

        predict_kwargs = (
            {
                "save": True,
                "project": str(img_output_folder),
                "name": "temp",
                "show_labels": True,
                "line_width": dynamic_line_width,
                "exist_ok": True,
            }
            if save_outputs
            else {"save": False}
        )
        results = model.predict(
            source=img_input,
            imgsz=IMG_SIZE,
            conf=CONF_THRESHOLD,
            augment=False,
            **predict_kwargs,
        )

    # Global Post-Processing - run NMS across ALL modes to aggressively filter overlapping boxes
    if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
        global_boxes = results[0].boxes.xyxy
        global_scores = results[0].boxes.conf
        
        keep_indices = nms(global_boxes, global_scores, iou_threshold=NMS_IOU_THRESHOLD)
        results[0].boxes.data = results[0].boxes.data[keep_indices]

    if save_outputs:
      if not sahi:
        temp_dir = img_output_folder / "temp"
        temp_file = (
            next(temp_dir.glob("*"), None) if temp_dir.exists() else None
        )

        if temp_file and temp_file.exists():
          final_img_path = img_output_folder / temp_file.name
          shutil.move(str(temp_file), str(final_img_path))
          shutil.rmtree(str(temp_dir))
        else:
          final_img_path = image_path

      if results and len(results) > 0:
        h, w = results[0].boxes.orig_shape
        dynamic_line_width = max(round(max(h, w) / 600), 1)

        annotated_img0 = results[0].plot(
            labels=True, conf=True, line_width=dynamic_line_width
        )
        cv2.imwrite(str(final_img_path), annotated_img0)

        annotated_img = results[0].plot(
            labels=False, conf=False, line_width=dynamic_line_width
        )
        clean_img_path = img_output_folder / "image_clean.jpg"
        cv2.imwrite(str(clean_img_path), annotated_img)

        final_img_path = clean_img_path

    detections = extract_detections(results, model.model if sahi else model)
    score = calculate_score(results)
    end = time.time()

    raw_model_path = (
        getattr(model, "ckpt_path", None)
        or getattr(model, "model_path", None)
        or str(BEST_MODEL)
    )
    model_name_str = Path(str(raw_model_path)).stem

    if save_outputs:
      return save_results(
          img_output_folder,
          image_path,
          final_img_path,
          score,
          detections,
          end - start,
          model_name=model_name_str,
          tta=tta,
          sahi=sahi,
      )

    return {
        "model": str(model_name_str),
        "score": score,
        "time": round(end - start, 3),
        "tta_applied": tta,
        "sahi_applied": sahi,
        "detections": detections,
        "image": {
            "input": image_path.name,
            "output": None,
        },
    }

def run_pipeline(input_arg, preprocess=True, tta=True, sahi=False, save_outputs=True):
    """Main orchestration logic for inference."""
    model = load_sahi_model() if sahi else load_model()
    
    # Path logic: arg file, arg folder, or default IMAGES_DIR
    if input_arg:
        input_path = Path(input_arg)
    else:
        input_path = IMAGES_DIR

    if not input_path.exists():
        print(f"Error: Path {input_path} does not exist.")
        return

    extensions = ('.png', '.jpg', '.jpeg')
    if input_path.is_file():
        files = [input_path]
    else:
        files = [f for f in input_path.rglob("*") if f.suffix.lower() in extensions]

    if not files:
        print(f"No images found to process in {input_path}")
        return

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    modes = []
    if tta:
        modes.append("tta")
    if sahi:
        modes.append("sahi")
    if not preprocess:
        modes.append("no_preprocess")

    mode_name = "_".join(modes) if modes else "standard"
    session_name = f"predict_{BEST_MODEL.stem}_{mode_name}_{timestamp}"
    session_dir = RUNS_DIR / "predict" / session_name if save_outputs else None

    print(f"\nSTARTING INFERENCE | Images: {len(files)} | Session: {session_name}\n")

    all_results = []
    for img_p in tqdm(files, desc="Inference", unit="image"):
        res = run_inference(
            img_p,
            model,
            session_dir,
            preprocess=preprocess,
            tta=tta,
            sahi=sahi,
            save_outputs=save_outputs,
        )
        if res:
            all_results.append(res)

    print(f"\nInference Complete.")
    print(f"Successfully processed: {len(all_results)} / {len(files)}")
    print(f"Results saved in: {session_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None, help="Path to image or directory")
    parser.add_argument("--no_preprocess", action="store_false", dest="preprocess", help="Disable enhancement")
    parser.add_argument("--tta", action="store_true", help="Enable Test-Time Augmentation")
    parser.add_argument("--sahi", action="store_true", help="Enable SAHI sliced inference")
    parser.add_argument("--no_save", action="store_false", dest="save_outputs", help="Disable saving outputs")
    parser.set_defaults(preprocess=True, tta=False, sahi=False, save_outputs=True)

    args = parser.parse_args()

    try:
      run_pipeline(
          args.image,
          preprocess=args.preprocess,
          tta=args.tta,
          sahi=args.sahi,
          save_outputs=args.save_outputs,
      )
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()