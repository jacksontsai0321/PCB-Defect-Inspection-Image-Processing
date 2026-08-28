# PCB Defect Inspection System

This project is a classical image-processing prototype developed for the
BMDS2133 Image Processing assignment.

## Image-Processing Techniques

The system compares four techniques:

1. Adaptive Thresholding
2. Canny Edge Detection
3. Morphological Operations
4. Full-reference Template Comparison

No machine-learning detection model is used.

## Dataset

The project uses the DeepPCB dataset, which provides aligned defective PCB
images, defect-free template images and defect annotations.

Dataset source:
https://github.com/tangsanli5201/DeepPCB

The dataset is not included in this repository. Download it from the original
source and place it in the following structure:

PCB-Defect-Inspection/
└── DeepPCB-master/
    └── PCBData/

## Installation

Install the required Python libraries:

python -m pip install -r requirements.txt

## Running the GUI

python PCB_Defect_Inspection.py

## Running the Batch Evaluation

python Batch_Evaluation.py

The batch evaluation tests the official 500 DeepPCB test-image pairs using
fixed parameters.

## Results

| Technique | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Adaptive Thresholding | 0.682 | 0.667 | 0.674 |
| Canny Edge Detection | 0.261 | 0.355 | 0.301 |
| Morphological Operations | 0.738 | 0.546 | 0.628 |
| Full-reference Template Comparison | 0.726 | 0.783 | 0.753 |

Full-reference template comparison achieved the highest overall F1-score under
the aligned DeepPCB testing conditions.

## Canny Enhancement

The enhanced Canny pipeline increased the F1-score from 0.029 for basic Canny
to 0.301 after reference-edge comparison and morphological post-processing
were added.

## Limitations

The system performs class-agnostic defect localisation and does not classify
the detected regions into the six DeepPCB defect categories.
