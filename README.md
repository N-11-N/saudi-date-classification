# Saudi Date Variety Classification

Computer Vision Systems Development final project at [SDAIA Academy](https://github.com/SDAIAAcademy). The classifier takes one RGB photo and returns a date variety and a confidence score. A user can try it with a phone photo in Step 17 of the notebook.

[Open the notebook and its saved results in Colab](https://colab.research.google.com/drive/1oOWyf-n5Y8m6RNWjm_DtPXJSYc0glrqi?usp=sharing)

## Problem and dataset

Can a model tell nine visually similar date varieties apart? The dataset contains 1,658 photos taken in a controlled environment. The folder names supply the labels: Ajwa, Galaxy, Medjool, Meneifi, Nabtat Ali, Rutab, Shaishe, Sokari and Sugaey. A stratified split allocated 1,160 images to training, 249 to validation and 249 to testing.

[Date Fruit Image Dataset on Kaggle](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment)

## Workflow and models

```mermaid
flowchart TD
    A[Labeled photos] --> B[Stratified split]
    B --> C[Augmented training images]
    B --> D[Validation images]
    B --> E[Test images]
    C --> F[Train five model configurations]
    F --> G[Keep best epoch per model]
    D --> G
    G --> H[Compare test predictions]
    E --> H
    H --> I[Select classifier by macro F1]
```

Training images were resized to 256 × 256, randomly cropped to 224 × 224, flipped horizontally, rotated and varied in brightness. Validation, test and uploaded photos used a center crop and ImageNet normalization.

A three-block CNN trained from scratch served as the baseline. Three ImageNet models trained a new classifier with frozen backbone weights. A fifth experiment trained ResNet18’s last residual block and classifier for five epochs with Adam, a learning rate of 0.0001 and class-weighted cross-entropy. Each run kept the epoch with the highest validation accuracy.

## Results and evaluation

Precision, recall and F1 are macro averages across the nine varieties. The timing column measures one forward pass in Colab, averaged over 50 runs after warm-up. Size is the memory occupied by model parameters.

| Model | Accuracy | Precision | Recall | Macro F1 | ms/photo | Size (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18, fine-tuned | 0.984 | 0.989 | 0.983 | 0.986 | 2.96 | 42.65 |
| EfficientNet-B0, frozen | 0.916 | 0.921 | 0.914 | 0.914 | 9.21 | 15.33 |
| ResNet18, frozen | 0.867 | 0.898 | 0.864 | 0.867 | 3.70 | 42.65 |
| MobileNetV3-Small, frozen | 0.843 | 0.898 | 0.839 | 0.853 | 5.71 | 5.83 |
| Custom CNN | 0.430 | 0.314 | 0.406 | 0.306 | 0.75 | 0.36 |

Fine-tuned ResNet18 correctly classified 245 of 249 test images. It identified all 21 Medjool test photos correctly. Galaxy accounted for two of the four errors: one Galaxy photo was classified as Sokari and one as Meneifi. The other errors were Sugaey predicted as Meneifi and Shaishe predicted as Sokari.

For a storage-constrained phone, MobileNetV3-Small is a candidate worth benchmarking: it achieved 0.853 macro F1 with 5.83 MiB of weights. Actual phone latency still needs measurement.

## Technologies and how to run

The notebook uses Python, PyTorch, torchvision, KaggleHub, Pillow, pandas, scikit-learn, Matplotlib and Seaborn. The export section uses ONNX and ONNX Runtime.

1. Open the Colab link above and save a working copy to Drive. Select a T4 GPU under Runtime → Change runtime type.
2. Run Steps 1–16 in order to download the images, train the models, compare results and save the selected model as `best_model.pt`.
3. In Step 17, upload three date photos. Each prediction shows the variety and its softmax confidence.
4. Step 18 is an optional local OpenCV webcam demo. For ONNX export in Step 19, set `ONNX_FILE = "date_classifier.onnx"`, run the export and compare PyTorch and ONNX predictions on the same photo. The shared run includes the PyTorch checkpoint save output. An ONNX verification result is still pending.

## Future improvements

Collect more Galaxy, Sokari and Meneifi photos under different lighting and evaluate them on a separate phone-photo test set. In a follow-up experiment, select the architecture using validation macro F1 and reserve the test set for one final evaluation. Benchmark a compact model on a real phone before choosing it for deployment.
