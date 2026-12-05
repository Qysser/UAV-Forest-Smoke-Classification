# UAV forest smoke classification

MobileNetV3-Small pilot for classifying UAV photographs on a ground-station laptop. The included checkpoint was trained on ten smoke and ten smoke-free images. Two additional images were correctly classified in the pilot. The held-out site experiment and the comparison of class weights are pending.

From the project directory, run the predictor using the Python environment containing PyTorch, torchvision and Pillow:

    python predict.py "path/to/photo.jpg"

The output is smoke or no_smoke. The report directory contains the available working draft. The CSV files document the label inventory and the five images flagged for review. Dataset: https://doi.org/10.23729/fd-72c6cf74-b8eb-3687-860d-bf93a1ab94c9
