import json
from pathlib import Path


def fix_model_json(path):
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        model_json = json.load(f)

    layers = model_json["modelTopology"]["model_config"]["config"]["layers"]

    for layer in layers:
        config = layer.get("config", {})

        if layer.get("class_name") == "InputLayer":
            if "batch_shape" in config:
                config["batchInputShape"] = config["batch_shape"]
                del config["batch_shape"]

        activation = config.get("activation")
        if isinstance(activation, dict):
            if activation.get("config") == "softmax_v2":
                config["activation"] = "softmax"

    for group in model_json["weightsManifest"]:
        for weight in group["weights"]:
            weight["name"] = weight["name"].replace("sequential_2/", "")
            weight["name"] = weight["name"].replace("sequential_1/", "")
            weight["name"] = weight["name"].replace("sequential/", "")

    with path.open("w", encoding="utf-8") as f:
        json.dump(model_json, f)

    print(f"Corregido: {path}")


fix_model_json("modelo_denso/model.json")
fix_model_json("modelo_cnn/model.json")