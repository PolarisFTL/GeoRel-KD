"""Canonical names and annotation IDs. An output channel is zero-based."""
BANDS = ("RGB", "Blue", "Green", "Red", "Red_Edge", "Near_Infrared")
CLASSES = {
    "cad_add": {1: "bus", 2: "car", 3: "truck"},
    "hazydet": {0: "car", 1: "truck", 2: "bus"},
    "ms_awd": {1: "car", 2: "truck"},
}
SPLITS = {
    "cad_add": ("clear", "foggy", "dusty", "lowlight", "real"),
    "hazydet": ("synthetic", "real200"),
    "ms_awd": ("Clear", "Fog-Light", "Fog-Medium", "Fog-Heavy", "Rain-Light",
               "Rain-Medium", "Rain-Heavy", "FogRain-Medium", "FogRain-Heavy"),
}
CONFIGS = {"cad_add": "cad_add_512.yaml", "hazydet": "hazydet_800.yaml",
           "ms_awd": "ms_awd_512_2cls.yaml"}


def check_categories(doc, dataset):
    expected = CLASSES[dataset]
    actual = {c["id"]: c["name"].strip().lower() for c in doc["categories"]}
    if actual != expected or len(doc["categories"]) != len(expected):
        raise ValueError(f"Expected category mapping {expected}, got {actual}")
    return tuple(expected)
