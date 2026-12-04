"""Project classes and how MIO-TCD's 11 classes map onto them."""

CLASSES = ["car", "pickup_truck", "van", "large_truck", "bus", "motorcycle"]

# MIO-TCD folder name -> project class. Classes not listed here are left out.
MIO_TO_PROJECT = {
    "car": "car",
    "pickup_truck": "pickup_truck",
    "work_van": "van",
    "single_unit_truck": "large_truck",
    "articulated_truck": "large_truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
}
LEFT_OUT = ["bicycle", "pedestrian", "non-motorized_vehicle", "background"]
