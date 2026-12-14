"""Dataset and supervision conventions for the HRC benchmark."""

TAG = "dataset_v3_causal_20260815_n214_5d136a34"
CACHE = "clip_vit_b32_openai_5hz_device_time_v2"
SCHEMA = "aria_joint_native_rgb_v1"
PHASES = ("continue", "fetch", "handover")
OBJECT_IDS = tuple(range(6, 15))
STEP_NS = 100_000_000
WINDOW = 20
RGB_DIM = 512
SENSORS = (
    "gaze_u",
    "gaze_v",
    "gaze_valid",
    "gaze_table_fallback",
    *(f"device_robot_{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw")),
    "device_robot_valid",
    *(
        f"{hand}_{k}"
        for hand in ("left", "right")
        for k in (
            "confidence",
            "u",
            "v",
            "uv_valid",
            "x",
            "y",
            "z",
            "qx",
            "qy",
            "qz",
            "qw",
            "robot_valid",
        )
    ),
)

FEATURES = ("rgb", "rgb_valid", "sensor", "candidates")
SPLITS = ("train", "validation", "test")
COHORT_SHA = "de185a9045dc250c6cb493a501249b8c22b64772e9366c999f70010a6a56a133"
