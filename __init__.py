from .nodes import ShiftClockSampler

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "ShiftClockSampler": ShiftClockSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ShiftClockSampler": "Shift Clock Sampler",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
