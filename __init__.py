from .nodes import ShiftClockSampler

NODE_CLASS_MAPPINGS = {
    "ShiftClockSampler": ShiftClockSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ShiftClockSampler": "Shift Clock Sampler",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
