from .shift_clock import (
    DEFAULT_SHIFT_AUDIO,
    DEFAULT_SHIFT_VIDEO,
    INTEGRATORS,
    make_shift_clock_sampler,
    model_uses_raw_audio_velocity,
    patch_shift_clock_sampling,
)


class ShiftClockSampler:
    """Patch H3 so audio is not carried onto the video clock, then sample each stream on its own shift."""

    CATEGORY = "sampling/custom_sampling/samplers"
    RETURN_TYPES = ("MODEL", "SAMPLER")
    RETURN_NAMES = ("model", "sampler")
    FUNCTION = "apply"
    DESCRIPTION = (
        "Shift Clock Sampler for MiniMax-H3. Video and audio keep their own flow "
        "shifts (dual-clock / dual-axis Euler). Connect the model output to BasicGuider "
        "and BasicScheduler, and the sampler output to SamplerCustomAdvanced. Works at "
        "any step count, with or without a Turbo LoRA."
    )
    SEARCH_ALIASES = [
        "dual clock",
        "dual axis",
        "minimax h3 sampler",
        "shift clock",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "integrator": (list(INTEGRATORS), {"default": "euler"}),
                "shift_video": (
                    "FLOAT",
                    {
                        "default": DEFAULT_SHIFT_VIDEO,
                        "min": 0.01,
                        "max": 100.0,
                        "step": 0.01,
                    },
                ),
                "shift_audio": (
                    "FLOAT",
                    {
                        "default": DEFAULT_SHIFT_AUDIO,
                        "min": 0.01,
                        "max": 100.0,
                        "step": 0.01,
                    },
                ),
            }
        }

    def apply(self, model, integrator, shift_video, shift_audio):
        shift_video = float(shift_video)
        shift_audio = float(shift_audio)
        if shift_video <= 0.0 or shift_audio <= 0.0:
            raise ValueError("Shift Clock video and audio shifts must be positive.")

        patched = patch_shift_clock_sampling(model, shift_video, shift_audio)
        sampler = make_shift_clock_sampler(
            integrator=integrator,
            shift_video=shift_video,
            shift_audio=shift_audio,
            audio_velocity_is_raw=model_uses_raw_audio_velocity(patched),
        )
        return (patched, sampler)
