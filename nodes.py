from .shift_clock import (
    DEFAULT_SHIFT_AUDIO,
    DEFAULT_SHIFT_VIDEO,
    INTEGRATORS,
    make_shift_clock_sampler,
    model_uses_raw_audio_velocity,
    patch_shift_clock_sampling,
)
from comfy.samplers import KSampler, sampler_object


SAMPLING_MODES = ("dual_clock", "comfy_native")
NATIVE_SAMPLERS = tuple(KSampler.SAMPLERS)


class ShiftClockSampler:
    """Choose Shift Clock dual-axis sampling or an unmodified native Comfy sampler."""

    CATEGORY = "sampling/custom_sampling/samplers"
    RETURN_TYPES = ("MODEL", "SAMPLER")
    RETURN_NAMES = ("model", "sampler")
    FUNCTION = "apply"
    DESCRIPTION = (
        "Shift Clock Sampler for MiniMax-H3. Video and audio keep their own flow "
        "shifts in dual-clock mode. Native mode returns the original model plus Comfy's "
        "normal sampler. Connect the model output to BasicGuider and BasicScheduler, "
        "and the sampler output to SamplerCustomAdvanced."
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
                "integrator": (list(NATIVE_SAMPLERS), {"default": "euler"}),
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
            },
            "optional": {
                "sampling_mode": (
                    list(SAMPLING_MODES),
                    {
                        "default": "dual_clock",
                        "tooltip": (
                            "dual_clock uses separate video/audio clocks. comfy_native "
                            "returns the unmodified model and Comfy's stock sampler."
                        ),
                    },
                ),
            },
        }

    def apply(self, model, integrator, shift_video, shift_audio, sampling_mode="dual_clock"):
        if sampling_mode == "comfy_native":
            return (model, sampler_object(integrator))
        if sampling_mode != "dual_clock":
            raise ValueError(
                f"Unknown sampling mode {sampling_mode!r}; expected one of {', '.join(SAMPLING_MODES)}."
            )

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
