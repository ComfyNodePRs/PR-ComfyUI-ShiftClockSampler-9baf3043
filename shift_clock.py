"""Shift Clock: dual-clock / dual-axis sampling for MiniMax-H3.

Video and audio share one DiT but run on different rectified-flow shifts.
This module disables native ModelSamplingAV audio carry (audio_scale=1.0) and
integrates each packed stream on its own sigma clock.
"""

from __future__ import annotations

import logging
import math
from typing import Callable

import torch

import comfy.model_sampling
import comfy.samplers

try:
    from comfy.utils import model_trange as trange
except ImportError:
    from tqdm.auto import trange

try:
    from comfy.ldm.minimax.model import time_shift_sigma as _comfy_time_shift_sigma
except ImportError:
    _comfy_time_shift_sigma = None


MAX_WRAPPER_DEPTH = 8
DEFAULT_SHIFT_VIDEO = 12.0
DEFAULT_SHIFT_AUDIO = 3.0
INTEGRATORS = ("euler", "res_multistep")


def time_shift_sigma(sigma, from_shift: float, to_shift: float):
    """Map a sigma on `from_shift` onto the equivalent `to_shift` clock."""
    if _comfy_time_shift_sigma is not None:
        return _comfy_time_shift_sigma(sigma, from_shift, to_shift)
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def time_shift_slope(sigma, from_shift: float, to_shift: float):
    """d(sigma_to)/d(sigma_from). Used only on the legacy slope-scaled protocol."""
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    numerator = to_shift * (1.0 + (from_shift - 1.0) * base) ** 2
    denominator = from_shift * (1.0 + (to_shift - 1.0) * base) ** 2
    return numerator / denominator


def model_uses_raw_audio_velocity(model) -> bool:
    """True on ComfyUI builds where MiniMaxH3.audio_scale exists (FLOW_AV)."""
    seen = set()
    current = model
    for _ in range(MAX_WRAPPER_DEPTH):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        if callable(getattr(current, "audio_scale", None)):
            return True
        current = getattr(current, "model", None) or getattr(current, "inner_model", None)
    return False


class ShiftClockSampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    """Video shift drives the scheduler; audio_scale stays 1 so carry is off."""

    def __init__(self, model_config=None):
        super().__init__(model_config)
        self.audio_shift = None

    def set_parameters(self, shift=1.0, audio_shift=None, timesteps=1000, multiplier=1000):
        self.audio_shift = audio_shift
        super().set_parameters(shift=shift, timesteps=timesteps, multiplier=multiplier)

    @property
    def audio_scale(self):
        return 1.0


if hasattr(comfy.model_sampling, "ModelSamplingAV"):
    class ShiftClockSamplingAV(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
        @property
        def audio_scale(self):
            return 1.0
else:
    ShiftClockSamplingAV = None


def patch_shift_clock_sampling(model, shift_video: float, shift_audio: float):
    """Clone the H3 model and disable native audio carry."""
    patched = model.clone()
    original = patched.get_model_object("model_sampling")
    config = getattr(getattr(patched, "model", None), "model_config", None)

    if ShiftClockSamplingAV is not None:
        sampling = ShiftClockSamplingAV(config)
        sampling.set_parameters(shift=shift_video, audio_shift=shift_audio)
    else:
        sampling = ShiftClockSampling(config)
        sampling.set_parameters(shift=shift_video, audio_shift=shift_audio)

    if hasattr(original, "noise_scale"):
        sampling.set_noise_scale(original.noise_scale)
    patched.add_object_patch("model_sampling", sampling)

    options = patched.model_options.get("transformer_options", {}).copy()
    options["minimax_h3_sigma_shift_video"] = float(shift_video)
    options["minimax_h3_sigma_shift_audio"] = float(shift_audio)
    patched.model_options["transformer_options"] = options
    return patched


def get_av_latent_shapes(model, extra_args=None):
    """Packed video/audio shapes from guider conds or model_options."""
    extra_args = extra_args or {}
    options = extra_args.get("model_options") or {}
    shapes = options.get("minimax_latent_shapes")
    parsed = _parse_shapes(shapes)
    if parsed is not None:
        return parsed

    inspected = []
    seen = set()
    current = model
    for _ in range(MAX_WRAPPER_DEPTH):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        inspected.append(type(current).__name__)
        conds = getattr(current, "conds", None)
        if isinstance(conds, dict):
            for group in conds.values():
                if not isinstance(group, (list, tuple)):
                    continue
                for cond in group:
                    if not isinstance(cond, dict):
                        continue
                    model_conds = cond.get("model_conds")
                    if not isinstance(model_conds, dict):
                        continue
                    shape_cond = model_conds.get("latent_shapes")
                    parsed = _parse_shapes(getattr(shape_cond, "cond", shape_cond))
                    if parsed is not None:
                        return parsed
        current = getattr(current, "inner_model", None)

    raise ValueError(
        "Shift Clock sampling could not find packed MiniMax-H3 video/audio latent "
        "shapes. Connect this sampler to SamplerCustomAdvanced with an H3 AV latent. "
        "Inspected: " + " -> ".join(inspected or [type(model).__name__])
    )


def _parse_shapes(shapes):
    if not isinstance(shapes, (list, tuple)) or len(shapes) < 1:
        return None
    try:
        parsed = [tuple(int(dim) for dim in shape) for shape in shapes]
    except (TypeError, ValueError):
        return None
    if any(not parsed[i] or any(dim <= 0 for dim in parsed[i]) for i in range(len(parsed))):
        return None
    return parsed


def stream_lengths(x, shapes):
    n_v = math.prod(shapes[0][1:])
    if len(shapes) > 1:
        n_a = math.prod(shapes[1][1:])
    else:
        n_a = 0
    expected = n_v + n_a
    if x.shape[-1] != expected:
        raise ValueError(
            f"Shift Clock packed latent width {x.shape[-1]} does not match "
            f"latent shapes {shapes} (expected {expected} values)."
        )
    return n_v, n_a


def _scalar(sigma):
    if torch.is_tensor(sigma):
        return sigma.flatten()[0]
    return torch.as_tensor(sigma)


def _blend(sample, denoised, sigma, sigma_next):
    """Official MiniMaxH3Scheduler Euler blend in float32: x_next = r*x + (1-r)*x0."""
    compute = torch.float32 if sample.dtype in (torch.float16, torch.bfloat16) else sample.dtype
    sigma = _scalar(sigma).to(device=sample.device, dtype=compute)
    sigma_next = _scalar(sigma_next).to(device=sample.device, dtype=compute)
    if float(sigma) <= 0.0:
        ratio = sigma.new_zeros(())
    else:
        ratio = sigma_next / sigma
    while ratio.ndim < sample.ndim:
        ratio = ratio.reshape(ratio.shape + (1,) * (sample.ndim - ratio.ndim))
    out = ratio * sample.to(dtype=compute) + (1.0 - ratio) * denoised.to(dtype=compute)
    return out.to(dtype=sample.dtype)


def _audio_x0(x_a, denoised_a, sigma_v, sigma_a, slope, audio_velocity_is_raw: bool):
    """Audio-axis clean estimate from Comfy CONST denoised (video-sigma scaled)."""
    sigma_v = _scalar(sigma_v).to(device=x_a.device, dtype=torch.float32).clamp_min(1e-6)
    sigma_a = _scalar(sigma_a).to(device=x_a.device, dtype=torch.float32)
    slope = _scalar(slope).to(device=x_a.device, dtype=torch.float32)
    v = (x_a.to(torch.float32) - denoised_a.to(torch.float32)) / sigma_v
    if not audio_velocity_is_raw:
        v = v / slope
    x0 = x_a.to(torch.float32) - sigma_a * v
    return x0.to(dtype=x_a.dtype)


def _rebase_partial_audio_start(
    model,
    x,
    sigma_video,
    *,
    n_v: int,
    shift_video: float,
    shift_audio: float,
    audio_mask=None,
):
    """KSAMPLER mixes every stream at sigma_video. Rebuild generated audio at sigma_audio.

    Locked audio (mask==0) must stay on the video-clock mix so later video-clock
    steps and inpaint wrappers see the same start state.
    """
    noise = getattr(model, "noise", None)
    latent_image = getattr(model, "latent_image", None)
    if not isinstance(noise, torch.Tensor) or not isinstance(latent_image, torch.Tensor):
        return x
    if noise.shape != x.shape or latent_image.shape != x.shape:
        return x

    sigma_video = torch.as_tensor(sigma_video, device=x.device, dtype=x.dtype)
    sigma_audio = torch.as_tensor(
        time_shift_sigma(sigma_video, shift_video, shift_audio),
        device=x.device,
        dtype=x.dtype,
    )
    if bool(torch.isclose(sigma_video, sigma_audio, rtol=0.0, atol=1.0e-7).all()):
        return x
    if bool((sigma_video <= 0.0).any()):
        raise ValueError("Shift Clock partial audio restart requires a positive initial sigma.")

    audio_x = x[..., n_v:]
    audio_latent = latent_image[..., n_v:].to(device=x.device, dtype=x.dtype)
    sigma_shape = sigma_video.shape[:1] + (1,) * (audio_x.ndim - 1)
    sigma_video = sigma_video.reshape(sigma_shape)
    sigma_audio = sigma_audio.reshape(sigma_shape)
    scaled_noise = (audio_x - (1.0 - sigma_video) * audio_latent) / sigma_video
    rebased = sigma_audio * scaled_noise + (1.0 - sigma_audio) * audio_latent
    if audio_mask is not None:
        rebased = audio_x + audio_mask.to(device=x.device, dtype=x.dtype) * (rebased - audio_x)
    return torch.cat((x[..., :n_v], rebased), dim=-1)


def _audio_mask(extra_args, n_v, packed):
    denoise_mask = extra_args.get("denoise_mask")
    if denoise_mask is None:
        return None
    if denoise_mask.shape[-1] != packed:
        raise ValueError("Shift Clock denoise mask does not match the packed AV latent.")
    return denoise_mask[..., n_v:]


def sample_shift_clock_euler(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    *,
    shift_video: float,
    shift_audio: float,
    audio_velocity_is_raw: bool = False,
):
    extra_args = {} if extra_args is None else extra_args
    shapes = get_av_latent_shapes(model, extra_args)
    n_v, n_a = stream_lengths(x, shapes)
    audio_mask = _audio_mask(extra_args, n_v, x.shape[-1]) if n_a else None
    x = _rebase_partial_audio_start(
        model, x, sigmas[0], n_v=n_v, shift_video=shift_video, shift_audio=shift_audio,
        audio_mask=audio_mask,
    )
    s_in = x.new_ones([x.shape[0]])

    logging.info(
        "[ShiftClock] euler video_shift=%.4g audio_shift=%.4g steps=%d raw_audio_velocity=%s",
        shift_video, shift_audio, max(0, len(sigmas) - 1), audio_velocity_is_raw,
    )

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma_v, sigma_v_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma_v * s_in, **extra_args)
        x_v, den_v = x[..., :n_v], denoised[..., :n_v]
        x_v_next = _blend(x_v, den_v, sigma_v, sigma_v_next)

        if n_a:
            sigma_a = time_shift_sigma(sigma_v, shift_video, shift_audio)
            sigma_a_next = time_shift_sigma(sigma_v_next, shift_video, shift_audio)
            slope = time_shift_slope(torch.as_tensor(sigma_v).clamp_min(1e-6), shift_video, shift_audio)
            x_a, den_a = x[..., n_v:], denoised[..., n_v:]
            x0_a = _audio_x0(x_a, den_a, sigma_v, sigma_a, slope, audio_velocity_is_raw)
            x_a_own = _blend(x_a, x0_a, sigma_a, sigma_a_next)
            if audio_mask is None:
                x_a_next = x_a_own
            else:
                x_a_video = _blend(x_a, den_a, sigma_v, sigma_v_next)
                x_a_next = x_a_video + audio_mask * (x_a_own - x_a_video)
            x = torch.cat((x_v_next, x_a_next), dim=-1)
            callback_denoised = torch.cat((den_v, x0_a), dim=-1)
        else:
            x = x_v_next
            callback_denoised = den_v

        if callback is not None:
            callback({
                "x": x,
                "i": i,
                "sigma": sigma_v,
                "sigma_hat": sigma_v,
                "denoised": callback_denoised,
            })
    return x


def sample_shift_clock_res_multistep(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    *,
    shift_video: float,
    shift_audio: float,
    audio_velocity_is_raw: bool = False,
):
    extra_args = {} if extra_args is None else extra_args
    shapes = get_av_latent_shapes(model, extra_args)
    n_v, n_a = stream_lengths(x, shapes)
    audio_mask = _audio_mask(extra_args, n_v, x.shape[-1]) if n_a else None
    x = _rebase_partial_audio_start(
        model, x, sigmas[0], n_v=n_v, shift_video=shift_video, shift_audio=shift_audio,
        audio_mask=audio_mask,
    )
    s_in = x.new_ones([x.shape[0]])

    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
    phi1_fn = lambda t: torch.expm1(t) / t
    phi2_fn = lambda t: (phi1_fn(t) - 1.0) / t

    old_denoised_v = None
    old_denoised_a = None
    old_sigma_v = None
    old_sigma_a = None

    logging.info(
        "[ShiftClock] res_multistep video_shift=%.4g audio_shift=%.4g steps=%d raw_audio_velocity=%s",
        shift_video, shift_audio, max(0, len(sigmas) - 1), audio_velocity_is_raw,
    )

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma_v, sigma_v_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma_v * s_in, **extra_args)
        den_v = denoised[..., :n_v]
        x_v = x[..., :n_v]

        if n_a:
            sigma_a = time_shift_sigma(sigma_v, shift_video, shift_audio)
            sigma_a_next = time_shift_sigma(sigma_v_next, shift_video, shift_audio)
            slope = time_shift_slope(torch.as_tensor(sigma_v).clamp_min(1e-6), shift_video, shift_audio)
            x_a = x[..., n_v:]
            den_a = _audio_x0(
                x_a, denoised[..., n_v:], sigma_v, sigma_a, slope, audio_velocity_is_raw,
            )
        else:
            sigma_a = sigma_a_next = None
            den_a = None
            x_a = None

        use_euler = float(_scalar(sigma_v_next)) == 0.0 or old_denoised_v is None
        if use_euler:
            x_v_next = _blend(x_v, den_v, sigma_v, sigma_v_next)
            if n_a:
                x_a_own = _blend(x_a, den_a, sigma_a, sigma_a_next)
        else:
            t = t_fn(_scalar(sigma_v).to(dtype=torch.float32))
            t_old = t_fn(_scalar(old_sigma_v).to(dtype=torch.float32))
            t_next = t_fn(_scalar(sigma_v_next).to(dtype=torch.float32))
            t_prev = t_fn(_scalar(sigmas[i - 1]).to(dtype=torch.float32))
            h = t_next - t
            c2 = (t_prev - t_old) / h
            phi1_val, phi2_val = phi1_fn(-h), phi2_fn(-h)
            b1 = torch.nan_to_num(phi1_val - phi2_val / c2, nan=0.0)
            b2 = torch.nan_to_num(phi2_val / c2, nan=0.0)
            compute = torch.float32 if x_v.dtype in (torch.float16, torch.bfloat16) else x_v.dtype
            x_v_next = (
                sigma_fn(h) * x_v.to(compute) + h * (b1 * den_v.to(compute) + b2 * old_denoised_v.to(compute))
            ).to(x_v.dtype)
            if n_a:
                ta = t_fn(_scalar(sigma_a).to(dtype=torch.float32))
                ta_old = t_fn(_scalar(old_sigma_a).to(dtype=torch.float32))
                ta_next = t_fn(_scalar(sigma_a_next).to(dtype=torch.float32))
                ta_prev = t_fn(
                    _scalar(time_shift_sigma(sigmas[i - 1], shift_video, shift_audio)).to(dtype=torch.float32)
                )
                ha = ta_next - ta
                c2a = (ta_prev - ta_old) / ha
                phi1a, phi2a = phi1_fn(-ha), phi2_fn(-ha)
                b1a = torch.nan_to_num(phi1a - phi2a / c2a, nan=0.0)
                b2a = torch.nan_to_num(phi2a / c2a, nan=0.0)
                x_a_own = (
                    sigma_fn(ha) * x_a.to(compute)
                    + ha * (b1a * den_a.to(compute) + b2a * old_denoised_a.to(compute))
                ).to(x_a.dtype)

        if n_a:
            if audio_mask is None:
                x_a_next = x_a_own
            else:
                x_a_video = _blend(x_a, denoised[..., n_v:], sigma_v, sigma_v_next)
                x_a_next = x_a_video + audio_mask * (x_a_own - x_a_video)
            x = torch.cat((x_v_next, x_a_next), dim=-1)
            callback_denoised = torch.cat((den_v, den_a), dim=-1)
        else:
            x = x_v_next
            callback_denoised = den_v

        old_denoised_v = den_v.clone()
        old_denoised_a = den_a
        old_sigma_v = sigma_v_next
        old_sigma_a = sigma_a_next

        if callback is not None:
            callback({
                "x": x,
                "i": i,
                "sigma": sigma_v,
                "sigma_hat": sigma_v,
                "denoised": callback_denoised,
            })
    return x


_SAMPLERS: dict[str, Callable] = {
    "euler": sample_shift_clock_euler,
    "res_multistep": sample_shift_clock_res_multistep,
}


def make_shift_clock_sampler(
    integrator: str,
    shift_video: float,
    shift_audio: float,
    audio_velocity_is_raw: bool,
):
    if integrator not in _SAMPLERS:
        raise ValueError(
            f"Unknown Shift Clock integrator {integrator!r}; expected one of {', '.join(INTEGRATORS)}."
        )
    sample_fn = _SAMPLERS[integrator]

    def sampler_function(model, x, sigmas, extra_args=None, callback=None, disable=None):
        return sample_fn(
            model,
            x,
            sigmas,
            extra_args=extra_args,
            callback=callback,
            disable=disable,
            shift_video=shift_video,
            shift_audio=shift_audio,
            audio_velocity_is_raw=audio_velocity_is_raw,
        )

    sampler_function.__name__ = f"sample_shift_clock_{integrator}"
    return comfy.samplers.KSAMPLER(sampler_function)
