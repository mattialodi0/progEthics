"""Stable Diffusion XL."""

from .base import DiffusersGenerator

GENERATOR = DiffusersGenerator(
    name="StableDiffusion-XL",
    version="stabilityai/stable-diffusion-xl-base-1.0",
    pipeline="StableDiffusionXLPipeline",
    model_id="stabilityai/stable-diffusion-xl-base-1.0",
    call_kwargs={"num_inference_steps": 30, "guidance_scale": 6.0},
)
