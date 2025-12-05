import cv2
import numpy as np
import torch
from numba import njit, prange

color_field = None
velocity_field = None
device = "mps" if torch.backends.mps.is_available() else "cpu"


@njit(parallel=True, fastmath=True)
def advect_field(color_field, vx, vy, advect_strength):
    h, w, c = color_field.shape
    result = np.zeros_like(color_field)
    for y in prange(h):
        for x in range(w):
            nx = int(np.clip(x - vx[y, x] * advect_strength, 0, w - 1))
            ny = int(np.clip(y - vy[y, x] * advect_strength, 0, h - 1))
            result[y, x] = color_field[ny, nx]
    return result


def flow_fluid(base, flow, mag,
               inject_scale=5.0,
               advect_strength=0.5,
               diffusion=0.80,   # less smearing
               fade=0.90):       # much faster fade
    """
    Parallelized Fluid Emulsion effect:
    - Uses Numba on CPU
    - Automatically switches to PyTorch+MPS if available
    """
    global color_field, velocity_field, device
    h, w, _ = base.shape

    if color_field is None or color_field.shape != base.shape:
        color_field = np.zeros_like(base, dtype=np.float32)
    if velocity_field is None or velocity_field.shape != flow.shape:
        velocity_field = np.zeros_like(flow, dtype=np.float32)

    # --- Smooth velocity ---
    velocity_field = cv2.addWeighted(velocity_field, 0.9, flow, 0.1, 0)
    vx, vy = velocity_field[..., 0], velocity_field[..., 1]

    # --- Advect (CPU or GPU) ---
    if device == "mps":  # Apple GPU path
        cf = torch.from_numpy(color_field).to(device)
        vx_t = torch.from_numpy(vx).to(device)
        vy_t = torch.from_numpy(vy).to(device)

        # shift coordinates using grid_sample
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        xx = xx.to(device).float() - advect_strength * vx_t
        yy = yy.to(device).float() - advect_strength * vy_t
        grid = torch.stack((xx / (w - 1) * 2 - 1, yy / (h - 1) * 2 - 1), dim=-1)
        advected = torch.nn.functional.grid_sample(
            cf.permute(2, 0, 1).unsqueeze(0),
            grid.unsqueeze(0),
            mode='bilinear',
            padding_mode='reflection',
            align_corners=True
        )[0].permute(1, 2, 0)
        advected = advected.cpu().numpy()
    else:  # multicore CPU path
        advected = advect_field(color_field, vx, vy, advect_strength)

    # --- Inject dye ---
    inject_mask = np.clip(mag / inject_scale, 0, 1)
    hsv = np.zeros_like(base, dtype=np.float32)
    hsv[..., 0] = (np.arctan2(flow[..., 1], flow[..., 0]) * 90 / np.pi + 90) % 180
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * 8, 0, 255)
    dye = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    advected += dye * inject_mask[..., None]

    # --- Diffuse & fade ---
    advected = cv2.GaussianBlur(advected, (0, 0), 1)
    color_field = advected * diffusion
    color_field *= fade
    color_field *= 0.90  # extra fade to eliminate trails

    return np.clip(color_field, 0, 255).astype(np.uint8)
