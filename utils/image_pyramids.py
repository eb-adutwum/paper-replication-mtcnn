"""Image-pyramid helpers for MTCNN."""

import torch
import torch.nn.functional as F


def compute_scales(image_height, image_width, min_face_size=20.0, min_detection_size=12.0, factor=0.709):
    """
    Compute MTCNN image-pyramid scales for an input image size.

    Args:
        image_height (int): Input image height.
        image_width (int): Input image width.
        min_face_size (float): Minimum face size to detect in original image.
        min_detection_size (float): Minimum detection size for P-Net (typically 12).
        factor (float): Pyramid downscale factor per level.

    Returns:
        list[float]: Ordered list of scales from largest to smallest.
    """
    if min_face_size <= 0 or min_detection_size <= 0:
        raise ValueError("min_face_size and min_detection_size must be > 0.")
    if not (0 < factor < 1):
        raise ValueError("factor must be in (0, 1).")

    m = min_detection_size / float(min_face_size)
    min_side = min(image_height, image_width) * m
    scales = []
    scale = m

    while min_side >= min_detection_size:
        scales.append(scale)
        scale *= factor
        min_side *= factor

    return scales


def resize_with_scale(image, scale, mode="bilinear"):
    """
    Resize tensor image by a scalar factor.

    Args:
        image (torch.Tensor): [C, H, W] or [1, C, H, W].
        scale (float): Resize factor.
        mode (str): Interpolation mode for torch.nn.functional.interpolate.

    Returns:
        torch.Tensor: Resized image in [1, C, H', W'] format.
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.dim() != 4:
        raise ValueError("image must have shape [C,H,W] or [1,C,H,W].")
    if scale <= 0:
        raise ValueError("scale must be > 0.")

    _, _, h, w = image.shape
    out_h = max(1, int(h * scale + 0.5))
    out_w = max(1, int(w * scale + 0.5))

    interp_kwargs = {"mode": mode, "size": (out_h, out_w)}
    if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
        interp_kwargs["align_corners"] = False

    return F.interpolate(image, **interp_kwargs)


def build_image_pyramid(image, min_face_size=20.0, factor=0.709, min_detection_size=12.0, mode="bilinear"):
    """
    Build MTCNN image pyramid from an input image tensor.

    Args:
        image (torch.Tensor): [C, H, W] or [1, C, H, W].
        min_face_size (float): Minimum face size to detect.
        factor (float): Pyramid downscale factor.
        min_detection_size (float): P-Net minimum detection size.
        mode (str): Resize interpolation mode.

    Returns:
        tuple[list[torch.Tensor], list[float]]:
            Pyramid images [1, C, H_i, W_i] and their corresponding scales.
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.dim() != 4:
        raise ValueError("image must have shape [C,H,W] or [1,C,H,W].")
    if image.shape[0] != 1:
        raise ValueError("build_image_pyramid expects batch size of 1.")

    _, _, h, w = image.shape
    scales = compute_scales(
        image_height=h,
        image_width=w,
        min_face_size=min_face_size,
        min_detection_size=min_detection_size,
        factor=factor,
    )
    pyramid = [resize_with_scale(image, scale=s, mode=mode) for s in scales]
    return pyramid, scales
