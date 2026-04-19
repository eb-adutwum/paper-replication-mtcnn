
import torch
import torch.nn.functional as F


def generate_boxes(cls_map, bbox_map, stride, cell_size, threshold):
    """
    cls_map:  [1, 1, H, W]
    bbox_map: [1, 4, H, W]
    returns:  [N, 9] = [x1, y1, x2, y2, score, dx1, dy1, dx2, dy2]
    """
    indices = (cls_map > threshold).nonzero(as_tuple=False)
    if indices.numel() == 0:
        return torch.empty((0, 9), dtype=cls_map.dtype, device=cls_map.device)

    y = indices[:, 2].to(dtype=cls_map.dtype)
    x = indices[:, 3].to(dtype=cls_map.dtype)

    scores = cls_map[0, 0, indices[:, 2], indices[:, 3]]
    offsets = bbox_map[0, :, indices[:, 2], indices[:, 3]].T  # [N, 4]

    x1 = x * stride
    y1 = y * stride
    x2 = x1 + cell_size - 1.0
    y2 = y1 + cell_size - 1.0

    return torch.stack(
        [x1, y1, x2, y2, scores, offsets[:, 0], offsets[:, 1], offsets[:, 2], offsets[:, 3]],
        dim=1,
    )

def calibrate_boxes(boxes, offsets):
    """
    boxes:   [N, >=4] (xyxy in first 4 cols)
    offsets: [N, 4] or [4, N]
    """
    if boxes.numel() == 0:
        return boxes

    if offsets.dim() != 2:
        raise ValueError("offsets must be [N,4] or [4,N]")
    if offsets.shape[0] == 4 and offsets.shape[1] != 4:
        offsets = offsets.T
    if offsets.shape[1] != 4 or offsets.shape[0] != boxes.shape[0]:
        raise ValueError("offsets shape must match number of boxes")

    out = boxes.clone()
    w = out[:, 2] - out[:, 0] + 1.0
    h = out[:, 3] - out[:, 1] + 1.0

    out[:, 0] = out[:, 0] + offsets[:, 0] * w
    out[:, 1] = out[:, 1] + offsets[:, 1] * h
    out[:, 2] = out[:, 2] + offsets[:, 2] * w
    out[:, 3] = out[:, 3] + offsets[:, 3] * h
    return out

def convert_to_square(boxes):
    """
    boxes: [N, >=4] (xyxy in first 4 cols)
    """
    if boxes.numel() == 0:
        return boxes

    out = boxes.clone()
    w = out[:, 2] - out[:, 0] + 1.0
    h = out[:, 3] - out[:, 1] + 1.0
    side = torch.maximum(w, h)

    out[:, 0] = out[:, 0] + (w - side) * 0.5
    out[:, 1] = out[:, 1] + (h - side) * 0.5
    out[:, 2] = out[:, 0] + side - 1.0
    out[:, 3] = out[:, 1] + side - 1.0
    return out


def clip_boxes(boxes, image_height, image_width):
    """
    Clip xyxy boxes to image boundaries.

    Args:
        boxes: [N, >=4]
        image_height: image height
        image_width: image width
    """
    if boxes.numel() == 0:
        return boxes

    out = boxes.clone()
    out[:, 0] = out[:, 0].clamp(0, image_width - 1)
    out[:, 1] = out[:, 1].clamp(0, image_height - 1)
    out[:, 2] = out[:, 2].clamp(0, image_width - 1)
    out[:, 3] = out[:, 3].clamp(0, image_height - 1)
    return out


def crop_and_resize(image, boxes, size):
    """
    Crop square/non-square patches from image and resize to fixed size.

    Args:
        image: [3, H, W] or [1, 3, H, W]
        boxes: [N, >=4] in xyxy
        size: output size (int), e.g., 24 for R-Net or 48 for O-Net

    Returns:
        patches: [N, 3, size, size]
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.dim() != 4 or image.shape[0] != 1:
        raise ValueError("image must have shape [3,H,W] or [1,3,H,W].")
    if boxes.dim() != 2 or boxes.shape[1] < 4:
        raise ValueError("boxes must be [N, >=4].")

    n = boxes.shape[0]
    c = image.shape[1]
    h = image.shape[2]
    w = image.shape[3]
    patches = torch.zeros((n, c, size, size), dtype=image.dtype, device=image.device)

    if n == 0:
        return patches

    for i in range(n):
        x1, y1, x2, y2 = boxes[i, :4]
        x1 = int(torch.floor(x1).item())
        y1 = int(torch.floor(y1).item())
        x2 = int(torch.ceil(x2).item())
        y2 = int(torch.ceil(y2).item())

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 < x1 or y2 < y1:
            continue

        patch = image[:, :, y1 : y2 + 1, x1 : x2 + 1]
        patch = F.interpolate(patch, size=(size, size), mode="bilinear", align_corners=False)
        patches[i] = patch[0]

    return patches
