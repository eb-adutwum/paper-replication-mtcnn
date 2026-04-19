"""Non-maximum suppression utilities."""

import torch


def nms(boxes, scores=None, iou_threshold=0.5, mode="union"):
    """
    Perform NMS on xyxy boxes.

    Args:
        boxes (torch.Tensor): Shape [N, 4] or [N, >=5].
            If scores is None and boxes has >=5 columns, column 4 is used as score.
        scores (torch.Tensor | None): Shape [N]. Optional explicit scores.
        iou_threshold (float): IoU threshold for suppression.
        mode (str): "union" (standard IoU) or "min" (MTCNN-style denominator).

    Returns:
        torch.Tensor: Kept indices (int64) into the original input.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    if boxes.dim() != 2:
        raise ValueError("boxes must be 2D with shape [N,4] or [N,>=5].")
    if boxes.shape[1] < 4:
        raise ValueError("boxes must have at least 4 columns for xyxy.")
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("iou_threshold must be in [0, 1].")

    mode = mode.lower()
    if mode not in {"union", "min"}:
        raise ValueError("mode must be either 'union' or 'min'.")

    if scores is None:
        if boxes.shape[1] < 5:
            raise ValueError("scores is None but boxes has no score column at index 4.")
        scores = boxes[:, 4]
    elif scores.dim() != 1 or scores.shape[0] != boxes.shape[0]:
        raise ValueError("scores must be a 1D tensor with length N.")

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1.0).clamp(min=0) * (y2 - y1 + 1.0).clamp(min=0)
    order = torch.argsort(scores, descending=True)

    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)

        if order.numel() == 1:
            break

        rest = order[1:]

        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])

        w = (xx2 - xx1 + 1.0).clamp(min=0)
        h = (yy2 - yy1 + 1.0).clamp(min=0)
        inter = w * h

        if mode == "union":
            denom = areas[i] + areas[rest] - inter
        else:  # mode == "min"
            denom = torch.minimum(areas[i], areas[rest])

        iou = inter / denom.clamp(min=1e-12)
        order = rest[iou <= iou_threshold]

    return torch.stack(keep).to(dtype=torch.long)


def nms_boxes(boxes, iou_threshold=0.5, mode="union"):
    """
    Convenience wrapper: apply NMS and return filtered boxes.

    Args:
        boxes (torch.Tensor): Shape [N, >=5], expects score at column 4.
        iou_threshold (float): IoU threshold for suppression.
        mode (str): "union" or "min".

    Returns:
        torch.Tensor: Filtered boxes in descending score order.
    """
    keep = nms(boxes=boxes, scores=None, iou_threshold=iou_threshold, mode=mode)
    return boxes[keep]
