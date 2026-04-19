"""Helpers for mining samples and training R-Net/O-Net."""

import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from utils.bounding_box import calibrate_boxes, clip_boxes, convert_to_square, crop_and_resize, generate_boxes
from utils.image_pyramids import build_image_pyramid
from utils.nms import nms_boxes


def iou_one_to_many(box, boxes):
    """
    IoU between one box [4] and many boxes [N,4].
    """
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float32)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    w = np.maximum(0.0, x2 - x1 + 1.0)
    h = np.maximum(0.0, y2 - y1 + 1.0)
    inter = w * h

    area_box = np.maximum(0.0, box[2] - box[0] + 1.0) * np.maximum(0.0, box[3] - box[1] + 1.0)
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0] + 1.0) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1] + 1.0)
    union = area_box + area_boxes - inter
    return inter / np.maximum(union, 1e-12)


def bbox_target(sample_box, gt_box):
    """
    Regression target from sample box to matched gt box.
    """
    w = sample_box[2] - sample_box[0] + 1.0
    h = sample_box[3] - sample_box[1] + 1.0
    tx1 = (gt_box[0] - sample_box[0]) / max(w, 1e-12)
    ty1 = (gt_box[1] - sample_box[1]) / max(h, 1e-12)
    tx2 = (gt_box[2] - sample_box[2]) / max(w, 1e-12)
    ty2 = (gt_box[3] - sample_box[3]) / max(h, 1e-12)
    return [float(tx1), float(ty1), float(tx2), float(ty2)]


def load_image_tensor(image_path, device):
    """
    Load image as torch tensor [1, 3, H, W] in [0, 1].
    """
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(arr).float().permute(2, 0, 1) / 255.0
    return tensor.unsqueeze(0).to(device), arr.shape[0], arr.shape[1]


def mine_stage1_boxes(
    image,
    pnet,
    min_face_size=20.0,
    factor=0.709,
    threshold=0.6,
    per_scale_nms=0.5,
    stage_nms=0.7,
    topk=1000,
):
    """
    Mine P-Net proposals for one image.
    Returns [N, 5] (xyxy + score).
    """
    pyramid, scales = build_image_pyramid(
        image=image,
        min_face_size=min_face_size,
        factor=factor,
        min_detection_size=12,
    )

    all_boxes = []
    with torch.no_grad():
        for scaled, scale in zip(pyramid, scales):
            cls_map, bbox_map, _ = pnet(scaled)
            boxes = generate_boxes(cls_map, bbox_map, stride=2, cell_size=12, threshold=threshold)
            if boxes.numel() == 0:
                continue

            boxes[:, 0:4] = boxes[:, 0:4] / scale
            boxes = nms_boxes(boxes, iou_threshold=per_scale_nms, mode="union")
            all_boxes.append(boxes)

    if not all_boxes:
        return torch.empty((0, 5), dtype=image.dtype, device=image.device)

    boxes = torch.cat(all_boxes, dim=0)
    boxes = nms_boxes(boxes, iou_threshold=stage_nms, mode="union")
    boxes = calibrate_boxes(boxes, boxes[:, 5:9])
    boxes = convert_to_square(boxes)
    boxes = clip_boxes(boxes, image_height=image.shape[2], image_width=image.shape[3])
    boxes = boxes[:, 0:5]

    if topk is not None and boxes.shape[0] > topk:
        order = torch.argsort(boxes[:, 4], descending=True)
        boxes = boxes[order[:topk]]
    return boxes


def mine_stage2_boxes(
    image,
    pnet,
    rnet,
    min_face_size=20.0,
    factor=0.709,
    pnet_threshold=0.6,
    rnet_threshold=0.7,
    nms_thresh=(0.5, 0.7, 0.7),
    topk=1000,
):
    """
    Mine R-Net refined proposals for one image.
    Returns [N, 5] (xyxy + score).
    """
    stage1 = mine_stage1_boxes(
        image=image,
        pnet=pnet,
        min_face_size=min_face_size,
        factor=factor,
        threshold=pnet_threshold,
        per_scale_nms=nms_thresh[0],
        stage_nms=nms_thresh[1],
        topk=topk,
    )
    if stage1.numel() == 0:
        return stage1

    stage1 = convert_to_square(stage1)
    stage1 = clip_boxes(stage1, image_height=image.shape[2], image_width=image.shape[3])
    patches = crop_and_resize(image, stage1[:, 0:4], size=24)

    with torch.no_grad():
        cls, bbox, _ = rnet(patches)

    scores = cls[:, 0]
    keep = scores > rnet_threshold
    if keep.sum() == 0:
        return torch.empty((0, 5), dtype=image.dtype, device=image.device)

    boxes = stage1[keep]
    boxes[:, 4] = scores[keep]
    boxes = calibrate_boxes(boxes, bbox[keep])
    boxes = convert_to_square(boxes)
    boxes = clip_boxes(boxes, image_height=image.shape[2], image_width=image.shape[3])
    boxes = nms_boxes(boxes, iou_threshold=nms_thresh[2], mode="union")
    boxes = boxes[:, 0:5]

    if topk is not None and boxes.shape[0] > topk:
        order = torch.argsort(boxes[:, 4], descending=True)
        boxes = boxes[order[:topk]]
    return boxes


def random_negative_box(width, height, rng, min_side=12):
    """
    Sample random square box for negative mining.
    """
    max_side = min(width, height)
    if max_side <= min_side:
        side = max_side
    else:
        side = rng.randint(min_side, max_side)

    x1 = rng.randint(0, max(0, width - side))
    y1 = rng.randint(0, max(0, height - side))
    x2 = x1 + side - 1
    y2 = y1 + side - 1
    return [float(x1), float(y1), float(x2), float(y2)]


def mine_training_entries(
    records,
    images_dir,
    stage,
    pnet,
    rnet=None,
    device=None,
    max_records=None,
    min_face_size=20.0,
    factor=0.709,
    pnet_threshold=0.6,
    rnet_threshold=0.7,
    nms_thresh=(0.5, 0.7, 0.7),
    proposal_topk=1000,
    pos_per_image=15,
    part_per_image=15,
    neg_per_image=40,
    random_neg_per_image=10,
    seed=42,
    log_every=100,
    verbose_image_every=10,
):
    """
    Mine training entries for R-Net or O-Net.

    stage:
      "rnet" -> proposals from P-Net
      "onet" -> proposals from P-Net + R-Net

    Returns:
      list of dict entries with keys:
        image_path, box, label, bbox_target, bbox_mask
    """
    stage = stage.lower()
    if stage not in {"rnet", "onet"}:
        raise ValueError("stage must be 'rnet' or 'onet'.")
    if stage == "onet" and rnet is None:
        raise ValueError("rnet must be provided when stage='onet'.")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images_dir = Path(images_dir)
    rng = random.Random(seed)

    work_records = records if max_records is None else records[:max_records]
    entries = []

    for idx, rec in enumerate(work_records):
        image_path = images_dir / rec["image_path"]
        if not image_path.exists():
            if log_every and (idx + 1) % log_every == 0:
                print(f"[mining {stage}] missing image skipped: {image_path}")
            continue

        if verbose_image_every and (idx + 1) % verbose_image_every == 0:
            print(f"[mining {stage}] current image {idx + 1}/{len(work_records)}: {rec['image_path']}")

        try:
            image, h, w = load_image_tensor(image_path, device=device)
            gt = np.asarray(rec.get("boxes", []), dtype=np.float32)

            if stage == "rnet":
                proposals = mine_stage1_boxes(
                    image=image,
                    pnet=pnet,
                    min_face_size=min_face_size,
                    factor=factor,
                    threshold=pnet_threshold,
                    per_scale_nms=nms_thresh[0],
                    stage_nms=nms_thresh[1],
                    topk=proposal_topk,
                )
            else:
                proposals = mine_stage2_boxes(
                    image=image,
                    pnet=pnet,
                    rnet=rnet,
                    min_face_size=min_face_size,
                    factor=factor,
                    pnet_threshold=pnet_threshold,
                    rnet_threshold=rnet_threshold,
                    nms_thresh=nms_thresh,
                    topk=proposal_topk,
                )
        except Exception as exc:
            print(f"[mining {stage}] skipped {rec['image_path']} due to error: {exc}")
            continue

        pos_samples = []
        part_samples = []
        neg_samples = []

        if proposals.numel() > 0 and gt.size > 0:
            prop_np = proposals[:, 0:4].detach().cpu().numpy()
            for b in prop_np:
                overlaps = iou_one_to_many(b, gt)
                if overlaps.size == 0:
                    continue
                max_iou = float(overlaps.max())
                m_idx = int(overlaps.argmax())
                matched_gt = gt[m_idx]

                if max_iou >= 0.65:
                    pos_samples.append(
                        {
                            "image_path": rec["image_path"],
                            "box": [float(v) for v in b.tolist()],
                            "label": 1.0,
                            "bbox_target": bbox_target(b, matched_gt),
                            "bbox_mask": 1.0,
                        }
                    )
                elif 0.4 <= max_iou < 0.65:
                    part_samples.append(
                        {
                            "image_path": rec["image_path"],
                            "box": [float(v) for v in b.tolist()],
                            "label": -1.0,
                            "bbox_target": bbox_target(b, matched_gt),
                            "bbox_mask": 1.0,
                        }
                    )
                elif max_iou < 0.3:
                    neg_samples.append(
                        {
                            "image_path": rec["image_path"],
                            "box": [float(v) for v in b.tolist()],
                            "label": 0.0,
                            "bbox_target": [0.0, 0.0, 0.0, 0.0],
                            "bbox_mask": 0.0,
                        }
                    )

        for _ in range(random_neg_per_image):
            cand = random_negative_box(width=w, height=h, rng=rng, min_side=12)
            if gt.size == 0:
                ok = True
            else:
                ok = float(iou_one_to_many(np.asarray(cand, dtype=np.float32), gt).max()) < 0.3
            if ok:
                neg_samples.append(
                    {
                        "image_path": rec["image_path"],
                        "box": cand,
                        "label": 0.0,
                        "bbox_target": [0.0, 0.0, 0.0, 0.0],
                        "bbox_mask": 0.0,
                    }
                )

        rng.shuffle(pos_samples)
        rng.shuffle(part_samples)
        rng.shuffle(neg_samples)

        entries.extend(pos_samples[:pos_per_image])
        entries.extend(part_samples[:part_per_image])
        entries.extend(neg_samples[:neg_per_image])

        if log_every and (idx + 1) % log_every == 0:
            print(f"[mining {stage}] processed {idx + 1}/{len(work_records)} images, entries={len(entries)}")

    rng.shuffle(entries)
    return entries


class MinedPatchDataset(Dataset):
    """
    Dataset over mined entries, crops from source image at access time.
    """

    def __init__(self, entries, images_dir, patch_size):
        self.entries = entries
        self.images_dir = Path(images_dir)
        self.patch_size = int(patch_size)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        item = self.entries[idx]
        image_path = self.images_dir / item["image_path"]
        image = Image.open(image_path).convert("RGB")
        arr = np.array(image, dtype=np.uint8, copy=True)

        x1, y1, x2, y2 = item["box"]
        x1 = int(np.floor(x1))
        y1 = int(np.floor(y1))
        x2 = int(np.ceil(x2))
        y2 = int(np.ceil(y2))

        x1 = max(0, min(x1, arr.shape[1] - 1))
        y1 = max(0, min(y1, arr.shape[0] - 1))
        x2 = max(0, min(x2, arr.shape[1] - 1))
        y2 = max(0, min(y2, arr.shape[0] - 1))

        if x2 < x1 or y2 < y1:
            patch = np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
        else:
            crop = arr[y1 : y2 + 1, x1 : x2 + 1]
            patch = np.array(
                Image.fromarray(crop).resize((self.patch_size, self.patch_size), Image.BILINEAR),
                dtype=np.uint8,
                copy=True,
            )

        patch = torch.from_numpy(np.ascontiguousarray(patch)).float().permute(2, 0, 1) / 255.0
        return {
            "image": patch,
            "label": torch.tensor(float(item["label"]), dtype=torch.float32),
            "bbox_target": torch.tensor(item["bbox_target"], dtype=torch.float32),
            "bbox_mask": torch.tensor(float(item["bbox_mask"]), dtype=torch.float32),
        }


def train_one_epoch(model, loader, optimizer, device, lambda_bbox=0.5, train_mode=True):
    """
    One epoch for cls+bbox multi-task training.
    """
    bce = nn.BCELoss()
    smooth_l1 = nn.SmoothL1Loss()

    if train_mode:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_cls = 0.0
    total_bbox = 0.0
    total_acc = 0.0
    n = 0

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        bbox_target = batch["bbox_target"].to(device)
        bbox_mask = batch["bbox_mask"].to(device)

        if train_mode:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train_mode):
            cls_pred, bbox_pred, _ = model(images)
            cls_pred = cls_pred.view(-1)
            bbox_pred = bbox_pred.view(-1, 4)

            cls_valid = labels >= 0
            if cls_valid.any():
                cls_loss = bce(cls_pred[cls_valid], labels[cls_valid])
                cls_acc = ((cls_pred[cls_valid] >= 0.5).float() == labels[cls_valid]).float().mean()
            else:
                cls_loss = torch.tensor(0.0, device=device)
                cls_acc = torch.tensor(0.0, device=device)

            reg_valid = bbox_mask > 0
            if reg_valid.any():
                bbox_loss = smooth_l1(bbox_pred[reg_valid], bbox_target[reg_valid])
            else:
                bbox_loss = torch.tensor(0.0, device=device)

            loss = cls_loss + lambda_bbox * bbox_loss

            if train_mode:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item())
        total_cls += float(cls_loss.item())
        total_bbox += float(bbox_loss.item())
        total_acc += float(cls_acc.item())
        n += 1

    return {
        "total": total_loss / max(n, 1),
        "cls": total_cls / max(n, 1),
        "bbox": total_bbox / max(n, 1),
        "acc": total_acc / max(n, 1),
    }
