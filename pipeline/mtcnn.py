import torch

from models import ONet, PNet, RNet
from utils.bounding_box import calibrate_boxes, clip_boxes, convert_to_square, crop_and_resize, generate_boxes
from utils.image_pyramids import build_image_pyramid
from utils.nms import nms, nms_boxes


class MTCNNDetector:
    """
    Full 3-stage MTCNN inference pipeline:
    Stage 1: P-Net proposals
    Stage 2: R-Net refine
    Stage 3: O-Net output + landmarks
    """

    def __init__(self, pnet=None, rnet=None, onet=None, device=None,
                 min_face_size=20.0, factor=0.709, thresholds=(0.6, 0.7, 0.7), nms_thresholds=(0.7, 0.7, 0.7),):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.min_face_size = float(min_face_size)
        self.factor = float(factor)
        self.thresholds = tuple(float(t) for t in thresholds)
        self.nms_thresholds = tuple(float(t) for t in nms_thresholds)

        self.pnet = (pnet or PNet()).to(self.device).eval()
        self.rnet = (rnet or RNet()).to(self.device).eval()
        self.onet = (onet or ONet()).to(self.device).eval()

    def load_weights(self, pnet_path=None, rnet_path=None, onet_path=None, strict=True):
        if pnet_path is not None:
            state = torch.load(pnet_path, map_location=self.device)
            self.pnet.load_state_dict(state, strict=strict)
        if rnet_path is not None:
            state = torch.load(rnet_path, map_location=self.device)
            self.rnet.load_state_dict(state, strict=strict)
        if onet_path is not None:
            state = torch.load(onet_path, map_location=self.device)
            self.onet.load_state_dict(state, strict=strict)
        return self

    def _prepare_image(self, image):
        if not torch.is_tensor(image):
            raise ValueError("image must be a torch.Tensor with shape [3,H,W] or [1,3,H,W].")
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.dim() != 4 or image.shape[0] != 1 or image.shape[1] != 3:
            raise ValueError("image must be [3,H,W] or [1,3,H,W].")

        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        else:
            image = image.float()
        return image.to(self.device)

    def _stage1(self, image):
        pyramid, scales = build_image_pyramid(
            image=image,
            min_face_size=self.min_face_size,
            factor=self.factor,
            min_detection_size=12,
        )

        all_boxes = []
        with torch.no_grad():
            for scaled_img, scale in zip(pyramid, scales):
                cls_map, bbox_map, _ = self.pnet(scaled_img.to(self.device))
                boxes = generate_boxes(
                    cls_map=cls_map,
                    bbox_map=bbox_map,
                    stride=2,
                    cell_size=12,
                    threshold=self.thresholds[0],
                )
                if boxes.numel() == 0:
                    continue

                boxes[:, 0:4] = boxes[:, 0:4] / scale
                boxes = nms_boxes(boxes, iou_threshold=self.nms_thresholds[0], mode="union")
                all_boxes.append(boxes)

        if not all_boxes:
            return torch.empty((0, 5), dtype=image.dtype, device=self.device)

        boxes = torch.cat(all_boxes, dim=0)
        boxes = nms_boxes(boxes, iou_threshold=self.nms_thresholds[0], mode="union")
        boxes = calibrate_boxes(boxes, boxes[:, 5:9])
        boxes = convert_to_square(boxes)
        boxes = clip_boxes(boxes, image_height=image.shape[2], image_width=image.shape[3])
        return boxes[:, 0:5]

    def _stage2(self, image, boxes):
        if boxes.numel() == 0:
            return torch.empty((0, 5), dtype=image.dtype, device=self.device)

        boxes = convert_to_square(boxes)
        boxes = clip_boxes(boxes, image_height=image.shape[2], image_width=image.shape[3])
        patches = crop_and_resize(image, boxes[:, 0:4], size=24)

        with torch.no_grad():
            cls, bbox, _ = self.rnet(patches)

        scores = cls[:, 0]
        keep = scores > self.thresholds[1]
        if keep.sum() == 0:
            return torch.empty((0, 5), dtype=image.dtype, device=self.device)

        boxes = boxes[keep]
        scores = scores[keep]
        bbox = bbox[keep]

        boxes[:, 4] = scores
        boxes = calibrate_boxes(boxes, bbox)
        boxes = convert_to_square(boxes)
        boxes = clip_boxes(boxes, image_height=image.shape[2], image_width=image.shape[3])
        boxes = nms_boxes(boxes, iou_threshold=self.nms_thresholds[1], mode="union")
        return boxes[:, 0:5]

    def _stage3(self, image, boxes):
        if boxes.numel() == 0:
            empty_boxes = torch.empty((0, 5), dtype=image.dtype, device=self.device)
            empty_landmarks = torch.empty((0, 10), dtype=image.dtype, device=self.device)
            return empty_boxes, empty_landmarks

        boxes = convert_to_square(boxes)
        boxes = clip_boxes(boxes, image_height=image.shape[2], image_width=image.shape[3])
        patches = crop_and_resize(image, boxes[:, 0:4], size=48)

        with torch.no_grad():
            cls, bbox, landmark = self.onet(patches)

        scores = cls[:, 0]
        keep = scores > self.thresholds[2]
        if keep.sum() == 0:
            empty_boxes = torch.empty((0, 5), dtype=image.dtype, device=self.device)
            empty_landmarks = torch.empty((0, 10), dtype=image.dtype, device=self.device)
            return empty_boxes, empty_landmarks

        boxes = boxes[keep]
        scores = scores[keep]
        bbox = bbox[keep]
        landmark = landmark[keep]

        boxes[:, 4] = scores
        boxes = calibrate_boxes(boxes, bbox)
        boxes = clip_boxes(boxes, image_height=image.shape[2], image_width=image.shape[3])

        widths = boxes[:, 2] - boxes[:, 0] + 1.0
        heights = boxes[:, 3] - boxes[:, 1] + 1.0

        landmarks = torch.zeros_like(landmark)
        landmarks[:, 0:5] = boxes[:, 0].unsqueeze(1) + landmark[:, 0:5] * widths.unsqueeze(1)
        landmarks[:, 5:10] = boxes[:, 1].unsqueeze(1) + landmark[:, 5:10] * heights.unsqueeze(1)

        final = torch.cat([boxes, landmarks], dim=1)
        keep = nms(final[:, 0:5], iou_threshold=self.nms_thresholds[2], mode="min")
        final = final[keep]
        return final[:, 0:5], final[:, 5:15]

    def detect(self, image, return_stages=False):
        """
        Run full MTCNN inference.

        Args:
            image: torch.Tensor [3,H,W] or [1,3,H,W]
            return_stages: return stage-1/stage-2 boxes for debugging

        Returns:
            boxes: [N, 5] (x1, y1, x2, y2, score)
            landmarks: [N, 10] (x1..x5, y1..y5)
            optional dict with intermediate stage outputs
        """
        image = self._prepare_image(image)
        stage1_boxes = self._stage1(image)
        stage2_boxes = self._stage2(image, stage1_boxes)
        boxes, landmarks = self._stage3(image, stage2_boxes)

        if return_stages:
            debug = {
                "stage1_boxes": stage1_boxes,
                "stage2_boxes": stage2_boxes,
            }
            return boxes, landmarks, debug
        return boxes, landmarks
