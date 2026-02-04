import time
import torch
import supervision as sv

from ultralytics import YOLO, SAM


class Object_Detection_and_Segmentation:
    """
    YOLO-World for detection + MobileSAM for segmentation (Ultralytics).

    Expects:
      - image: numpy array (H,W,3) in BGR or RGB OR a PIL Image OR a file path
        (Ultralytics handles these; keep consistent with your pipeline)
    Produces:
      - supervision.Detections with xyxy, confidence, class_id, mask (optional)
    """

    def __init__(self, args, classes, device):
        self.args = args
        self.device = device

        # MobileSAM (Ultralytics) – ensure checkpoint exists in repo root or provide full path.
        self.sam_model = SAM("mobile_sam.pt").to(self.device)

        # YOLO-World – ensure checkpoint exists or provide full path.
        self.yolo_model = YOLO("yolov8l-world.pt").to(self.device)
        self.yolo_model.set_classes(classes)

    def detect(self, image):
        # ---- YOLO detection ----
        with torch.no_grad():
            # Ultralytics returns a list of Results; use predict() for consistency
            results = self.yolo_model.predict(image, conf=0.1, verbose=False)

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            # Empty detections
            return sv.Detections(
                xyxy=torch.zeros((0, 4), dtype=torch.float32).cpu().numpy(),
                confidence=torch.zeros((0,), dtype=torch.float32).cpu().numpy(),
                class_id=torch.zeros((0,), dtype=torch.int64).cpu().numpy(),
                mask=None,
            )

        # xyxy on GPU; keep tensor for SAM bboxes
        xyxy_tensor = r0.boxes.xyxy  # (N,4) torch.Tensor
        xyxy_np = xyxy_tensor.detach().cpu().numpy()

        confidences = r0.boxes.conf.detach().cpu().numpy()
        class_ids = r0.boxes.cls.detach().cpu().numpy().astype(int)

        # Build detections without masks first
        detections = sv.Detections(
            xyxy=xyxy_np,
            confidence=confidences,
            class_id=class_ids,
            mask=None,
        )

        # ---- SAM segmentation (optional) ----
        # Ultralytics SAM returns a list of Results. The masks live in result.masks.data (N,H,W).
        try:
            with torch.no_grad():
                sam_results = self.sam_model.predict(image, bboxes=xyxy_tensor, verbose=False)

            s0 = sam_results[0]
            if getattr(s0, "masks", None) is not None and getattr(s0.masks, "data", None) is not None:
                masks_tensor = s0.masks.data  # (N,H,W) torch.Tensor
                masks_np = masks_tensor.detach().cpu().numpy()

                detections = sv.Detections(
                    xyxy=xyxy_np,
                    confidence=confidences,
                    class_id=class_ids,
                    mask=masks_np,
                )
        except Exception:
            # If SAM fails, return detection-only results
            pass

        return detections
