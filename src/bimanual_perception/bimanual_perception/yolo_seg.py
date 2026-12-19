#!/usr/bin/env python3
"""YOLO-seg (ONNX Runtime) 的纯算法部分：预处理 / 后处理 / 掩码还原。

模型是 ultralytics 导出的 yolo11n-seg ONNX：
    输入   images      float32 [1, 3, 640, 640]   (letterbox 后的 RGB, 0~1)
    输出1  output0     float32 [1, 4+nc+32, N]   cx,cy,w,h + nc 个类别分数 + 32 个掩码系数
    输出2  output1     float32 [1, 32, 160, 160]  掩码原型（proto）
后处理：置信度过滤 -> 类别内 NMS -> 掩码 = sigmoid(系数 @ proto) -> 裁到框里 -> 放大回原图。
"""

import cv2
import numpy as np

LETTERBOX_VALUE = 114


def letterbox(image, new_size=640):
    """等比缩放 + 居中补灰边。返回 (结果图, (scale, pad_x, pad_y))。"""
    h, w = image.shape[:2]
    scale = min(new_size / w, new_size / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), LETTERBOX_VALUE, dtype=np.uint8)
    pad_x = (new_size - new_w) // 2
    pad_y = (new_size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, (scale, pad_x, pad_y)


def xywh_to_xyxy(boxes):
    out = boxes.copy()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def nms_per_class(boxes_xyxy, scores, class_ids, iou_threshold):
    """按类别做 NMS，返回保留下来的下标。"""
    keep = []
    for cls in np.unique(class_ids):
        idx = np.nonzero(class_ids == cls)[0]
        boxes = boxes_xyxy[idx]
        sc = scores[idx]
        order = sc.argsort()[::-1]
        while order.size > 0:
            i = order[0]
            keep.append(int(idx[i]))
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            iou = inter / np.clip(area_i + area_r - inter, 1e-9, None)
            order = rest[iou <= iou_threshold]
    return np.array(sorted(keep), dtype=np.int64)


class YoloSegOnnx:
    """加载 ONNX 模型 + 推理 + 后处理。不依赖 ultralytics / torch。"""

    def __init__(self, model_path, input_size=640, num_threads=4):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(num_threads)
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_size = int(input_size)
        self.num_classes = None

    def infer(self, bgr, confidence_threshold=0.5, iou_threshold=0.5,
              mask_threshold=0.5, max_detections=20):
        """一张 BGR 图 -> 检测结果列表（坐标为原图像素）。

        每个元素: {'class_id', 'score', 'bbox': (x0, y0, x1, y1), 'mask': bool[H, W]}
        """
        h, w = bgr.shape[:2]
        canvas, (scale, pad_x, pad_y) = letterbox(bgr, self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

        outputs = self.session.run(self.output_names, {self.input_name: blob})
        pred, proto = outputs[0], outputs[1]
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T                      # -> (N, 4 + nc + 32)
        n, channels = pred.shape
        if self.num_classes is None:
            self.num_classes = channels - 4 - 32

        boxes = pred[:, :4]
        scores = pred[:, 4:4 + self.num_classes]
        coef = pred[:, 4 + self.num_classes:]

        class_ids = scores.argmax(axis=1)
        confidences = scores.max(axis=1)
        keep = confidences >= confidence_threshold
        if not np.any(keep):
            return []
        boxes, confidences, class_ids, coef = (
            boxes[keep], confidences[keep], class_ids[keep], coef[keep])

        boxes_xyxy = xywh_to_xyxy(boxes)
        keep_idx = nms_per_class(boxes_xyxy, confidences, class_ids, iou_threshold)[:max_detections]

        proto = proto[0] if proto.ndim == 4 else proto          # (32, mh, mw)
        mh, mw = proto.shape[1], proto.shape[2]
        proto_flat = proto.reshape(proto.shape[0], -1)

        detections = []
        for index in keep_idx:
            x0, y0, x1, y1 = boxes_xyxy[index]
            # letterbox 坐标 -> 原图坐标
            x0 = int(np.clip((x0 - pad_x) / scale, 0, w - 1))
            y0 = int(np.clip((y0 - pad_y) / scale, 0, h - 1))
            x1 = int(np.clip((x1 - pad_x) / scale, 0, w))
            y1 = int(np.clip((y1 - pad_y) / scale, 0, h))
            if x1 <= x0 or y1 <= y0:
                continue

            # 掩码 = sigmoid(系数 @ proto)，先按 letterbox 尺度还原，再裁到 bbox
            mask_logit = coef[index] @ proto_flat
            mask_logit = mask_logit.reshape(mh, mw)
            mask_up = cv2.resize(mask_logit, (self.input_size, self.input_size),
                                 interpolation=cv2.INTER_LINEAR)
            mask_prob = 1.0 / (1.0 + np.exp(-mask_up))
            bx0 = int(np.clip(boxes_xyxy[index][0], 0, self.input_size))
            by0 = int(np.clip(boxes_xyxy[index][1], 0, self.input_size))
            bx1 = int(np.clip(boxes_xyxy[index][2], 0, self.input_size))
            by1 = int(np.clip(boxes_xyxy[index][3], 0, self.input_size))
            full = np.zeros((self.input_size, self.input_size), dtype=bool)
            full[by0:by1, bx0:bx1] = mask_prob[by0:by1, bx0:bx1] > mask_threshold
            # 去掉补边 -> 变回缩放后的图 -> 放大回原图
            inner = full[pad_y:pad_y + int(round(h * scale)), pad_x:pad_x + int(round(w * scale))]
            mask = cv2.resize(inner.astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST).astype(bool)

            detections.append(dict(
                class_id=int(class_ids[index]),
                score=float(confidences[index]),
                bbox=(x0, y0, x1, y1),
                mask=mask,
            ))
        return detections