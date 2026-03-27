import cv2
import numpy as np
import os

# ================= PATHS =================
input_path = r"D:\Datasets\dataset\baseline\pedestrians\input"
gt_path = r"D:\Datasets\dataset\baseline\pedestrians\groundtruth"
output_path = r"D:\INTERN\UOH\work\cdnet_tracking\results_images_2"

os.makedirs(output_path, exist_ok=True)

frames_to_save = [563, 565, 575]

# ================= YOLO =================
net = cv2.dnn.readNet("yolov4.weights", "yolov4.cfg")

with open("coco.names") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# ================= FUNCTIONS =================
def get_all_boxes(mask):
    gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 100:
            boxes.append(cv2.boundingRect(cnt))

    return boxes


def detect_all_persons(frame):
    h, w = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, 1/255, (416, 416), swapRB=True)
    net.setInput(blob)

    outs = net.forward(output_layers)

    boxes = []

    for out in outs:
        for det in out:
            scores = det[5:]
            cid = np.argmax(scores)
            conf = scores[cid]

            if conf > 0.5 and classes[cid] == "person":

                cx = int(det[0] * w)
                cy = int(det[1] * h)
                bw = int(det[2] * w)
                bh = int(det[3] * h)

                x = int(cx - bw / 2)
                y = int(cy - bh / 2)

                boxes.append((x, y, bw, bh))

    return boxes


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])

    inter = max(0, xB-xA) * max(0, yB-yA)
    union = boxA[2]*boxA[3] + boxB[2]*boxB[3] - inter

    return inter/union if union > 0 else 0


def center_error(a, b):
    cx1 = a[0] + a[2]/2
    cy1 = a[1] + a[3]/2
    cx2 = b[0] + b[2]/2
    cy2 = b[1] + b[3]/2

    return ((cx1-cx2)**2 + (cy1-cy2)**2)**0.5


# ================= METRICS =================
ious = []
center_errors = []
TP = FP = FN = 0

# ================= MAIN =================
for frame_id in range(550, 580):

    frame = cv2.imread(os.path.join(input_path, f"in{frame_id:06d}.jpg"))
    gt = cv2.imread(os.path.join(gt_path, f"gt{frame_id:06d}.png"))

    gt_boxes = get_all_boxes(gt)
    yolo_boxes = detect_all_persons(frame)

    # ---------- METRICS ----------
    matched = set()

    for g in gt_boxes:
        best_iou = 0
        best_idx = -1

        for i, p in enumerate(yolo_boxes):
            if i in matched:
                continue

            score = iou(g, p)
            if score > best_iou:
                best_iou = score
                best_idx = i

        if best_iou > 0.5:
            TP += 1
            matched.add(best_idx)
            ious.append(best_iou)
            center_errors.append(center_error(g, yolo_boxes[best_idx]))
        else:
            FN += 1

    FP += len(yolo_boxes) - len(matched)

    # ---------- SAVE SELECTED FRAMES ----------
    if frame_id in frames_to_save:

        vis = frame.copy()

        # GREEN = GT
        for (x, y, w, h) in gt_boxes:
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # RED = YOLO (MSA)
        for (x, y, w, h) in yolo_boxes:
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 0, 255), 2)

        save_name = f"YOLO_MSA_frame{frame_id}.png"
        cv2.imwrite(os.path.join(output_path, save_name), vis)

        print("Saved:", frame_id)

# ================= FINAL RESULTS =================
precision = TP/(TP+FP) if (TP+FP)>0 else 0
recall = TP/(TP+FN) if (TP+FN)>0 else 0
f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0

print("\n========== MSA (YOLO) RESULTS ==========")
print("Mean IoU:", np.mean(ious) if len(ious)>0 else 0)
print("Mean Center Error:", np.mean(center_errors) if len(center_errors)>0 else 0)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)