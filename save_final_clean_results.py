import cv2
import os
import numpy as np

# ================= PATHS =================
input_path = r"D:\Datasets\dataset\baseline\pedestrians\input"
gt_path = r"D:\Datasets\dataset\baseline\pedestrians\groundtruth"
output_path = r"D:\INTERN\UOH\work\cdnet_tracking\results_images_2"

os.makedirs(output_path, exist_ok=True)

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


def create_tracker(name):
    if name == "MOSSE":
        return cv2.legacy.TrackerMOSSE_create()
    elif name == "KCF":
        return cv2.TrackerKCF_create()
    elif name == "CSRT":
        return cv2.TrackerCSRT_create()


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


# ================= TRACKERS =================
tracker_types = ["MOSSE", "KCF", "CSRT", "CAMSHIFT"]

for tracker_type in tracker_types:

    print("\n==========", tracker_type, "==========")

    trackers = []
    prev_boxes = []
    initialized = False

    ious = []
    center_errors = []
    TP = FP = FN = 0

    # 🔥 ONLY REQUIRED FRAMES
    for frame_id in [563, 565, 575]:

        frame = cv2.imread(os.path.join(input_path, f"in{frame_id:06d}.jpg"))
        gt = cv2.imread(os.path.join(gt_path, f"gt{frame_id:06d}.png"))

        gt_boxes = get_all_boxes(gt)

        # ---------- INIT ----------
        if not initialized and len(gt_boxes) >= 2:

            trackers = []
            prev_boxes = []

            for box in gt_boxes[:2]:
                x, y, w, h = box

                if tracker_type != "CAMSHIFT":
                    trk = create_tracker(tracker_type)
                    trk.init(frame, (x, y, w, h))
                    trackers.append(trk)
                else:
                    roi = frame[y:y+h, x:x+w]
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

                    mask = cv2.inRange(
                        hsv,
                        np.array((0., 60., 32.)),
                        np.array((180., 255., 255.))
                    )

                    hist = cv2.calcHist([hsv], [0], mask, [180], [0, 180])
                    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)

                    trackers.append({"window": (x, y, w, h), "hist": hist})

                prev_boxes.append((x, y, w, h))

            initialized = True

        # ---------- UPDATE ----------
        tracked_boxes = []

        if frame_id == 563:
            tracked_boxes = prev_boxes.copy()

        else:

            if tracker_type == "CAMSHIFT":

                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

                for i, trk in enumerate(trackers):

                    dst = cv2.calcBackProject(
                        [hsv], [0], trk["hist"], [0, 180], 1
                    )

                    ret, window = cv2.CamShift(
                        dst,
                        trk["window"],
                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
                    )

                    trk["window"] = window

                    pts = cv2.boxPoints(ret)
                    pts = np.intp(pts)

                    x, y, w, h = cv2.boundingRect(pts)

                    tracked_boxes.append((x, y, w, h))
                    prev_boxes[i] = (x, y, w, h)

            else:

                for i, trk in enumerate(trackers):

                    success, box = trk.update(frame)

                    if success:
                        box = tuple(map(int, box))
                        tracked_boxes.append(box)
                        prev_boxes[i] = box
                    else:
                        # ✅ ONLY PREVIOUS (correct tracking logic)
                        tracked_boxes.append(prev_boxes[i])

        # ---------- METRICS ----------
        matched = set()

        for g in gt_boxes:
            best_iou = 0
            best_idx = -1

            for i, p in enumerate(tracked_boxes):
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
                center_errors.append(center_error(g, tracked_boxes[best_idx]))
            else:
                FN += 1

        FP += len(tracked_boxes) - len(matched)

        # ---------- DRAW ----------
        for (x, y, w, h) in tracked_boxes:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

        for (x, y, w, h) in gt_boxes:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # ---------- SAVE ----------
        save_name = f"{tracker_type}_frame{frame_id}.png"
        cv2.imwrite(os.path.join(output_path, save_name), frame)

    # ---------- FINAL RESULTS ----------
    precision = TP/(TP+FP) if (TP+FP)>0 else 0
    recall = TP/(TP+FN) if (TP+FN)>0 else 0
    f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0

    print("IoU:", np.mean(ious) if len(ious)>0 else 0)
    print("CenterErr:", np.mean(center_errors) if len(center_errors)>0 else 0)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("Saved:", tracker_type)