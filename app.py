
import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import subprocess
import imageio_ffmpeg
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Lane & Vehicle Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Smart Lane & Vehicle Detection System")
st.caption("YOLO11 | ByteTrack | Computer Vision | Lane Analysis")

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


# ---------------- LANE DETECTION ----------------

def detect_lanes(frame, old_lanes):
    h, w = frame.shape[:2]

    y_bottom = int(h * 0.98)
    y_top = int(h * 0.58)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    roi = np.array([[
        (int(w * 0.04), h),
        (int(w * 0.38), y_top),
        (int(w * 0.62), y_top),
        (int(w * 0.98), h)
    ]], dtype=np.int32)

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, roi, 255)
    edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=55,
        minLineLength=65,
        maxLineGap=100
    )

    left_candidates = []
    right_candidates = []

    if lines is not None:
        for item in lines:
            # OpenCV may return Hough lines as (N, 1, 4) or (N, 4).
            # Flatten each detected line so both formats are handled safely.
            coordinates = np.asarray(item).reshape(-1)
            if coordinates.size < 4:
                continue

            x1, y1, x2, y2 = map(int, coordinates[:4])

            if abs(y2 - y1) < 20:
                continue

            slope = (x2 - x1) / (y2 - y1)
            length = np.hypot(x2 - x1, y2 - y1)

            bottom_x = x1 + slope * (y_bottom - y1)
            top_x = x1 + slope * (y_top - y1)

            if not (0 <= bottom_x < w and 0 <= top_x < w):
                continue

            if slope < -0.15 and bottom_x < w * 0.65:
                left_candidates.append(
                    (bottom_x, top_x, length)
                )

            elif slope > 0.15 and bottom_x > w * 0.35:
                right_candidates.append(
                    (bottom_x, top_x, length)
                )

    def weighted_average(candidates):
        if not candidates:
            return None

        weights = np.array([c[2] for c in candidates])
        bottom = np.array([c[0] for c in candidates])
        top = np.array([c[1] for c in candidates])

        return (
            int(np.average(bottom, weights=weights)),
            int(np.average(top, weights=weights))
        )

    new_left = weighted_average(left_candidates)
    new_right = weighted_average(right_candidates)

    old_left, old_right = old_lanes

    # Check that boundaries form a realistic lane corridor
    valid = False

    if new_left is not None and new_right is not None:
        bottom_gap = new_right[0] - new_left[0]
        top_gap = new_right[1] - new_left[1]

        valid = (
            w * 0.22 < bottom_gap < w * 0.85
            and w * 0.04 < top_gap < w * 0.55
            and new_left[1] < new_right[1]
        )

    if valid:
        if old_left is not None:
            new_left = (
                int(0.80 * old_left[0] + 0.20 * new_left[0]),
                int(0.80 * old_left[1] + 0.20 * new_left[1])
            )

        if old_right is not None:
            new_right = (
                int(0.80 * old_right[0] + 0.20 * new_right[0]),
                int(0.80 * old_right[1] + 0.20 * new_right[1])
            )

        if (
            new_left[0] >= new_right[0]
            or new_left[1] >= new_right[1]
        ):
            new_left, new_right = old_left, old_right

    else:
        new_left, new_right = old_left, old_right

    # Draw boundaries only when both are available
    if new_left is not None and new_right is not None:

        polygon = np.array([[
            (new_left[0], y_bottom),
            (new_left[1], y_top),
            (new_right[1], y_top),
            (new_right[0], y_bottom)
        ]], dtype=np.int32)

        overlay = frame.copy()
        cv2.fillPoly(overlay, polygon, (0, 160, 0))
        frame = cv2.addWeighted(
            overlay, 0.10, frame, 0.90, 0
        )

        cv2.line(
            frame,
            (new_left[0], y_bottom),
            (new_left[1], y_top),
            (0, 255, 0), 5
        )

        cv2.line(
            frame,
            (new_right[0], y_bottom),
            (new_right[1], y_top),
            (0, 255, 0), 5
        )

        center_bottom = (new_left[0] + new_right[0]) // 2
        center_top = (new_left[1] + new_right[1]) // 2

        cv2.line(
            frame,
            (center_bottom, y_bottom),
            (center_top, y_top),
            (255, 200, 0), 2
        )

    return frame, [new_left, new_right]


# ---------------- LANE CLASSIFICATION ----------------

def get_line_x(line, y, height):
    if line is None:
        return None

    y_bottom = int(height * 0.98)
    y_top = int(height * 0.58)

    ratio = (y - y_top) / (y_bottom - y_top)

    return int(line[1] + ratio * (line[0] - line[1]))


def classify_position(center_x, bottom_y, lanes, height):
    left, right = lanes

    if left is None or right is None:
        return "UNKNOWN"

    left_x = get_line_x(left, bottom_y, height)
    right_x = get_line_x(right, bottom_y, height)

    if left_x is None or right_x is None or left_x >= right_x:
        return "UNKNOWN"

    if center_x < left_x:
        return "LEFT LANE"

    if center_x > right_x:
        return "RIGHT LANE"

    return "CENTER LANE"


# ---------------- LABEL DRAWING ----------------

def draw_vehicle_label(frame, x1, y1, label, occupied):
    h, w = frame.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1

    (tw, th), _ = cv2.getTextSize(
        label, font, scale, thickness
    )

    x = max(0, min(x1, w - tw - 8))
    y = max(th + 8, y1 - 8)

    # Move labels upward to reduce overlap
    for _ in range(8):
        collision = False

        for ox, oy, ow, oh in occupied:
            if (
                x < ox + ow
                and x + tw + 8 > ox
                and y - th - 6 < oy + oh
                and y + 3 > oy
            ):
                collision = True
                break

        if not collision:
            break

        y -= th + 9
        y = max(th + 8, y)

    cv2.rectangle(
        frame,
        (x, y - th - 6),
        (x + tw + 8, y + 3),
        (0, 0, 170),
        -1
    )

    cv2.putText(
        frame,
        label,
        (x + 4, y - 2),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    occupied.append((x, y - th - 6, tw + 8, th + 9))


# ---------------- STREAMLIT ----------------

uploaded = st.file_uploader(
    "Upload road video",
    type=["mp4", "avi", "mov", "mkv"]
)

confidence = st.slider(
    "Detection confidence",
    0.10, 0.90, 0.35, 0.05
)

if uploaded is not None:

    if st.button("🚀 Process Video", type="primary"):

        model = load_model()

        input_file = tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        )
        input_file.write(uploaded.read())
        input_file.close()

        raw_file = tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        )
        raw_file.close()

        final_file = tempfile.NamedTemporaryFile(
            delete=False, suffix=".mp4"
        )
        final_file.close()

        cap = cv2.VideoCapture(input_file.name)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = cv2.VideoWriter(
            raw_file.name,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        previous_lanes = [None, None]

        vehicle_classes = {
            2: "Car",
            3: "Motorcycle",
            5: "Bus",
            7: "Truck"
        }

        unique_vehicles = {}
        lane_counts = {
            "LEFT LANE": 0,
            "CENTER LANE": 0,
            "RIGHT LANE": 0,
            "UNKNOWN": 0
        }

        progress = st.progress(0)
        status = st.empty()
        frame_number = 0

        try:
            while cap.isOpened():

                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                frame, previous_lanes = detect_lanes(
                    frame, previous_lanes
                )

                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=confidence,
                    verbose=False
                )[0]

                occupied_labels = []

                if result.boxes is not None:

                    for i, box in enumerate(result.boxes):

                        class_id = int(box.cls[0].item())

                        if class_id not in vehicle_classes:
                            continue

                        vehicle_type = vehicle_classes[class_id]

                        x1, y1, x2, y2 = map(
                            int, box.xyxy[0].tolist()
                        )

                        center_x = (x1 + x2) // 2
                        bottom_y = y2

                        position = classify_position(
                            center_x,
                            bottom_y,
                            previous_lanes,
                            height
                        )

                        if result.boxes.id is not None:
                            track_id = int(
                                result.boxes.id[i].item()
                            )
                        else:
                            track_id = None

                        if track_id is not None:
                            unique_vehicles[track_id] = vehicle_type

                        label_id = (
                            f"ID {track_id}"
                            if track_id is not None
                            else "Vehicle"
                        )

                        label = (
                            f"{label_id} | {vehicle_type} | {position}"
                        )

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 0, 255),
                            2
                        )

                        draw_vehicle_label(
                            frame,
                            x1,
                            y1,
                            label,
                            occupied_labels
                        )

                        cv2.circle(
                            frame,
                            (center_x, bottom_y),
                            5,
                            (255, 255, 0),
                            -1
                        )

                # Count unique vehicles by class
                class_counts = {
                    name: list(unique_vehicles.values()).count(name)
                    for name in vehicle_classes.values()
                }

                # Video dashboard
                cv2.rectangle(
                    frame, (10, 10), (310, 95),
                    (20, 20, 20), -1
                )

                cv2.putText(
                    frame,
                    "SMART ROAD ANALYSIS",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Unique vehicles: {len(unique_vehicles)}",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "GREEN: LANE BOUNDARIES",
                    (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (0, 255, 0),
                    1
                )

                writer.write(frame)

                if total_frames > 0:
                    progress.progress(
                        min(frame_number / total_frames, 1.0)
                    )

                status.write(
                    f"Processing frame {frame_number} / {total_frames}"
                )

        finally:
            cap.release()
            writer.release()

        status.write("Preparing browser-compatible video...")

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        command = [
            ffmpeg, "-y",
            "-i", raw_file.name,
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            final_file.name
        ]

        conversion = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if conversion.returncode == 0:

            with open(final_file.name, "rb") as f:
                video_bytes = f.read()

            st.success("Video processing completed!")

            st.subheader("📹 Processed Video")
            st.video(video_bytes, format="video/mp4")

            st.download_button(
                "⬇️ Download Processed Video",
                video_bytes,
                "smart_road_detection.mp4",
                "video/mp4"
            )

            st.subheader("📊 Detection Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Unique vehicles", len(unique_vehicles))
            c2.metric("Cars", class_counts["Car"])
            c3.metric("Motorcycles", class_counts["Motorcycle"])
            c4.metric(
                "Buses + Trucks",
                class_counts["Bus"] + class_counts["Truck"]
            )

            st.bar_chart(class_counts)

            st.info(
                "Lane positions are estimates from the visible road "
                "boundaries. They are not calibrated driving or safety measurements."
            )

        else:
            st.error("Video conversion failed.")
            st.code(conversion.stderr[-2000:])

        for path in [
            input_file.name,
            raw_file.name,
            final_file.name
        ]:
            if os.path.exists(path):
                os.remove(path)
