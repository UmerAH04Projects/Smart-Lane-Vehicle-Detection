
import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import tempfile
import os
import subprocess
import imageio_ffmpeg
from ultralytics import YOLO


# ---------------- STREAMLIT SETTINGS ----------------

st.set_page_config(
    page_title="Smart Lane & Vehicle Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Smart Lane & Vehicle Detection System")
st.caption("U-Net Lane Segmentation | YOLO11 | ByteTrack")


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_yolo_model():
    return YOLO("yolo11n.pt")


@st.cache_resource
def load_lane_model():
    return ort.InferenceSession(
        "lane_unet_int8.onnx",
        providers=["CPUExecutionProvider"]
    )


# ---------------- U-NET LANE DETECTION ----------------

def detect_lanes(frame, session):

    height, width = frame.shape[:2]

    # Same preprocessing as the successful standalone test.
    resized = cv2.resize(frame, (512, 288))

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    image = rgb.astype(np.float32) / 255.0

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.expand_dims(image, axis=0)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    prediction = session.run(
        [output_name],
        {input_name: image}
    )[0]

    # Five-class segmentation output.
    mask = np.argmax(
        prediction[0],
        axis=0
    ).astype(np.uint8)

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    # Preserve the exact colours used in the successful test.
    overlay = frame.copy()

    overlay[mask == 2] = (0, 255, 0)
    overlay[mask == 3] = (0, 165, 255)

    result = cv2.addWeighted(
        frame,
        0.65,
        overlay,
        0.35,
        0
    )

    # Return segmentation mask for vehicle classification.
    return result, mask


# ---------------- LANE POSITION ESTIMATION ----------------

def get_boundary_x(mask, class_id, y):

    height, width = mask.shape

    y = max(0, min(int(y), height - 1))

    # Search around the vehicle's bottom position.
    # Expand the search if a vehicle hides the lane marking.
    search_sizes = [
        max(10, int(height * 0.015)),
        max(20, int(height * 0.04)),
        max(35, int(height * 0.08)),
        max(50, int(height * 0.14))
    ]

    for radius in search_sizes:

        top = max(0, y - radius)
        bottom = min(height, y + radius + 1)

        rows, columns = np.where(
            mask[top:bottom] == class_id
        )

        if len(columns) >= 3:
            return int(np.median(columns))

    return None


def classify_position(center_x, bottom_y, mask):

    # Model classes:
    # 2 = ego-left boundary
    # 3 = ego-right boundary

    left_x = get_boundary_x(mask, 2, bottom_y)
    right_x = get_boundary_x(mask, 3, bottom_y)

    if left_x is None or right_x is None:
        return "UNKNOWN"

    if left_x >= right_x:
        return "UNKNOWN"

    if center_x < left_x:
        return "LEFT LANE"

    if center_x > right_x:
        return "RIGHT LANE"

    return "CENTER LANE"


# ---------------- VEHICLE LABEL DRAWING ----------------

def draw_vehicle_label(frame, x1, y1, label, occupied):

    height, width = frame.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1

    (tw, th), _ = cv2.getTextSize(
        label,
        font,
        scale,
        thickness
    )

    x = max(0, min(x1, width - tw - 8))
    y = max(th + 8, y1 - 8)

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

        y = max(th + 8, y - th - 9)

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

    occupied.append(
        (x, y - th - 6, tw + 8, th + 9)
    )


# ---------------- STREAMLIT INTERFACE ----------------

uploaded = st.file_uploader(
    "Upload road video",
    type=["mp4", "avi", "mov", "mkv"]
)

confidence = st.slider(
    "Vehicle detection confidence",
    0.10,
    0.90,
    0.35,
    0.05
)


if uploaded is not None:

    if st.button("🚀 Process Video", type="primary"):

        input_path = None
        raw_path = None
        final_path = None

        cap = None
        writer = None

        try:

            status = st.empty()

            status.write("Loading U-Net and YOLO11 models...")

            lane_model = load_lane_model()
            vehicle_model = load_yolo_model()

            # Save uploaded video.
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp:

                temp.write(uploaded.getvalue())
                input_path = temp.name

            raw_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )
            raw_path = raw_file.name
            raw_file.close()

            final_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )
            final_path = final_file.name
            final_file.close()

            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                raise RuntimeError("Could not open uploaded video.")

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not fps or fps <= 0:
                fps = 25

            width = int(
                cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if width <= 0 or height <= 0:
                raise RuntimeError("Invalid video dimensions.")

            writer = cv2.VideoWriter(
                raw_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Could not create output video.")

            vehicle_classes = {
                2: "Car",
                3: "Motorcycle",
                5: "Bus",
                7: "Truck"
            }

            unique_vehicles = {}

            progress = st.progress(0)

            frame_number = 0

            status.write("Processing road video...")

            # ---------------- FRAME PROCESSING ----------------

            while cap.isOpened():

                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                # U-Net lane segmentation.
                frame, lane_mask = detect_lanes(
                    frame,
                    lane_model
                )

                # YOLO11 vehicle detection and ByteTrack.
                result = vehicle_model.track(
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
                            int,
                            box.xyxy[0].tolist()
                        )

                        center_x = (x1 + x2) // 2
                        bottom_y = y2

                        position = classify_position(
                            center_x,
                            bottom_y,
                            lane_mask
                        )

                        track_id = None

                        if result.boxes.id is not None:

                            track_id = int(
                                result.boxes.id[i].item()
                            )

                            unique_vehicles[track_id] = vehicle_type

                        label_id = (
                            f"ID {track_id}"
                            if track_id is not None
                            else "Vehicle"
                        )

                        label = (
                            f"{label_id} | "
                            f"{vehicle_type} | "
                            f"{position}"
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

                # Count unique tracked vehicles.
                class_counts = {
                    name: list(unique_vehicles.values()).count(name)
                    for name in vehicle_classes.values()
                }

                # Video dashboard.
                cv2.rectangle(
                    frame,
                    (10, 10),
                    (330, 105),
                    (20, 20, 20),
                    -1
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
                    "GREEN: LEFT | ORANGE: RIGHT",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (255, 255, 255),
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

            cap.release()
            cap = None

            writer.release()
            writer = None

            # ---------------- VIDEO CONVERSION ----------------

            status.write("Preparing browser-compatible video...")

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

            command = [
                ffmpeg,
                "-y",
                "-i", raw_path,
                "-an",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                final_path
            ]

            conversion = subprocess.run(
                command,
                capture_output=True,
                text=True
            )

            if conversion.returncode != 0:
                raise RuntimeError(
                    "Video conversion failed:\n" +
                    conversion.stderr[-2000:]
                )

            with open(final_path, "rb") as file:
                video_bytes = file.read()

            st.success("Video processing completed!")

            st.subheader("📹 Processed Video")

            st.video(
                video_bytes,
                format="video/mp4"
            )

            st.download_button(
                "⬇️ Download Processed Video",
                video_bytes,
                "smart_road_detection.mp4",
                "video/mp4"
            )

            # ---------------- DASHBOARD ----------------

            st.subheader("📊 Detection Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Unique vehicles",
                len(unique_vehicles)
            )

            c2.metric(
                "Cars",
                class_counts["Car"]
            )

            c3.metric(
                "Motorcycles",
                class_counts["Motorcycle"]
            )

            c4.metric(
                "Buses + Trucks",
                class_counts["Bus"] + class_counts["Truck"]
            )

            st.bar_chart(class_counts)

            st.info(
                "Lane markings are segmented by the pretrained "
                "U-Net model. Vehicle lane positions are estimates "
                "based on the detected ego-lane boundaries."
            )

            status.success("All processing completed.")

        except Exception as error:

            st.error("Processing failed.")
            st.exception(error)

        finally:

            if cap is not None:
                cap.release()

            if writer is not None:
                writer.release()

            for path in [
                input_path,
                raw_path,
                final_path
            ]:

                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass
