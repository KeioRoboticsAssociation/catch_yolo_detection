#!/usr/bin/env python3
"""
RealSense capture for YOLO dataset collection
- Preview color (and optional aligned depth)
- Press SPACE to save one frame (color [+ depth/npz])
- Press B to burst-save N frames rapidly
- Press Q or ESC to quit

Dependencies:
  pip install pyrealsense2 opencv-python numpy

Example:
  python realsense_capture.py --save_dir ~/datasets/yolo_raw/images --depth --align_depth --prefix sample --png
"""
import os
import cv2
import time
import argparse
import numpy as np
from ultralytics import YOLO

try:
    import pyrealsense2 as rs
except Exception as e:
    raise RuntimeError("pyrealsense2 import failed. Install with 'pip install pyrealsense2'.") from e


def put_help(img, lines, org=(8, 24)):
    x, y = org
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, line, (x, y + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)


def set_manual_controls(device, args):
    """Optionally configure manual exposure/gain/white-balance on the RGB sensor."""
    try:
        # Find RGB sensor
        sensors = device.query_sensors()
        rgb_sensor = None
        for s in sensors:
            if s.get_info(rs.camera_info.name).lower().find("rgb") != -1:
                rgb_sensor = s
                break
        if rgb_sensor is None:
            return

        if args.manual_exposure:
            # Disable auto-exposure and set manual exposure/gain
            if rgb_sensor.supports(rs.option.enable_auto_exposure):
                rgb_sensor.set_option(rs.option.enable_auto_exposure, 0)
            if args.exposure and rgb_sensor.supports(rs.option.exposure):
                rgb_sensor.set_option(rs.option.exposure, float(args.exposure))  # in microseconds
            if args.gain and rgb_sensor.supports(rs.option.gain):
                rgb_sensor.set_option(rs.option.gain, float(args.gain))
        else:
            if rgb_sensor.supports(rs.option.enable_auto_exposure):
                rgb_sensor.set_option(rs.option.enable_auto_exposure, 1)

        if args.white_balance is not None:
            # Disable auto white balance and set temperature
            if rgb_sensor.supports(rs.option.enable_auto_white_balance):
                rgb_sensor.set_option(rs.option.enable_auto_white_balance, 0)
            if rgb_sensor.supports(rs.option.white_balance):
                rgb_sensor.set_option(rs.option.white_balance, float(args.white_balance))
    except Exception as e:
        print("[warn] Failed to set manual controls:", e)

# ==== Corrections support (BEGIN) ====
def xyxy_to_yolo_line(x1, y1, x2, y2, cls_id, img_w, img_h):
    # clamp
    x1 = max(0, min(img_w - 1, x1))
    x2 = max(0, min(img_w - 1, x2))
    y1 = max(0, min(img_h - 1, y1))
    y2 = max(0, min(img_h - 1, y2))
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    # normalize [0,1]
    return f"{int(cls_id)} {cx/img_w:.6f} {cy/img_h:.6f} {w/img_w:.6f} {h/img_h:.6f}\n"

def ensure_labels_dir(save_dir):
    labels_dir = os.path.join(save_dir, "labels")
    os.makedirs(labels_dir, exist_ok=True)
    return labels_dir
# ==== Corrections support (END) ====

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="best1.pt", help="local path of trained model")
    parser.add_argument("--save_dir", type=str, default="realsense_images", help="Directory to save images")
    parser.add_argument("--width", type=int, default=1280, help="Color width")
    parser.add_argument("--height", type=int, default=720, help="Color height")
    parser.add_argument("--fps", type=int, default=30, help="FPS")
    parser.add_argument("--depth", action="store_true", help="Also capture depth frames")
    parser.add_argument("--align_depth", action="store_true", help="Align depth to color")
    parser.add_argument("--prefix", type=str, default="img", help="Filename prefix")
    parser.add_argument("--png", action="store_true", help="Save color as PNG (default: JPG)")
    parser.add_argument("--quality", type=int, default=95, help="JPG quality (1-100)")
    parser.add_argument("--burst", type=int, default=5, help="Frames to save in burst mode (B key)")
    parser.add_argument("--manual_exposure", action="store_true", help="Use manual exposure/gain for RGB")
    parser.add_argument("--exposure", type=int, default=None, help="Exposure in microseconds (e.g., 8000)")
    parser.add_argument("--gain", type=int, default=None, help="Sensor gain (e.g., 64)")
    parser.add_argument("--white_balance", type=int, default=None, help="White balance in Kelvin (e.g., 4500)")
    parser.add_argument("--save_npz", action="store_true", help="Also save intrinsics + metadata into .npz")
    args = parser.parse_args()
    labels_dir = ensure_labels_dir(args.save_dir) 

    os.makedirs(args.save_dir, exist_ok=True)
    if args.depth:
        os.makedirs(os.path.join(args.save_dir, "depth"), exist_ok=True)

    # Configure pipeline
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

    # Depth: use 640x480 for stable availability; align later if requested
    if args.depth:
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, args.fps)

    profile = pipeline.start(cfg)
    device = profile.get_device()

    # Apply manual controls if requested
    set_manual_controls(device, args)

    # Get intrinsics (color)
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_intr = color_stream.get_intrinsics()
    K_color = np.array([[color_intr.fx, 0, color_intr.ppx],
                        [0, color_intr.fy, color_intr.ppy],
                        [0, 0, 1]], dtype=np.float32)

    # Align depth to color if requested
    align = rs.align(rs.stream.color) if args.align_depth and args.depth else None

    i = 0
    last_save_time = 0.0
    save_interval = 0.12  # seconds (debounce)
    window_name = "RealSense Capture (SPACE: save, B: burst, Q/ESC: quit)"
    
    model = YOLO(args.model_path)

    # ==== Corrections state (BEGIN) ====
    last_saved_base = None   # 直近保存のベース名（拡張子なし）
    det_xyxy = []            # [(x1,y1,x2,y2,cls,conf), ...] 直近推論の編集用
    select_idx = 0           # 編集モードで選択中のボックス
    edit_mode = False
    class_names = model.model.names if hasattr(model, "model") else {}
    # ==== Corrections state (END) ====
    
    try:
        while True:
            frames = pipeline.wait_for_frames()
            if align:
                frames = align.process(frames)

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color = np.asanyarray(color_frame.get_data())  # BGR

            depth = None
            if args.depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth = np.asanyarray(depth_frame.get_data())  # uint16 depth in millimeters

            # Show preview
            preview = color.copy()
            lines = [
                "SPACE: save one   B: burst-save   Q/ESC: quit",
                f"Saved dir: {os.path.abspath(args.save_dir)}",
                f"Depth: {'ON' if args.depth else 'OFF'}  Align: {'ON' if align else 'OFF'}  Format: {'PNG' if args.png else 'JPG'}",
                f"ManualExp: {'ON' if args.manual_exposure else 'OFF'}  Exp(us): {args.exposure}  Gain:{args.gain}  WB:{args.white_balance}",
            ]
            put_help(preview, lines, org=(8, 26))

            cv2.imshow(window_name, preview)
            key = cv2.waitKey(1) & 0xFF

            def do_save():
                nonlocal i, last_save_time
                now = time.time()
                if now - last_save_time < save_interval:
                    return  # debounce
                ts = time.strftime("%Y%m%d_%H%M%S")
                base = f"{args.prefix}_{ts}_{i:04d}"
                # Color save
                color_path = os.path.join(args.save_dir, f"{base}.png" if args.png else f"{base}.jpg")
                if args.png:
                    cv2.imwrite(color_path, color)
                else:
                    cv2.imwrite(color_path, color, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.quality)])

                # Depth save (16-bit PNG)
                if depth is not None:
                    depth_path = os.path.join(args.save_dir, "depth", f"{base}_depth.png")
                    cv2.imwrite(depth_path, depth)  # preserves 16-bit

                # Metadata save
                if args.save_npz:
                    meta = {
                        "K_color": K_color,
                        "width": color_intr.width,
                        "height": color_intr.height,
                        "fx": color_intr.fx,
                        "fy": color_intr.fy,
                        "cx": color_intr.ppx,
                        "cy": color_intr.ppy,
                        "depth_aligned_to_color": bool(align is not None),
                    }
                    np.savez(os.path.join(args.save_dir, f"{base}.npz"), **meta)

                print(f"[saved] {os.path.basename(color_path)}"
                      + (f" + depth/{os.path.basename(depth_path)}" if depth is not None else "")
                      + (" + metadata.npz" if args.save_npz else ""))
                i += 1
                last_save_time = now
            
            # 検出
            img = color
            
            # 2) YOLO 推論（単発）
            res = model.predict(source=img, imgsz=640, verbose=False)[0]  # Results

            # 3) 結果を描画（img に描くこと！ frames に描かない）
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                cls  = res.boxes.cls.cpu().numpy().astype(int)
                conf = res.boxes.conf.cpu().numpy()
                names = model.model.names if hasattr(model, "model") else {}

                for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
                    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                    label = f"{names.get(c, str(c))} {p:.2f}"
                    cv2.putText(img, label, (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # 4) 表示 or 保存（ヘッドレスなら保存推奨）
            cv2.imshow("det", img); cv2.waitKey(1)

            if key == ord(' ') :
                do_save()
            elif key in (ord('b'), ord('B')):
                for _ in range(int(args.burst)):
                    do_save()
                    cv2.waitKey(1)
            elif key in (ord('q'), 27):  # q or ESC
                break

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
