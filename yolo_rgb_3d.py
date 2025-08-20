# yolo_rgb_3d.py
"""
webカメラ等で得られたRGB画像から、YOLOを使って物体を認識し、
バウンディングボックスの中心点の3D座標を計算する。
光線が水平面と交差する点を求める。
"""
import cv2
import numpy as np
import os
import datetime
from ultralytics import YOLO

# ==== ユーザー設定 ====
DEVICE_INDEX = 4    # C270 が /dev/video4
WIDTH, HEIGHT = 640, 480
FPS = 15

YOLO_MODEL = "best.pt"  # runs/detect/train/weights/best.ptと同じ
CONF_THRES = 0.5              # 検出信頼度の閾値
IMG_THRES = 640               # 画像サイズ（YOLOv8のデフォルトは640x640）
MARKER_SIZE_MM = 70.0         # 印刷したArUco一辺の実長(mm)
# CALIB_FILE = "calib_cam.npz"  # np.savezでK,distを保存したファイル

# def load_intrinsics(calib_file):
#     """
#     npz から K と dist を読む。なければ例外を投げる。 
#     """
#     if not os.path.exists(calib_file):
#         raise FileNotFoundError(
#             f"{calib_file} がありません。カメラキャリブレーションを実行して "
#             "K(3x3) と dist を np.savez してください。例: np.savez('calib_cam.npz', K=K, dist=dist)"
#         )
#     data = np.load(calib_file)
#     K = data["K"].astype(float)
#     dist = data["dist"].astype(float)
#     # K から fx, fy, cx, cy を確認（ログ用）
#     fx, fy = K[0,0], K[1,1]
#     cx, cy = K[0,2], K[1,2]
#     print(f"[Intrinsics] fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
#     return K, dist

def R_wc_from_ypr(yaw, pitch, roll=0.0):
    """
    世界座標: zが上（重力と逆向きが+）、xが前、yが左とする（右手系）
    
    Parameters:
        yaw: 世界z軸回り（左を+）。左右の"首振り"
        pitch: 世界x軸回り（下向きを+）。上下の"うなずき"
        roll: 世界z軸回り（時計回りを+）。"ひねり" ※必要なければ0
        
    「世界→カメラ」の回転R_wcを以下で近似する:
        R_wc = R_x(pitch) @ R_z(yaw) @ R_z(roll)
    
    ※IMU等でR_wcが直接得られるならそれを使うのが確実
    """
    cz, sz = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    
    Rz_yaw = np.array([[cz, -sz, 0],
                       [sz,  cz, 0],
                       [0,    0, 1]])
    
    Rx_pitch = np.array([[1,  0,   0],
                         [0, cx, -sx],
                         [0, sx,  cx]])

    Rz_roll = np.array([[cr, -sr, 0],
                        [sr,  cr, 0],
                        [ 0,   0, 1]])

    R_wc = Rx_pitch @ Rz_yaw @ Rz_roll
    return R_wc

def intersect_pixel_with_horizontal_plane(u, v, K, R_wc, delta_h):
    """
    画素(u, v)がオブジェクトのある水平面と交差する点を計算
    
    Parameters:
        u, v: 画素座標（列、行）
        K: 3x3 カメラ内部パラメータ行列
        R_wc: 3x3 回転（世界→カメラ）
        delta_h: カメラ高 - 目標点高 (m)
    
    Returns: 
        カメラ座標系での3D点 np.array([x,y,z]) (m)
    """
    # 1) ピクセル→正規化画像座標（カメラ画像の方向ベクトル）※@は行列積
    K_inv = np.linalg.inv(K)
    p = np.array([u, v, 1.0], dtype=float)
    d = K_inv @ p
    d = d / np.linalg.norm(d)
    
    # 2) 世界の鉛直(0,0,1)をカメラ座標に変換→平面法線
    z_w = np.array([0.0,0.0,1.0])
    n = R_wc @ z_w  # カメラ座標の法線ベクトル
    
    # 3) 交点パラメータ t=-Δh/(n・d)
    denom = float(n @ d)
    if abs(denom) < 1e-9:
        raise ValueError("光線が水平面とほぼ並行（交差しない）です。姿勢や画素を確認してください。")
    t = -delta_h / denom
    
    if t <= 0:
        # 画像内でも、光線の"背面側"に解が出ることがある（角度やΔhの不整合）
        raise ValueError("交点がカメラ後方に出ました。Δhや姿勢（ピッチ/ヨー/ロール）の符号を確認してください。")
    
    # 4) 交点（カメラ座標系）
    X_cam = t * d
    return X_cam
    
def main():
    # ==== カメラ設定 ====
    cap = cv2.VideoCapture(DEVICE_INDEX, cv2.CAP_V4L2) 
    
    # プロパティ設定
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    if not cap.isOpened():
        print("カメラを開けません")
        return
    
    # 実際に設定された値を確認（環境で丸められることがある）
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join([chr((fourcc >> 8*i) & 0xFF) for i in range (4)])
    print(f"opened: /dev/video{DEVICE_INDEX} {actual_w}x{actual_h} @ {actual_fps:.1f} FOURCC={fourcc_str}")

    model = YOLO(YOLO_MODEL)
    
    win = "YOLO Detect"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("操作:   q:終了  s:現在のフレームを保存")
    
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    
    # ==== 画素→オブジェクトの座標→ワールド座標 ====
    # # カメラ内部パラメータを読み込み
    # try:
    #     K, dist = load_intrinsics(CALIB_FILE)
    # except Exception as e:
    #     print("内部パラメータの読み込みに失敗", e)
    #     return
    
    # 歪み補正したフレームで検出/計算したい場合はマップを作ってもOK
    # map1, map2 = cv2.initUndistrortRectifyMap(K, dist, None, K, (WIDTH, HEIGHT), cv2.CV_32FC1)
    
    # カメラ姿勢（世界→カメラの回転）を決める
    yaw   = 0.0            # 左右の首振り
    pitch = np.deg2rad(0)  # 下向きを+にした定義
    roll  = 0.0            # ひねり
    R_wc = R_wc_from_ypr(yaw, pitch, roll)
    
    # 水平面までの高さΔhを決める
    camera_height_m = 1.20
    plane_height_m = 0.75
    delta_h = camera_height_m - plane_height_m # (m)
    
    while True:
        ok, frame = cap.read()
        if not ok:
            print("フレーム取得失敗。カメラが他のプロセスで使用中の可能性あり。")
            continue
        
        # 歪み補正したければこちらを使用
        # frame = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

        # ==== 検出 ====
        results = model(frame, imgsz=640)[0]

        for box in results.boxes:
            conf = float (box.conf[0].item()) if box.conf is not None else 0.0
            if conf < 0.8:
                continue  # confidenceが0.8より小さいものは処理しない
            
            x1,y1,x2,y2 = box.xyxy[0].numpy().tolist()
            # 4隅（短形）の画面座標
            corners = [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]
            cx_pix, cy_pix = (x1 + x2) / 2, (y1 + y2) / 2

            # 交点計算：この中心画素が水平面と交差する3D点（カメラ座標系）
            # try:
            #     X_cam = intersect_pixel_with_horizontal_plane(
            #         u=cx_pix, v=cy_pix, K=K, R_wc=R_wc, delta_h=delta_h
            #     )
            #     # X_cam は [X, Y, Z] (m)。前方Z、左右X、上下Y（関数の定義に従う）
            #     print(f"[3D@cam] X={X_cam[0]:.3f} m, Y={X_cam[1]:.3f} m, Z={X_cam[2]:.3f} m")

            #     # 画面上に情報を描画
            #     cv2.putText(frame, f"X:{X_cam[0]:.2f}m Y:{X_cam[1]:.2f}m Z:{X_cam[2]:.2f}m",
            #                 (int(x1), int(y2) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

            # except Exception as e:
            #     cv2.putText(frame, f"ray-plane err: {str(e)[:28]}",
            #                 (int(x1), int(y2)+18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,128,255), 2)

            # 可視化
            cls_id = int(box.cls[0].item()) if box is not None else -1
            label  = results.names[cls_id] if box is not None else "N/A"
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.circle(frame, (int(cx_pix), int(cy_pix)), 4, (0,0,255), -1)
            cv2.putText(frame, label, (int(x1), int(y1)-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            
            # 端末ログに出力
            print({
                "corners_xy": corners,
                "center_xy": (cx_pix, cy_pix),
                "class_id": cls_id,
                "class_names": results.names[cls_id],
                "confidence": conf
            })
        
        # ==== 画像保存 ====
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):   # sキーが押されたら現在のフレームを保存
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"./images/{timestamp}.jpg"
            cv2.imwrite(path, frame)
            print(f"画像を保存しました: {path}")
        
        if key == ord('q'):   # qキーが押されたら終了
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
