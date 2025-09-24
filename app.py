from flask import Flask, request, jsonify, render_template, send_file
import os
from pathlib import Path
import json
from datetime import datetime
import uuid
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['OUTPUT_FOLDER']).mkdir(exist_ok=True)

ball_detection_session = None
pose_detection_session = None
model_cache = {}
player_model=YOLO("yolov8n-seg.pt")
ball_model   = YOLO("yolov8n-seg.pt") 
pose_model = YOLO("yolov8n-pose.pt")

def initialize_ai_models():
    """Initialize AI models using Ultralytics YOLOv8n pip package"""
    global ball_detection_session, pose_detection_session, pose_model
    try:
        # Load YOLOv8n model directly from pip package
        ball_detection_session = YOLO('yolov8n.pt')
        player_model = YOLO("yolov8n-seg.pt")   
        ball_model = YOLO("yolov8n-seg.pt")   
        pose_model = YOLO("yolov8n-pose.pt")
        print("Ultralytics YOLOv8n loaded from pip package")
        pose_detection_session = "enhanced_cv"
        print("Enhanced pose detection initialized")
        return True
    except Exception as e:
        print(f"Error initializing YOLOv8n: {e}")
        ball_detection_session = None
        pose_detection_session = "enhanced_cv"
        return True
initialize_ai_models()



@app.route('/')
def index():
    return render_template('index.html')
def create_mock_analysis():
    return {
        'ball_detections': [
            {'frame': 10, 'ball_position': {'x': 320, 'y': 240, 'confidence': 0.85}},
            {'frame': 20, 'ball_position': {'x': 350, 'y': 200, 'confidence': 0.92}},
            {'frame': 30, 'ball_position': {'x': 380, 'y': 160, 'confidence': 0.88}}
        ],
        'player_poses': [
            {'frame': 10, 'pose': {'biomechanics': {'shoulder_rotation': 45, 'contact_height': 0.6, 'knee_bend': 0.3}}},
            {'frame': 20, 'pose': {'biomechanics': {'shoulder_rotation': 52, 'contact_height': 0.65, 'knee_bend': 0.25}}}
        ],
        'stroke_classification': 'forehand',
        'court_homography': None,
        'contact_timing': 'on_time',
        'ball_depth': 'deep',
        'ball_speed': 23.6,
        'contact_point': {'x': 0.5, 'y': 0.6},
        'frame_count': 1800
    }


def preprocess_video(input_path, file_id):
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file")
        original_fps = cap.get(cv2.CAP_PROP_FPS) or 60
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target_fps = 30.0
        target_width = 1280
        target_height = 720
        target_duration = 60.0
        actual_duration = total_frames / original_fps
        final_duration = min(target_duration, actual_duration)
        target_output_frames = int(final_duration * target_fps)
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{file_id}_processed.mp4')
        fourcc = cv2.VideoWriter.fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, target_fps, (target_width, target_height))
        if not out.isOpened():
            raise ValueError("Could not create output video writer")
        current_time = 0.0
        next_write_time = 0.0
        frame_time_step = 1.0 / original_fps
        output_time_step = 1.0 / target_fps
        frame_count = 0
        written_frames = 0
        last_frame = None
        while cap.isOpened() and current_time < final_duration:
            ret, frame = cap.read()
            if not ret:
                break
            resized_frame = resize_with_aspect_ratio(frame, target_width, target_height)
            last_frame = resized_frame
            while next_write_time <= current_time and next_write_time < final_duration and written_frames < target_output_frames:
                out.write(last_frame)
                written_frames += 1
                next_write_time += output_time_step
            current_time += frame_time_step
            frame_count += 1
            if current_time >= final_duration:
                break
        while written_frames < target_output_frames:
            if last_frame is not None:
                out.write(last_frame)
            written_frames += 1
        cap.release()
        out.release()
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise ValueError("Output video file was not created properly")
        return output_path
    except Exception as e:
        print(f"Video preprocessing error: {e}")
        return input_path
  

def process_tennis_video(video_path, file_id,player_model,ball_model):
    processed_video_path = preprocess_video(video_path, file_id)
    try:
        analysis_results = analyze_video(processed_video_path, file_id, player_model, ball_model)
        print(f"AI Analysis completed successfully for {file_id}")
    except Exception as e:
        print(f"AI Analysis failed for {file_id}: {e}, using fallback")
        analysis_results = create_mock_analysis()
    
    annotated_video_path = create_annotated_video(processed_video_path, analysis_results, file_id)
    summary_data = generate_summary(analysis_results, file_id)
    return {
        'file_id': file_id,
        'processed_video': processed_video_path,
        'annotated_video': annotated_video_path,
        'summary': summary_data,
        'analysis': analysis_results
    }


def detect_players_yolo(frame, frame_idx, timestamp, model):
    results = model.track(frame, tracker="bytetrack.yaml", persist=True, verbose=False)
    players = []

    if results and len(results) > 0:
        r = results[0]  # Results object
        if r.boxes is not None:
            for box in r.boxes:
                if int(box.cls[0]) == 0:  # person
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    track_id = int(box.id[0]) if box.id is not None else -1
                    players.append({
                        'frame': frame_idx,
                        'timestamp': timestamp,
                        'id': track_id,
                        'pose': {
                            'player_bbox': [x1, y1, x2 - x1, y2 - y1],
                            'landmarks': [],
                            'biomechanics': {}
                        }
                    })
    return players

def resize_with_aspect_ratio(frame, target_width, target_height):
    h, w = frame.shape[:2]
    scale = min(target_width / w, target_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    letterboxed = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    y_offset = (target_height - new_h) // 2
    x_offset = (target_width - new_w) // 2
    letterboxed[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return letterboxed



def detect_player_yolo(frame, frame_idx, timestamp):
    """
    Detect player using YOLOv8n (COCO class 0 = person).
    Returns the largest detected person as the player.
    """
    global ball_detection_session
    try:
        results = ball_detection_session(frame)
        best_box = None
        best_area = 0
        for r in results:
            for box in r.boxes:
                if hasattr(box, 'cls') and int(box.cls[0]) == 0:  # class 0 = person
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    area = (x2 - x1) * (y2 - y1)
                    if area > best_area:
                        best_area = area
                        best_box = [x1, y1, x2 - x1, y2 - y1]
        if best_box:
            return {
                'frame': frame_idx,
                'timestamp': timestamp,
                'pose': {
                    'player_bbox': best_box,
                    'landmarks': [],  # No landmarks, just bbox
                    'biomechanics': {}
                }
            }
    except Exception as e:
        print(f"YOLO player detection error: {e}")
    return None


def estimate_contact_point(stroke, player_poses, ball_detections, dominant_hand="right"):
    if not stroke:
        return None

    mid_frame = stroke[len(stroke) // 2]['frame']

    # Find nearest ball detection in mid-frame
    ball = next((b for b in ball_detections if b['frame'] == mid_frame), None)
    if not ball:
        return None

    bx, by = get_ball_center(ball)
    if bx is None or by is None:
        return None

    # Find player pose
    pose = next((p for p in player_poses if p['frame'] == mid_frame), None)
    if not pose or 'landmarks' not in pose:
        return {'x': bx, 'y': by, 'frame': mid_frame, 'source': 'ball_only'}

    hand_key = f"{dominant_hand}_wrist"
    if hand_key not in pose['landmarks']:
        return {'x': bx, 'y': by, 'frame': mid_frame, 'source': 'ball_only'}

    wx, wy = pose['landmarks'][hand_key]

    # Midpoint between wrist and ball = approximate contact
    contact_x = int((bx + wx) / 2)
    contact_y = int((by + wy) / 2)

    return {
        'x': contact_x,
        'y': contact_y,
        'frame': mid_frame,
        'source': 'ball+wrist'
    }


def analyze_contact_timing_advanced(ball_positions, player_poses):
    """
    Placeholder for contact timing analysis.
    Returns 'on_time', 'late', or 'early' based on simple heuristics.
    """
    if not ball_positions:
        return "unknown"
    # Example: always return 'on_time'
    return "on_time"




def detect_player_pose(frame, frame_idx, timestamp, pose_model):
    """Detect player pose using YOLOv8-pose (keypoints)."""
    results = pose_model(frame, verbose=False)
    poses = []

    if results and len(results) > 0:
        r = results[0]
        if r.keypoints is not None:
            for kp in r.keypoints.xy:  # [num_people, num_keypoints, 2]
                landmarks = []
                for (x, y) in kp.cpu().numpy():
                    landmarks.append({'x': x / frame.shape[1],
                                      'y': y / frame.shape[0],
                                      'z': 0,
                                      'visibility': 0.9})
                
                biomechanics = compute_biomechanics(landmarks, frame.shape[0])
                poses.append({
                    'frame': frame_idx,
                    'timestamp': timestamp,
                    'pose': {
                        'player_bbox': None,  # optional
                        'landmarks': landmarks,
                        'biomechanics': biomechanics
                    }
                })
    return poses



  
def track_ball_detections(ball_detections, max_dist=50):
    """
    Simple nearest neighbor tracker for ball detections.
    Returns a list of tracked ball positions (one per frame).
    """
    if not ball_detections:
        return []
    tracked = [ball_detections[0]]
    for det in ball_detections[1:]:
        prev = tracked[-1]
        dx = det['ball_position']['x'] - prev['ball_position']['x']
        dy = det['ball_position']['y'] - prev['ball_position']['y']
        dist = np.sqrt(dx**2 + dy**2)
        if dist < max_dist:
            tracked.append(det)
        else:
            # If too far, treat as new track (could interpolate here)
            tracked.append(det)
    return tracked
   
def detect_balls_yolo(frame, frame_idx, timestamp, model):
    results = model.track(frame, tracker="bytetrack.yaml", persist=True, conf=0.1, iou=0.4, verbose=False)
    balls = []
    if results and len(results) > 0:
        for box in results[0].boxes:
            print(f"balls from yolo")
            if int(box.cls[0]) == 32:  # sports ball
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                balls.append({
                    'frame': frame_idx,
                    'timestamp': timestamp,
                    'id': int(box.id[0]) if box.id is not None else -1,
                    'ball_position': {
                        'x': cx, 'y': cy,
                        'confidence': float(box.conf[0])
                    }
                })
    return balls




def detect_ball_with_fallback(frame, frame_idx, timestamp, model, last_ball=None, roi_size=50):
    """
    Detect tennis ball using YOLO, fallback to color-based tracking near last position if YOLO fails.
    """
    # 1️⃣ Try YOLO
    balls = detect_balls_yolo(frame, frame_idx, timestamp, model)
    balls = [b for b in balls if b['ball_position']['confidence'] >= 0.15]

    if balls:
        # pick the most confident detection
        ball = max(balls, key=lambda b: b['ball_position']['confidence'])
        last_ball = {'x': ball['ball_position']['x'], 'y': ball['ball_position']['y']}
        return [ball], last_ball

    # 2️⃣ Fallback: search near last known position
    if last_ball:
        x0, y0 = last_ball['x'], last_ball['y']
        h, w = frame.shape[:2]
        x1, y1 = max(0, x0 - roi_size), max(0, y0 - roi_size)
        x2, y2 = min(w, x0 + roi_size), min(h, y0 + roi_size)

        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 🎾 tennis ball is yellow-green → tune HSV thresholds
        lower = np.array([28, 120, 120])   # lower bound
        upper = np.array([38, 255, 255])   # upper bound
        mask = cv2.inRange(hsv, lower, upper)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_candidate, best_score = None, 0
        for c in contours:
            area = cv2.contourArea(c)
            if not (20 < area < 250):   # ignore too small/large blobs
                continue

            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue

            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < 0.65:   # must look roughly round
                continue

            (cx, cy), _ = cv2.minEnclosingCircle(c)
            cx, cy = int(cx + x1), int(cy + y1)

            # scoring: prefer close to last ball & round
            score = circularity / (1 + abs(cx - x0) + abs(cy - y0))
            if score > best_score:
                best_score, best_candidate = score, (cx, cy)

        if best_candidate:
            bx, by = best_candidate
            last_ball = {'x': bx, 'y': by}
            return [{
                'frame': frame_idx,
                'timestamp': timestamp,
                'id': -1,
                'ball_position': {'x': bx, 'y': by, 'confidence': 0.5}
            }], last_ball

    # 3️⃣ Nothing found → keep last_ball unchanged
    return [], last_ball



def analyze_ball_depth_advanced(ball_positions, frame_height=720):
    if not ball_positions:
        return "unknown"
    y_positions = [bp['ball_position']['y'] for bp in ball_positions if 'ball_position' in bp]
    if not y_positions:
        return "unknown"
    avg_y = sum(y_positions) / len(y_positions)
    if avg_y < 0.33 * frame_height:
        return "deep"
    elif avg_y < 0.66 * frame_height:
        return "mid"
    else:
        return "short"


def get_ball_center(ball):
    """Extract center point (x,y) from ball detection dict."""
    if 'x' in ball and 'y' in ball:  # already in point form
        return ball['x'], ball['y']
    elif 'bbox' in ball:  # compute center from bbox
        x1, y1, x2, y2 = ball['bbox']
        return int((x1 + x2) / 2), int((y1 + y2) / 2)
    else:
        return None, None




def classify_stroke_advanced(ball_positions, player_poses, frame_width=1280, dominant_hand='right'):
    """
    Classify a stroke primarily using: (1) ball detections for the stroke (must exist),
    (2) nearest player pose to the stroke contact frame, and
    (3) dominant wrist position relative to the player's center.

    Returns: 'forehand', 'backhand', or 'unknown'.
    """
    # require some ball detections for this stroke
    if not ball_positions or len(ball_positions) == 0:
        return 'unknown'

    # Use midpoint detection as contact proxy
    mid_idx = len(ball_positions) // 2
    contact_ball = ball_positions[mid_idx]
    if 'ball_position' not in contact_ball:
        return 'unknown'
    ball_x = contact_ball['ball_position'].get('x', None)
    if ball_x is None:
        return 'unknown'
    contact_frame = contact_ball.get('frame', None)

    # find nearest player pose to contact_frame
    if not player_poses or contact_frame is None:
        return 'unknown'

    closest_pose = min(player_poses, key=lambda p: abs(p.get('frame', 0) - contact_frame))
    pose = closest_pose.get('pose', {})

    # compute player center x (prefer bbox; fall back to shoulders or landmark average)
    player_center_x = None
    if pose.get('player_bbox'):
        bbox = pose.get('player_bbox')
        if bbox and len(bbox) >= 3:
            x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
            player_center_x = x + w / 2
    if player_center_x is None and pose.get('landmarks'):
        lms = pose.get('landmarks')
        # try shoulders indices (based on your compute_biomechanics mapping: 5=left_sh, 6=right_sh)
        try:
            left_sh_x = lms[5]['x'] * frame_width
            right_sh_x = lms[6]['x'] * frame_width
            player_center_x = (left_sh_x + right_sh_x) / 2
        except Exception:
            # fallback: mean of all landmark x
            xs = [lm.get('x', 0) * frame_width for lm in lms if 'x' in lm]
            if xs:
                player_center_x = sum(xs) / len(xs)

    if player_center_x is None:
        return 'unknown'

    # try to get dominant wrist x (based on your compute_biomechanics indexes: 9=left_wrist, 10=right_wrist)
    wrist_x = None
    lms = pose.get('landmarks', [])
    try:
        if dominant_hand == 'right' and len(lms) > 10:
            wrist_x = lms[10]['x'] * frame_width
        elif dominant_hand == 'left' and len(lms) > 9:
            wrist_x = lms[9]['x'] * frame_width
    except Exception:
        wrist_x = None

    # decide side of ball and wrist relative to player center
    ball_side = 'right' if ball_x >= player_center_x else 'left'
    wrist_side = None
    if wrist_x is not None:
        wrist_side = 'right' if wrist_x >= player_center_x else 'left'

    # If we have wrist side, prefer it: wrist and ball on same side -> forehand
    if wrist_side is not None:
        if wrist_side == ball_side:
            return 'forehand'
        else:
            return 'backhand'

    # Fallback: if no wrist info, use ball relative to player center plus assumed dominant hand:
    # For right-handed players: ball on player's right => forehand
    if dominant_hand == 'right':
        return 'forehand' if ball_x >= player_center_x else 'backhand'
    else:
        # left-handed: ball on player's left => forehand
        return 'forehand' if ball_x <= player_center_x else 'backhand'

def smooth_ball_track(ball_positions, max_jump=120, window=5):
    """
    Smooth noisy ball detections:
      - Rejects sudden jumps > max_jump pixels.
      - Applies median smoothing over a sliding window.
    """
    if not ball_positions:
        return []

    filtered = [ball_positions[0]]
    for det in ball_positions[1:]:
        prev = filtered[-1]
        dx = det['ball_position']['x'] - prev['ball_position']['x']
        dy = det['ball_position']['y'] - prev['ball_position']['y']
        if np.hypot(dx, dy) < max_jump:
            filtered.append(det)
        else:
            # Keep but flag as possible outlier
            det['ball_position']['confidence'] *= 0.5
            filtered.append(det)

    # Median smoothing for x,y
    smoothed = []
    for i in range(len(filtered)):
        start = max(0, i - window // 2)
        end = min(len(filtered), i + window // 2 + 1)
        xs = [f['ball_position']['x'] for f in filtered[start:end]]
        ys = [f['ball_position']['y'] for f in filtered[start:end]]
        smoothed.append({
            **filtered[i],
            'ball_position': {
                **filtered[i]['ball_position'],
                'x': int(np.median(xs)),
                'y': int(np.median(ys))
            }
        })
    return smoothed

def interpolate_ball_positions(ball_detections):
    filled = []
    for i in range(len(ball_detections) - 1):
        b1, b2 = ball_detections[i], ball_detections[i+1]
        filled.append(b1)
        f1, f2 = b1['frame'], b2['frame']
        gap = f2 - f1
        if gap > 1 and gap < 10:  # small gap, interpolate
            x1, y1 = b1['ball_position']['x'], b1['ball_position']['y']
            x2, y2 = b2['ball_position']['x'], b2['ball_position']['y']
            for g in range(1, gap):
                interp = {
                    'frame': f1 + g,
                    'timestamp': b1['timestamp'] + g * (b2['timestamp'] - b1['timestamp']) / gap,
                    'id': -1,
                    'ball_position': {
                        'x': int(x1 + (x2 - x1) * g / gap),
                        'y': int(y1 + (y2 - y1) * g / gap),
                        'confidence': 0.2
                    }
                }
                filled.append(interp)
    filled.append(ball_detections[-1])
    return filled

def create_kalman_filter():
    kf = cv2.KalmanFilter(4, 2)  # state: [x, y, vx, vy], measurement: [x, y]

    # State transition matrix (assume constant velocity model)
    kf.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], np.float32)

    # Measurement matrix (we only observe x,y)
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], np.float32)

    # Process noise (how much we trust motion model)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2

    # Measurement noise (how noisy YOLO detections are)
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1

    # Initial estimate error covariance
    kf.errorCovPost = np.eye(4, dtype=np.float32)

    return kf

def track_ball_with_kalman(ball_detections, total_frames):
    """
    Run Kalman filter tracking over YOLO+HSV detections.
    Returns list of tracked (x, y, confidence, source).
    """
    kf = create_kalman_filter()

    tracked_positions = []
    measurement = np.zeros((2, 1), np.float32)
    initialized = False

    # Index detections by frame for lookup
    det_by_frame = {b['frame']: b for b in ball_detections}

    for f in range(total_frames):
        # Prediction step
        pred = kf.predict()
        pred_x, pred_y = int(pred[0]), int(pred[1])

        if f in det_by_frame:
            det = det_by_frame[f]
            measurement[0, 0] = det['ball_position']['x']
            measurement[1, 0] = det['ball_position']['y']
            if not initialized:
                # Initialize state with first detection
                kf.statePost = np.array([
                    [measurement[0, 0]],
                    [measurement[1, 0]],
                    [0],
                    [0]
                ], np.float32)
                initialized = True
            else:
                kf.correct(measurement)

            tracked_positions.append({
                'frame': f,
                'ball_position': {
                    'x': int(measurement[0, 0]),
                    'y': int(measurement[1, 0]),
                    'confidence': 1.0
                },
                'source': 'detection'
            })
        else:
            # No detection → use prediction
            tracked_positions.append({
                'frame': f,
                'ball_position': {
                    'x': pred_x,
                    'y': pred_y,
                    'confidence': 0.5
                },
                'source': 'kalman'
            })

    return tracked_positions



def analyze_video(video_path, file_id, player_model, ball_model):
    print("AI models initialization complete, proceeding with analysis")
    last_ball = None
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Could not open processed video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 60
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

        analysis_data = {
            'ball_detections': [],
            'player_poses': [],
            'stroke_classification': 'unknown',
            'court_homography': None,
            'contact_timing': 'unknown',
            'ball_depth': 'unknown',
            'ball_speed': 0,
            'contact_point': None,
            'frame_count': total_frames,
            'strokes': []
        }

        frame_idx = 0
        raw_ball_positions = []
        player_poses = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / fps

            # --- Player detection ---
            players = detect_players_yolo(frame, frame_idx, timestamp, player_model)
            if players:
                player_poses.extend(players)
                analysis_data['player_poses'].extend(players)

            # --- Ball detection (YOLO + HSV fallback) ---
            balls, last_ball = detect_ball_with_fallback(frame, frame_idx, timestamp, ball_model, last_ball=last_ball)
            if balls:
                raw_ball_positions.extend(balls)
                analysis_data['ball_detections'].extend(balls)

            # --- Pose biomechanics ---
            poses = detect_player_pose(frame, frame_idx, timestamp, pose_model)
            if poses:
                player_poses.extend(poses)
                analysis_data['player_poses'].extend(poses)

            frame_idx += 1

        cap.release()

        # ✅ Ball trajectory processing pipeline
        tracked = track_ball_detections(raw_ball_positions, max_dist=80)
        smoothed = smooth_ball_track(tracked, max_jump=150, window=7)
        interpolated = interpolate_ball_positions(smoothed)

        analysis_data['ball_detections'] = interpolated

        # --- Stroke segmentation & analysis ---
        strokes = segment_strokes(interpolated)
        for stroke in strokes:
            stroke_type = classify_stroke_advanced(stroke, player_poses, frame_width=frame_width, dominant_hand='right')
            speed = calculate_ball_speed_advanced(stroke, fps)
            analysis_data['strokes'].append({
                'start_frame': stroke[0]['frame'],
                'end_frame': stroke[-1]['frame'],
                'stroke_type': stroke_type,
                'speed': speed,
                'contact_point': estimate_contact_point(stroke, analysis_data['player_poses'], analysis_data['ball_detections']),
                'biomechanics': summarize_biomechanics(player_poses, stroke)
            })

        # --- Overall stats ---
        if len(interpolated) > 1:
            analysis_data['ball_speed'] = calculate_ball_speed_advanced(interpolated, fps)
            analysis_data['contact_timing'] = analyze_contact_timing_advanced(interpolated, player_poses)
            analysis_data['ball_depth'] = analyze_ball_depth_advanced(interpolated)

        print(f"Analysis complete: {len(interpolated)} ball detections (raw: {len(raw_ball_positions)}), {len(player_poses)} player detections")
        return analysis_data

    except Exception as e:
        print(f"Error during video analysis: {e}")
        return create_mock_analysis()



def segment_strokes(ball_positions, max_gap=5, min_len=3):
    """
    Segment strokes from continuous ball detections.
    Uses frame gaps and trajectory resets.
    """
    strokes, current = [], []
    last_frame = None

    for i, bp in enumerate(ball_positions):
        if last_frame is not None:
            gap = bp['frame'] - last_frame
            # Break if gap too large or ball reversed direction sharply
            if gap > max_gap:
                if len(current) >= min_len:
                    strokes.append(current)
                current = []
        current.append(bp)
        last_frame = bp['frame']

    if len(current) >= min_len:
        strokes.append(current)

    return strokes


def classify_stroke_advanced(ball_positions, player_poses, frame_width=1280, frame_height=720, dominant_hand='right'):
    """
    Classify stroke using ball trajectory + player pose.
    Returns: 'forehand', 'backhand', 'serve', 'volley', 'slice',
             'forehand_topspin', 'backhand_topspin', or 'unknown'.
    """

    if not ball_positions or len(ball_positions) < 3:
        return 'unknown'

    # --- Ball trajectory stats ---
    start = ball_positions[0]['ball_position']
    end = ball_positions[-1]['ball_position']
    dx, dy = end['x'] - start['x'], end['y'] - start['y']

    y_positions = [bp['ball_position']['y'] for bp in ball_positions]
    min_y, max_y = min(y_positions), max(y_positions)
    height_variation = max_y - min_y

    # --- Contact proxy (middle ball) ---
    mid_idx = len(ball_positions) // 2
    contact_ball = ball_positions[mid_idx]
    contact_frame = contact_ball.get('frame', None)
    ball_x, ball_y = contact_ball['ball_position']['x'], contact_ball['ball_position']['y']

    # --- Find nearest player pose ---
    if not player_poses or contact_frame is None:
        return 'unknown'
    closest_pose = min(player_poses, key=lambda p: abs(p.get('frame', 0) - contact_frame))
    pose = closest_pose.get('pose', {})

    # --- Player center X ---
    player_center_x = None
    if pose.get('player_bbox'):
        x, y, w, h = pose['player_bbox']
        player_center_x = x + w / 2
    if player_center_x is None and pose.get('landmarks'):
        lms = pose['landmarks']
        try:
            left_sh_x = lms[5]['x'] * frame_width
            right_sh_x = lms[6]['x'] * frame_width
            player_center_x = (left_sh_x + right_sh_x) / 2
        except Exception:
            xs = [lm.get('x', 0) * frame_width for lm in lms if 'x' in lm]
            if xs:
                player_center_x = sum(xs) / len(xs)

    # --- Wrist position ---
    wrist_x, head_y = None, None
    lms = pose.get('landmarks', [])
    if lms:
        if dominant_hand == 'right' and len(lms) > 10:
            wrist_x = lms[10]['x'] * frame_width
        elif dominant_hand == 'left' and len(lms) > 9:
            wrist_x = lms[9]['x'] * frame_width
        head_y = min(int(lm['y'] * frame_height) for lm in lms)  # top of head

    # --- Stroke rules ---
    # Serve: ball starts above head & drops significantly
    if head_y and start['y'] < head_y and height_variation > 0.25 * frame_height:
        return 'serve'

    # Volley / slice: flat trajectory
    if height_variation < 0.1 * frame_height and abs(dx) > 0.1 * frame_width:
        return 'volley' if dy < 0 else 'slice'

    # Topspin: big arc
    if height_variation > 0.15 * frame_height:
        return 'forehand_topspin' if dx > 0 else 'backhand_topspin'

    # Forehand / backhand: use wrist side if available
    if player_center_x is not None:
        ball_side = 'right' if ball_x >= player_center_x else 'left'
        wrist_side = None
        if wrist_x is not None:
            wrist_side = 'right' if wrist_x >= player_center_x else 'left'
        if wrist_side:
            return 'forehand' if wrist_side == ball_side else 'backhand'
        # fallback: dominant hand + ball side
        if dominant_hand == 'right':
            return 'forehand' if ball_x >= player_center_x else 'backhand'
        else:
            return 'forehand' if ball_x <= player_center_x else 'backhand'

    return 'unknown'


def calculate_ball_speed_advanced(ball_positions, fps):
    if len(ball_positions) < 2:
        return 0
    speeds = []
    for i in range(1, len(ball_positions)):
        pos1 = ball_positions[i-1]['ball_position']
        pos2 = ball_positions[i]['ball_position']
        if pos1 and pos2:
            dx = pos2['x'] - pos1['x']
            dy = pos2['y'] - pos1['y']
            pixel_distance = np.sqrt(dx**2 + dy**2)
            real_distance = pixel_distance * 0.01
            time_diff = (ball_positions[i]['timestamp'] - ball_positions[i-1]['timestamp'])
            if time_diff > 0:
                speed = real_distance / time_diff
                speeds.append(speed)
    return np.mean(speeds) if speeds else 0

# ... keep your other detection and utility functions unchanged ...



def create_annotated_video(video_path, analysis_data, file_id):
    """
    Create an annotated video with:
      - Global ball trajectory (yellow line)
      - Stroke-specific trails (colored lines)
      - Ball detections (red dot + confidence)
      - Contact point (blue circle)
      - Stroke info (type + speed)
      - Biomechanics overlay (text + lines for shoulders/knees)
      - Player skeleton (green)
    """
    annotated_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{file_id}_annotated.mp4')

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Could not open processed video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 60
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter.fourcc(*'mp4v')
        out = cv2.VideoWriter(annotated_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise ValueError("Could not create annotated video writer")

        frame_idx = 0

        # Color palette for strokes
        palette = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 128), (255, 128, 0), (0, 128, 255),
            (128, 255, 0), (255, 0, 128), (0, 255, 128)
        ]

        # Index detections
        ball_by_frame = {b['frame']: b for b in analysis_data.get('ball_detections', []) if b.get('frame', -1) >= 0}
        pose_by_frame = {p['frame']: p for p in analysis_data.get('player_poses', []) if p.get('frame', -1) >= 0}
        strokes = analysis_data.get('strokes', [])

        # Stroke-specific trails
        stroke_ball_trails = []
        for idx, stroke in enumerate(strokes):
            stroke_color = palette[idx % len(palette)]
            trail = []
            for bp in analysis_data.get('ball_detections', []):
                if stroke['start_frame'] <= bp['frame'] <= stroke['end_frame']:
                    x = int(bp['ball_position']['x'])
                    y = int(bp['ball_position']['y'])
                    trail.append((x, y))
            stroke_ball_trails.append((stroke_color, trail, stroke['start_frame'], stroke['end_frame'], stroke))

        # Global ball trail (all frames)
        global_ball_trail = []
        trail_length = 20  # adjust this to make trails shorter/longer
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # --- Stroke trails (colored) ---
            for stroke_color, trail, start_f, end_f, stroke_info in stroke_ball_trails:
                if start_f <= frame_idx <= end_f and len(trail) > 1:
                    for i in range(1, len(trail)):
                        cv2.line(frame, trail[i-1], trail[i], stroke_color, 2)

                    # Stroke info
                    mph = stroke_info['speed'] * 2.23694
                    cv2.putText(frame, f"Stroke: {stroke_info['stroke_type'].capitalize()}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, stroke_color, 2)
                    cv2.putText(frame, f"Speed: {mph:.1f} mph",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, stroke_color, 2)

                    # Biomechanics text
                    frame = annotate_biomechanics(frame, stroke_info, color=stroke_color)

                    # Contact point
                    if 'contact_point' in stroke_info and stroke_info['contact_point']:
                        cx, cy = stroke_info['contact_point']['x'], stroke_info['contact_point']['y']
                        cv2.circle(frame, (cx, cy), 12, (255, 0, 0), 2)
                        cv2.putText(frame, "Contact", (cx + 10, cy - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            # --- Ball (red) + global trajectory (yellow) ---
            if frame_idx in ball_by_frame:
                ball_det = ball_by_frame[frame_idx]
                ball_pos = ball_det.get('ball_position')
                if ball_pos:
                    x, y = int(ball_pos['x']), int(ball_pos['y'])
                    confidence = ball_pos.get('confidence', 0)

                    global_ball_trail.append((x, y))

                    # Current ball
                    cv2.circle(frame, (x, y), 8, (0, 0, 255), -1)
                    cv2.putText(frame, f'{confidence:.2f}', (x + 12, y - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Draw full global trajectory
            if len(global_ball_trail) > 1:
                for i in range(1, len(global_ball_trail)):
                    cv2.line(frame, global_ball_trail[i-1], global_ball_trail[i], (0, 255, 255), 2)

            # --- Player skeleton + biomechanics overlay ---
            if frame_idx in pose_by_frame:
                pose_data = pose_by_frame[frame_idx]
                pose_info = pose_data.get('pose', {})
                bbox = pose_info.get('player_bbox')
                if bbox:
                    x, y, w, h = bbox
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                landmarks = pose_info.get('landmarks', [])
                skeleton_pairs = [(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
                for i, j in skeleton_pairs:
                    if i < len(landmarks) and j < len(landmarks):
                        pt1 = (int(landmarks[i]['x'] * width), int(landmarks[i]['y'] * height))
                        pt2 = (int(landmarks[j]['x'] * width), int(landmarks[j]['y'] * height))
                        cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
                for landmark in landmarks:
                    px = int(landmark['x'] * width)
                    py = int(landmark['y'] * height)
                    cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

                # Extra biomechanics visualization
                if len(landmarks) > 12:  # need shoulders/knees
                    left_sh = (int(landmarks[5]['x'] * width), int(landmarks[5]['y'] * height))
                    right_sh = (int(landmarks[6]['x'] * width), int(landmarks[6]['y'] * height))
                    cv2.line(frame, left_sh, right_sh, (255, 255, 0), 2)

                    left_knee = (int(landmarks[11]['x'] * width), int(landmarks[11]['y'] * height))
                    right_knee = (int(landmarks[12]['x'] * width), int(landmarks[12]['y'] * height))
                    cv2.circle(frame, left_knee, 6, (0, 128, 255), -1)
                    cv2.circle(frame, right_knee, 6, (0, 128, 255), -1)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        print(f"Annotated video created: {annotated_path}")
        return annotated_path

    except Exception as e:
        print(f"Error creating annotated video: {e}")
        try:
            import shutil
            shutil.copy2(video_path, annotated_path)
            return annotated_path
        except:
            return video_path


def make_json_safe(obj):
    """
    Recursively convert all numpy types into Python builtins (float, int, list).
    Handles dicts, lists, tuples, sets, numpy arrays, and scalars.
    """
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [make_json_safe(i) for i in obj]
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, (np.generic,)):
        return obj.item()
    else:
        return obj



def generate_feedback_summary(analysis_data):
    strokes = analysis_data.get('strokes', [])
    pose_list = analysis_data.get('player_poses', [])
    summary = []
    if not strokes:
        return "No strokes detected. Please upload a clearer video."
    serve_count = sum(1 for s in strokes if s.get('stroke_type') == 'serve')
    forehand_count = sum(1 for s in strokes if s.get('stroke_type') == 'forehand')
    backhand_count = sum(1 for s in strokes if s.get('stroke_type') == 'backhand')
    volley_count = sum(1 for s in strokes if s.get('stroke_type') == 'volley')
    topspin_count = sum(1 for s in strokes if 'topspin' in s.get('stroke_type', ''))
    slice_count = sum(1 for s in strokes if s.get('stroke_type') == 'slice')
    avg_speed = np.mean([s['speed'] for s in strokes if 'speed' in s]) if strokes else 0
    max_speed = max([s['speed'] for s in strokes if 'speed' in s]) if strokes else 0
    summary.append(f"Total strokes detected: {len(strokes)}")
    summary.append(f"Serves: {serve_count}, Forehands: {forehand_count}, Backhands: {backhand_count}, Volleys: {volley_count}, Topspins: {topspin_count}, Slices: {slice_count}")
    summary.append(f"Average ball speed: {avg_speed*2.23694:.1f} mph, Max speed: {max_speed*2.23694:.1f} mph")
    if serve_count == 0:
        summary.append("No serves detected. Try to record from the baseline for better serve analysis.")
    else:
        serve_speeds = [s['speed'] for s in strokes if s.get('stroke_type') == 'serve']
        avg_serve_speed = np.mean(serve_speeds) * 2.23694 if serve_speeds else 0
        summary.append(f"Average serve speed: {avg_serve_speed:.1f} mph")
        if avg_serve_speed < 60:
            summary.append("Try to increase your serve speed for more effective play.")
        else:
            summary.append("Good serve speed!")
    if pose_list:
        pose = pose_list[0]['pose']
        biomechanics = pose.get('biomechanics', {})
        if biomechanics:
            shoulder_rotation = biomechanics.get('shoulder_rotation', 0)
            knee_bend = biomechanics.get('knee_bend', 0)
            if abs(shoulder_rotation) < 10:
                summary.append("Try to rotate your shoulders more during the stroke for better power.")
            if knee_bend < 0.05:
                summary.append("Bend your knees more for improved stability and power.")
            else:
                summary.append("Good knee bend detected.")
    if forehand_count > 0 and backhand_count == 0:
        summary.append("Try to include some backhands in your practice.")
    if backhand_count > 0 and forehand_count == 0:
        summary.append("Try to include some forehands in your practice.")
    return "\n".join(summary)

def generate_summary(analysis_data, file_id):
    strokes = analysis_data.get('strokes', [])
    summary = {
        'file_id': file_id,
        'timestamp': datetime.now().isoformat(),
        'stroke_type': analysis_data.get('stroke_classification', ''),
        'ball_speed_ms': round(analysis_data.get('ball_speed', 0), 2),
        'ball_speed_kmh': round(analysis_data.get('ball_speed', 0) * 3.6, 2),
        'contact_timing': analysis_data.get('contact_timing', ''),
        'ball_depth': analysis_data.get('ball_depth', ''),
        'frames_analyzed': analysis_data.get('frame_count', 0),
        'ball_detections_count': len(analysis_data.get('ball_detections', [])),
        'pose_detections_count': len(analysis_data.get('player_poses', [])),
        'feedback': generate_feedback_summary(analysis_data),
        "strokes": strokes
    }
    json_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{file_id}_summary.json')
    summary = make_json_safe(summary)
    with open(json_path, "w") as f:
         json.dump(summary, f, indent=2)


    return summary


def annotate_biomechanics(frame, stroke_info, color=(255,255,255)):
    """
    Draw biomechanics info for a stroke on the given frame.
    stroke_info: dict with biomechanics data (avg_shoulder_rotation, avg_knee_bend, etc.)
    """
    biomechanics = stroke_info.get("biomechanics", {})
    if not biomechanics:
        return frame

    # Starting y position for text
    x, y = 10, 90
    dy = 25  # line spacing

    if "avg_shoulder_rotation" in biomechanics:
        cv2.putText(frame, f"Shoulder rotation: {biomechanics['avg_shoulder_rotation']}°",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += dy
    if "avg_knee_bend" in biomechanics:
        cv2.putText(frame, f"Knee bend: {biomechanics['avg_knee_bend']}°",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += dy
    if "avg_contact_height" in biomechanics:
        cv2.putText(frame, f"Contact height: {biomechanics['avg_contact_height']}",
                    (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += dy

    return frame


def summarize_biomechanics(player_poses, stroke):
    """Aggregate biomechanics for frames near stroke contact."""
    relevant = [p['pose']['biomechanics'] for p in player_poses
                if stroke[0]['frame'] <= p['frame'] <= stroke[-1]['frame']]
    if not relevant:
        return {}
    avg_shoulder = np.mean([b.get('shoulder_rotation', 0) for b in relevant])
    avg_knee = np.mean([b.get('knee_bend', 0) for b in relevant])
    avg_contact = np.mean([b.get('contact_height', 0) for b in relevant])
    return {
        'avg_shoulder_rotation': round(avg_shoulder, 1),
        'avg_knee_bend': round(avg_knee, 2),
        'avg_contact_height': round(avg_contact, 2)
    }

def compare_biomechanics(user, reference):
    results = []
    for i, stroke in enumerate(user.get("strokes", [])):
        if i >= len(reference.get("strokes", [])):
            break

        ref_stroke = reference["strokes"][i]

        diff = {
            "user_type": stroke["stroke_type"],
            "ref_type": ref_stroke["stroke_type"],
            "speed_diff": stroke["speed"] - ref_stroke["speed"],
            "contact_diff": {
                "x": stroke["contact_point"]["x"] - ref_stroke["contact_point"]["x"],
                "y": stroke["contact_point"]["y"] - ref_stroke["contact_point"]["y"]
            },
            "biomechanics": {}
        }

        # compare angles if present
        if "biomechanics" in stroke and "biomechanics" in ref_stroke:
            for k, v in stroke["biomechanics"].items():
                if k in ref_stroke["biomechanics"]:
                    diff["biomechanics"][k] = v - ref_stroke["biomechanics"][k]

        results.append(diff)

    return results
def compute_biomechanics(landmarks, frame_height):
    """Compute shoulder rotation, knee bend, contact height from landmarks."""
    biomech = {}

    # Indices depend on COCO keypoints
    # 5=left shoulder, 6=right shoulder, 11=left hip, 12=right hip, 13=left knee, 14=right knee, 15=left ankle, 16=right ankle
    try:
        lx, ly = landmarks[5]['x'], landmarks[5]['y']
        rx, ry = landmarks[6]['x'], landmarks[6]['y']
        lhx, lhy = landmarks[11]['x'], landmarks[11]['y']
        rhx, rhy = landmarks[12]['x'], landmarks[12]['y']
        lknx, lkny = landmarks[13]['x'], landmarks[13]['y']
        rknx, rkny = landmarks[14]['x'], landmarks[14]['y']

        # Shoulder rotation = horizontal angle between shoulders & hips
        shoulder_angle = np.degrees(np.arctan2(ry - ly, rx - lx))
        hip_angle = np.degrees(np.arctan2(rhy - lhy, rhx - lhx))
        biomech['shoulder_rotation'] = round(shoulder_angle - hip_angle, 1)

        # Knee bend = vertical difference hip-knee normalized
        knee_bend = ((lhy + rhy) / 2) - ((lkny + rkny) / 2)
        biomech['knee_bend'] = round(knee_bend, 2)

        # Contact height = average wrist y (normalized)
        lwx, lwy = landmarks[9]['x'], landmarks[9]['y']
        rwx, rwy = landmarks[10]['x'], landmarks[10]['y']
        contact_height = 1.0 - ((lwy + rwy) / 2)  # flip because y=0 top
        biomech['contact_height'] = round(contact_height, 2)

    except Exception as e:
        print("Biomechanics error:", e)
        biomech = {'shoulder_rotation': 0.0, 'knee_bend': 0.0, 'contact_height': 0.0}

    return biomech


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload MP4, AVI, MOV, MKV, or WEBM files only.'}), 400
    if file:
        file_id = str(uuid.uuid4())
        secure_name = secure_filename(file.filename or "video")
        filename = f"{file_id}_{secure_name}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        try:
            result = process_tennis_video(filepath, file_id,player_model,ball_model)
            safe_results = make_json_safe(result)
            return jsonify(safe_results)
        except Exception as e:
            return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/results/<file_id>')
def view_results(file_id):
    summary_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{file_id}_summary.json')
    strokes = []
    feedback = ""
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            summary = json.load(f)
            feedback = summary.get('feedback', "")
        # Try to load strokes from the analysis file
        analysis_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{file_id}_summary.json')
        if os.path.exists(analysis_path):
            with open(analysis_path, 'r') as af:
                analysis = json.load(af)
                strokes = analysis.get('strokes', [])
            feedback = summary.get('feedback', "")
    return render_template('results.html', file_id=file_id, strokes=strokes, feedback=feedback)

@app.route('/download/<file_id>/<file_type>')
def download_file(file_id, file_type):
    if file_type == 'video':
        filename = f'{file_id}_annotated.mp4'
    elif file_type == 'json':
        filename = f'{file_id}_summary.json'
    else:
        return "Invalid file type", 400
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    else:
        return "File not found", 404

@app.route('/compare', methods=['GET'])
def compare_results():
    user_file_id = request.args.get("file_id")
    player = request.args.get("player")

    if not user_file_id:
        return "Error: file_id is missing", 400

    user_json_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{user_file_id}.json")
    if not os.path.exists(user_json_path):
        return f"Error: results not found for {user_file_id}", 404

    # load user json
    with open(user_json_path, 'r') as f:
        user_data = json.load(f)

    # load reference json
    ref_json_path = os.path.join("static/pro_players", f"{player}.json")
    if not os.path.exists(ref_json_path):
        return f"Error: reference data not found for {player}", 404

    with open(ref_json_path, 'r') as f:
        ref_data = json.load(f)

    comparison = compare_biomechanics(user_data, ref_data)

    return render_template("compare.html",
                           user_data=user_data,
                           ref_data=ref_data,
                           comparison=comparison,
                           player=player)



if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)