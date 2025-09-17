# -*- coding: utf-8 -*-
"""
Contador de sentadillas + análisis de trayectoria de barra (Bar Path) + resumen técnico.
Versión parcheada: histéresis de lado, mezcla por visibilidad, tolerancia a pérdidas,
interpolación de huecos, y bar path más robusto (CLAHE + ROI + reseed periódico).
"""

import os
import cv2
import math
import numpy as np
import mediapipe as mp
from math import acos, degrees
from collections import deque
import argparse

mp_pose = mp.solutions.pose

# ---------------------- Visual helpers ----------------------

def draw_translucent_panel(img, p1, p2, color=(15, 15, 15), alpha=0.55):
    overlay = img.copy()
    cv2.rectangle(overlay, p1, p2, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)

def draw_translucent_polyline(img, pts, color=(0, 255, 0), thickness=3, alpha=0.35):
    if len(pts) < 2: return
    overlay = img.copy()
    for i in range(1, len(pts)):
        cv2.line(overlay, pts[i-1], pts[i], color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)

# ---------------------- Angle & filters ----------------------

def angle_3d(a, b, c):
    v1 = a - b; v2 = c - b
    n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0: return None
    cos_val = np.dot(v1, v2) / (n1 * n2)
    cos_val = np.clip(cos_val, -1.0, 1.0)
    return degrees(acos(cos_val))

def angle_2d(a, b, c):
    v1 = a - b; v2 = c - b
    n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0: return None
    cos_val = np.dot(v1, v2) / (n1 * n2)
    cos_val = np.clip(cos_val, -1.0, 1.0)
    return degrees(acos(cos_val))

class AngleFilter:
    def __init__(self, win=7, alpha=0.20):  # suaviza un poco más
        self.buf = deque(maxlen=win); self.alpha = alpha; self.ema=None
    def push(self, x):
        if x is None: return self.ema
        self.buf.append(x)
        med = float(np.median(self.buf))
        self.ema = med if self.ema is None else self.alpha*med + (1-self.alpha)*self.ema
        return self.ema

# ---------------------- Bar path metrics ----------------------

def _points_in_ring(gray, cx, cy, r):
    h, w = gray.shape[:2]
    r_in, r_out = max(4, int(r*0.45)), int(r*0.95)
    Y, X = np.ogrid[:h, :w]
    mask = ((X-cx)**2 + (Y-cy)**2 >= r_in*r_in) & ((X-cx)**2 + (Y-cy)**2 <= r_out*r_out)
    ring = np.zeros_like(gray); ring[mask] = 255
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.01, minDistance=7, mask=ring)
    return pts

def _fit_vertical_metrics(path_xy, frame_w):
    arr = np.array(path_xy, dtype=np.float32)
    if arr.shape[0] < 5:
        return dict(ok=False, rms_px=None, maxdev_px=None, tilt_deg=None, range_v_px=None, score=None)
    x = arr[:,0]; y = arr[:,1]
    a, b = np.polyfit(y, x, 1)  # x ≈ a*y + b (vertical ideal → a≈0)
    x_hat = a*y + b
    resid = x - x_hat
    rms = float(np.sqrt(np.mean(resid**2)))
    maxdev = float(np.max(np.abs(resid)))
    tilt = abs(math.degrees(math.atan(a)))
    v_range = float(np.max(y) - np.min(y))
    rms_pct = 100.0 * rms / frame_w
    score = max(0.0, 100.0 - 2.0*tilt - 4.0*rms_pct)
    return dict(ok=True, rms_px=rms, maxdev_px=maxdev, tilt_deg=tilt, range_v_px=v_range, score=score)

def _path_length(seg):
    arr = np.asarray(seg, dtype=np.float32)
    if len(arr) < 2: return 0.0
    d = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    return float(d.sum())

def _rep_metrics(seg, frame_w):
    base = _fit_vertical_metrics(seg, frame_w)
    arr = np.asarray(seg, dtype=np.float32)
    if len(arr) >= 2:
        path_len = _path_length(arr)
        v_range = float(np.max(arr[:,1]) - np.min(arr[:,1]))
        excess = max(0.0, path_len - v_range)
        eff = 100.0 * (v_range / max(path_len, 1e-6))
    else:
        path_len = v_range = excess = eff = 0.0
    return {
        "path_len_px": path_len,
        "vert_range_px": v_range,
        "excess_path_px": excess,
        "efficiency_pct": eff,
        "rms_px": base.get("rms_px"),
        "tilt_deg": base.get("tilt_deg"),
    }

# ---------------------- Bar tracker (robusto) ----------------------

class BarPathTracker:
    def __init__(self, enable=False, init_xyR=None):
        self.enable = enable
        self.center = None
        self.r = None
        self.prev_gray = None
        self.points = None
        self.path = deque(maxlen=8000)
        self.seg_actual = []
        self.segmentos = []
        self.lost = 0
        self.max_lost = 10
        self.frame_idx = 0
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        if init_xyR is not None:
            self.center = (float(init_xyR[0]), float(init_xyR[1]))
            self.r = float(init_xyR[2])

    def begin_rep(self):
        if not self.enable: return
        self.seg_actual = []
        self.path = deque(maxlen=8000)

    def end_rep(self):
        if not self.enable: return
        if len(self.seg_actual) >= 5:
            self.segmentos.append(self.seg_actual)
        self.seg_actual = []
        self.path = deque(maxlen=8000)

    def _seed_points(self, gray):
        if self.center is None or self.r is None: 
            return False
        cx, cy = int(self.center[0]), int(self.center[1])
        pts = _points_in_ring(gray, cx, cy, max(10, int(self.r)))
        if pts is None or len(pts) < 8:
            pts = []
            for ang in np.linspace(0, 2*np.pi, 24, endpoint=False):
                pts.append([[cx + 0.7*self.r*np.cos(ang), cy + 0.7*self.r*np.sin(ang)]])
            pts = np.array(pts, dtype=np.float32)
        self.points = pts.astype(np.float32)
        return True

    def update(self, frame, draw=True):
        if not self.enable:
            return None, frame
        self.frame_idx += 1

        gray_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self.clahe.apply(gray_raw)  # mejora contraste del disco

        # primer frame
        if self.prev_gray is None:
            self.prev_gray = gray
            if self.points is None and not self._seed_points(gray):
                return None, frame

        # ROI alrededor del último centro (reduce “enganchar” el rack)
        use_roi = self.center is not None
        if use_roi:
            cx, cy = map(int, self.center)
            r = int(max(12, self.r if self.r else 24))
            x0, y0 = max(0, cx-3*r), max(0, cy-3*r)
            x1, y1 = min(gray.shape[1], cx+3*r), min(gray.shape[0], cy+3*r)
            roi_prev = self.prev_gray[y0:y1, x0:x1]
            roi_cur  = gray[y0:y1,  x0:x1]
            # trasladar puntos a coords ROI
            rel_pts = self.points.copy()
            rel_pts[:,:,0] -= x0
            rel_pts[:,:,1] -= y0
        else:
            roi_prev, roi_cur = self.prev_gray, gray
            rel_pts = self.points

        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            roi_prev, roi_cur, rel_pts, None,
            winSize=(21,21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        good_new = nxt[st==1] if nxt is not None else None

        if good_new is None or len(good_new) < 6:
            self.lost += 1
            # intentar re-sembrar
            self._seed_points(gray)
        else:
            # volver a coords de frame si usamos ROI
            if use_roi:
                good_new = good_new.reshape(-1,2)
                good_new[:,0] += x0
                good_new[:,1] += y0
                self.points = good_new.reshape(-1,1,2)
            else:
                self.points = good_new.reshape(-1,1,2)
            self.prev_gray = gray
            self.lost = 0
            cxy = np.median(self.points.reshape(-1,2), axis=0)
            self.center = (float(cxy[0]), float(cxy[1]))

        # re-seed periódico para evitar degradación
        if self.frame_idx % 45 == 0:
            self._seed_points(gray)

        if self.center is not None:
            p = (int(self.center[0]), int(self.center[1]))
            self.path.append(p); self.seg_actual.append(p)

        if draw and len(self.path) >= 2:
            draw_translucent_polyline(frame, list(self.path), color=(0,255,0), thickness=3, alpha=0.35)
            cv2.circle(frame, (int(self.center[0]), int(self.center[1])), 4, (0,255,0), -1)
            if self.r is not None:
                cv2.circle(frame, (int(self.center[0]), int(self.center[1])), int(self.r), (0,255,0), 1)

        return self.center, frame

# ---------------------- Depth assessment ----------------------

def depth_assessment(avg_min_angle):
    if avg_min_angle is None:
        return None, None
    if avg_min_angle <= 85:    # profundo
        label = "profundo"
        msg = (f"Tu ángulo de bajada promedio es {avg_min_angle:.1f}°. "
               "Es una sentadilla profunda. Vigila neutro lumbar y rodillas siguiendo la punta del pie.")
    elif avg_min_angle <= 100: # adecuado / paralelo
        label = "adecuado"
        msg = (f"Tu ángulo de bajada promedio es {avg_min_angle:.1f}°. "
               "Cerca de paralelo. Mantén tensión abdominal y trayectoria vertical de la barra.")
    else:                      # poco profundo
        label = "poco profundo"
        msg = (f"Tu ángulo de bajada promedio es {avg_min_angle:.1f}°. "
               "Bajada corta; considera reducir carga o usar caja como referencia.")
    return label, msg

# ---------------------- Utilidad: rellenar huecos en serie ----------------------

def fill_short_gaps(arr, max_gap=7):
    """Rellena NaNs mediante interpolación lineal para huecos cortos."""
    x = np.array(arr, dtype=np.float32)
    idx = np.arange(len(x))
    mask = ~np.isnan(x)
    if mask.sum() < 2:
        return arr
    x[~mask] = np.interp(idx[~mask], idx[mask], x[mask])
    return x.tolist()

# ---------------------- Main processing ----------------------

def process_video(input_path, output_path=None, show_progress=True,
                  enable_bar=False, bar_xyR=None):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"No se encontró el archivo: {input_path}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir el video.")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = base + "_procesado.mp4"

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Conteo / estado
    count = 0; phase_up_ok = 0; phase_down_ok = 0; up = False; down = False
    filt = AngleFilter(win=7, alpha=0.20)
    last_good_angle = None; lost_frames = 0; HOLD_WHEN_LOST = 15  # más tolerante

    # lado y mezclado por visibilidad
    side = "right"; stick_frames = 0; STICK_MAX = 24
    TH_UP = 160; TH_DOWN = 95; DWELL_FRAMES = 5  # box squat friendly

    bar = BarPathTracker(enable=enable_bar, init_xyR=bar_xyR)
    rep_metrics = []

    # Para ángulos por repetición
    collecting = False
    current_rep_angles = []
    rep_min_angles = []

    with mp_pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        min_detection_confidence=0.60, min_tracking_confidence=0.60, enable_segmentation=False
    ) as pose:

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_idx += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            output = frame.copy()

            # --- Bar path primero ---
            if enable_bar:
                _, output = bar.update(output, draw=True)

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                def side_data(which):
                    hip,knee,ankle = (24,26,28) if which=="right" else (23,25,27)
                    v = min(lm[hip].visibility, lm[knee].visibility, lm[ankle].visibility)
                    p1_2d = np.array([lm[hip].x*width, lm[hip].y*height], dtype=np.float32)
                    p2_2d = np.array([lm[knee].x*width, lm[knee].y*height], dtype=np.float32)
                    p3_2d = np.array([lm[ankle].x*width, lm[ankle].y*height], dtype=np.float32)
                    if results.pose_world_landmarks is not None:
                        wl = results.pose_world_landmarks.landmark
                        p1_3d = np.array([wl[hip].x, wl[hip].y, wl[hip].z], dtype=np.float32)
                        p2_3d = np.array([wl[knee].x, wl[knee].y, wl[knee].z], dtype=np.float32)
                        p3_3d = np.array([wl[ankle].x, wl[ankle].y, wl[ankle].z], dtype=np.float32)
                        ang = angle_3d(p1_3d, p2_3d, p3_3d)
                    else:
                        ang = angle_2d(p1_2d, p2_2d, p3_2d)
                    return ang, v, (int(p1_2d[0]),int(p1_2d[1])), (int(p2_2d[0]),int(p2_2d[1])), (int(p3_2d[0]),int(p3_2d[1]))

                angle_r, vis_r, hr, kr, ar = side_data("right")
                angle_l, vis_l, hl, kl, al = side_data("left")

                # --- elegir lado con histéresis y mezclar por visibilidad ---
                vr, vl = vis_r or 0.0, vis_l or 0.0
                best_side = "right" if vr >= vl else "left"
                if side != best_side:
                    if stick_frames >= STICK_MAX or (abs(vr - vl) > 0.25):
                        side = best_side; stick_frames = 0
                else:
                    stick_frames += 1

                def blend_angles(a, b, wa, wb):
                    if a is None and b is None: return None
                    if a is None: return b
                    if b is None: return a
                    s = max(1e-6, wa + wb)
                    return (wa*a + wb*b) / s

                # pesos = visibilidad por encima de 0.4
                wa = max(0.0, vr - 0.40)
                wb = max(0.0, vl - 0.40)
                angle_mixed = blend_angles(angle_r, angle_l, wa, wb)
                angle_raw = angle_mixed if angle_mixed is not None else (angle_r if side=="right" else angle_l)
                h_xy,k_xy,a_xy = (hr,kr,ar) if side=="right" else (hl,kl,al)
                vscore = max(vr, vl)

                # mantener último ángulo bueno si se pierde poco tiempo
                if angle_raw is not None and vscore >= 0.45:
                    lost_frames = 0
                    angle = filt.push(angle_raw)
                    last_good_angle = angle
                else:
                    lost_frames += 1
                    angle = last_good_angle if lost_frames <= HOLD_WHEN_LOST else None

                if angle is not None:
                    # ----- eventos de rep -----
                    phase_up_ok   = phase_up_ok + 1 if angle >= TH_UP else 0
                    phase_down_ok = phase_down_ok + 1 if angle <= TH_DOWN else 0

                    # start: comienza la bajada
                    if phase_down_ok == 1 and phase_up_ok == 0:
                        collecting = True
                        current_rep_angles = []
                        if enable_bar: bar.begin_rep()

                    if collecting:
                        # guarda NaN si está perdido (para interpolar luego)
                        current_rep_angles.append(float(angle) if angle is not None else float('nan'))

                    if phase_up_ok >= DWELL_FRAMES: 
                        up = True
                    if up and not down and phase_down_ok >= DWELL_FRAMES: 
                        down = True
                    if up and down and phase_up_ok >= DWELL_FRAMES:
                        # fin de rep (subiste y volviste arriba)
                        count += 1
                        up = down = False
                        phase_up_ok = phase_down_ok = 0

                        # ángulo mínimo de la rep con interpolación de huecos cortos
                        if collecting and len(current_rep_angles) > 0:
                            filled = fill_short_gaps(current_rep_angles, max_gap=7)
                            rep_min_angles.append(float(np.nanmin(filled)))
                        collecting = False

                        # métricas de bar path
                        if enable_bar:
                            bar.end_rep()
                            if bar.segmentos:
                                m = _rep_metrics(bar.segmentos[-1], width)
                                m["rep"] = len(bar.segmentos)
                                if len(rep_min_angles) >= m["rep"]:
                                    m["min_angle_deg"] = rep_min_angles[m["rep"]-1]
                                else:
                                    m["min_angle_deg"] = None
                                rep_metrics.append(m)

                # Dibujo pierna
                if angle is not None:
                    aux = np.zeros_like(output)
                    cv2.line(aux, h_xy, k_xy, (255,255,0), 20)
                    cv2.line(aux, k_xy, a_xy, (255,255,0), 20)
                    cv2.line(aux, h_xy, a_xy, (255,255,0), 5)
                    pts = np.array([h_xy, k_xy, a_xy])
                    cv2.fillPoly(aux, [pts], (128,0,250))
                    output = cv2.addWeighted(output, 1.0, aux, 0.7, 0)
                    cv2.circle(output, h_xy, 6, (0,255,255), 4)
                    cv2.circle(output, k_xy, 6, (128,0,250), 4)
                    cv2.circle(output, a_xy, 6, (255,191,0), 4)

                # HUD
                panel_h = 160 if enable_bar else 112
                draw_translucent_panel(output, (8,8), (380, panel_h))
                cv2.putText(output, f"Lado: {side}", (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if last_good_angle is not None:
                    cv2.putText(output, f"Angulo: {int(last_good_angle)}", (18, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 0, 250), 2)
                cv2.putText(output, f"Reps: {count}", (18, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

                if enable_bar and len(bar.path) > 5:
                    m_now = _fit_vertical_metrics(list(bar.path)[-min(150, len(bar.path)):], width)
                    if m_now["ok"]:
                        cv2.putText(output, f"Bar RMS: {m_now['rms_px']:.1f}px  Tilt: {m_now['tilt_deg']:.1f}°",
                                    (18, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (0, 255, 0), 2)
            else:
                lost_frames += 1

            out.write(output)
            if show_progress and frame_idx % 150 == 0:
                print(f"Procesados {frame_idx} frames...")

    cap.release(); out.release()

    # Si no hubo bar path, igual añadimos min_angle a rep_metrics (solo con ángulo)
    if not enable_bar and len(rep_min_angles) > 0:
        for i, mmin in enumerate(rep_min_angles, 1):
            rep_metrics.append({
                "rep": i,
                "path_len_px": 0.0,
                "vert_range_px": 0.0,
                "excess_path_px": 0.0,
                "efficiency_pct": None,
                "rms_px": None,
                "tilt_deg": None,
                "min_angle_deg": mmin
            })

    # Resumen técnico
    avg_min = float(np.mean(rep_min_angles)) if len(rep_min_angles) > 0 else None
    depth_label, depth_message = depth_assessment(avg_min)

    best_rep = worst_rep = None
    best_eff = worst_eff = None
    effs = [(m["rep"], m["efficiency_pct"]) for m in rep_metrics if m["efficiency_pct"] is not None]
    if effs:
        best_rep, best_eff = max(effs, key=lambda x: x[1])
        worst_rep, worst_eff = min(effs, key=lambda x: x[1])

    summary = {
        "best_rep": best_rep,
        "best_efficiency_pct": best_eff,
        "worst_rep": worst_rep,
        "worst_efficiency_pct": worst_eff,
        "avg_min_knee_angle": avg_min,
        "depth_label": depth_label,
        "depth_message": depth_message
    }

    print(f"\nListo. Video guardado en: {output_path}")
    print(f"Repeticiones contadas: {count}")
    if depth_message:
        print("Resumen profundidad:", depth_message)
    if best_rep is not None:
        print(f"Más eficiente: rep {best_rep} ({best_eff:.1f}%) | Menos eficiente: rep {worst_rep} ({worst_eff:.1f}%)")

    return output_path, count, rep_metrics, summary

# ---------------------- CLI ----------------------

def parse_xyR(s):
    try:
        x, y, r = [int(v.strip()) for v in s.split(",")]
        return (x, y, r)
    except Exception:
        raise argparse.ArgumentTypeError("Formato --bar-xy debe ser x,y,r (enteros).")

def main():
    parser = argparse.ArgumentParser(description="Contador + bar path + resumen técnico (parcheado).")
    parser.add_argument("input", nargs="?", help="Ruta del video de entrada")
    parser.add_argument("-o", "--output", help="Ruta del video de salida (mp4)", default=None)
    parser.add_argument("--no-progress", action="store_true", help="No mostrar progreso en consola")
    parser.add_argument("--picker", action="store_true", help="Abrir selector de archivo si no pasas ruta")
    parser.add_argument("--barpath", action="store_true", help="Activar analisis de trayectoria de la barra")
    parser.add_argument("--bar-xy", type=parse_xyR, help="Centro y radio del disco: x,y,r")
    args = parser.parse_args()

    input_path = args.input
    if args.picker and input_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk(); root.withdraw()
            input_path = filedialog.askopenfilename(
                title="Selecciona un video",
                filetypes=[("Videos", "*.mp4;*.mov;*.avi;*.mkv"), ("Todos", "*.*")]
            )
        except Exception as e:
            print("No se pudo abrir el selector de archivos:", e)

    if not input_path:
        print("Debes indicar la ruta del video, o usar --picker para seleccionarlo.")
        return

    output_path, count, rep_metrics, summary = process_video(
        input_path, args.output, show_progress=not args.no_progress,
        enable_bar=args.barpath, bar_xyR=args.bar_xy
    )
    print("\nMétricas por repetición:")
    for m in rep_metrics:
        print(f"  Rep {m['rep']:>2}: eff={m['efficiency_pct'] if m['efficiency_pct'] is not None else '-':>5}%, "
              f"exceso={m['excess_path_px']:.1f}px, RMS={m['rms_px'] if m['rms_px'] is not None else 0:.1f}px, "
              f"tilt={m['tilt_deg'] if m['tilt_deg'] is not None else 0:.1f}°, minAng={m['min_angle_deg']:.1f}°")
    if summary["depth_message"]:
        print("\n", summary["depth_message"])

if __name__ == "__main__":
    main()
