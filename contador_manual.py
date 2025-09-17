# -*- coding: utf-8 -*-
"""
Manual robusto (articulaciones) + BarPath IDENTICO al de contador_squat.

API estable:
process_video_manual(input_path, output_path, hip_xy, knee_xy, ankle_xy, bar_xyR=None, show_progress=False)
-> (output_path, count, rep_metrics, summary)
"""
import os, cv2, math
import numpy as np
from collections import deque

# --- importamos el MISMO tracker y métricas de barra que usa contador_squat ---
from contador_squat import BarPathTracker, _rep_metrics, _fit_vertical_metrics

# ---------- util ----------
def draw_panel(img, p1, p2, color=(15,15,15), alpha=0.55):
    ov = img.copy(); cv2.rectangle(ov, p1, p2, color, -1); cv2.addWeighted(ov, alpha, img, 1-alpha, 0, dst=img)

def draw_poly(img, pts, color=(0,255,0), thickness=3, alpha=0.35):
    if len(pts) < 2: return
    ov = img.copy()
    for i in range(1, len(pts)): cv2.line(ov, pts[i-1], pts[i], color, thickness, cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, img, 1-alpha, 0, dst=img)

def angle(a,b,c):
    a,b,c = np.float32(a),np.float32(b),np.float32(c)
    v1, v2 = a-b, c-b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1==0 or n2==0: return None
    cosv = np.clip(np.dot(v1,v2)/(n1*n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosv)))

def depth_assessment(avg_min_angle):
    if avg_min_angle is None: return None, None
    if avg_min_angle <= 85:  return "profundo", f"Ángulo promedio {avg_min_angle:.1f}° (profundo)."
    if avg_min_angle <= 100: return "adecuado", f"Ángulo promedio {avg_min_angle:.1f}° (cerca de paralelo)."
    return "poco profundo", f"Ángulo promedio {avg_min_angle:.1f}° (sobre paralelo)."

# ---------- tracker multipunto para articulaciones ----------
class RobustJoint:
    """
    Multipunto con LK + ROI + clamp de salto + FB-check ligero para evitar saltos.
    """
    def __init__(self, xy, patch=18, npts=18, max_step=40, fb_thr=1.6):
        self.c = (float(xy[0]), float(xy[1]))
        self.patch = int(patch)
        self.npts = int(npts)
        self.max_step = float(max_step)
        self.fb_thr = float(fb_thr)
        self.prev = None
        self.points = None
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        self.lk = dict(winSize=(21,21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def _seed(self, gray):
        cx, cy = map(int, self.c)
        r = max(8, self.patch)
        pts = []
        for ang in np.linspace(0, 2*np.pi, self.npts, endpoint=False):
            pts.append([[cx + 0.6*r*np.cos(ang), cy + 0.6*r*np.sin(ang)]])
        for dx,dy in [(0,0),(0,0.35*r),(0,-0.35*r),(0.35*r,0),(-0.35*r,0)]:
            pts.append([[cx+dx, cy+dy]])
        self.points = np.array(pts, dtype=np.float32)

    def _roi(self, g, radius_mult=3):
        h,w = g.shape[:2]
        cx,cy = map(int, self.c)
        r = int(max(10, self.patch))
        x0,y0 = max(0, cx-radius_mult*r), max(0, cy-radius_mult*r)
        x1,y1 = min(w, cx+radius_mult*r), min(h, cy+radius_mult*r)
        return (x0,y0,x1,y1)

    def update(self, frame_gray):
        g = self.clahe.apply(frame_gray)
        if self.prev is None:
            self.prev = g
            if self.points is None: self._seed(g)
            return self.c

        x0,y0,x1,y1 = self._roi(g, 3)
        rp, rc = self.prev[y0:y1, x0:x1], g[y0:y1, x0:x1]
        rel = self.points.copy(); rel[:,:,0]-=x0; rel[:,:,1]-=y0

        fwd, st1, _ = cv2.calcOpticalFlowPyrLK(rp, rc, rel, None, **self.lk)
        if fwd is None:
            self.prev = g; self._seed(g); return self.c

        bwd, st2, _ = cv2.calcOpticalFlowPyrLK(rc, rp, fwd, None, **self.lk)

        rel2 = rel.reshape(-1,2); f2 = fwd.reshape(-1,2); b2 = bwd.reshape(-1,2)
        fb_err = np.linalg.norm(rel2 - b2, axis=1)
        disp = np.linalg.norm(f2 - rel2, axis=1)

        good = (st1.flatten()==1) & (st2.flatten()==1) & (fb_err < self.fb_thr) & (disp < self.max_step)
        cand = f2[good] if good.any() else f2
        cand[:,0]+=x0; cand[:,1]+=y0
        new_c = np.median(cand, axis=0)

        self.c = (float(new_c[0]), float(new_c[1]))
        self.points = cand.reshape(-1,1,2).astype(np.float32)
        self.prev = g
        return self.c

# ---------- core ----------
def process_video_manual(input_path, output_path,
                         hip_xy, knee_xy, ankle_xy,
                         bar_xyR=None, show_progress=False):
    if not os.path.exists(input_path): raise FileNotFoundError("No se encontró el archivo de video")
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened(): raise RuntimeError("No se pudo abrir el video.")
    w,h = int(cap.get(3)), int(cap.get(4)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
    if not out.isOpened(): raise RuntimeError("No se pudo crear el archivo de salida.")

    # articulaciones robustas
    hipT = RobustJoint(hip_xy, patch=18, npts=18)
    kneeT = RobustJoint(knee_xy, patch=18, npts=18)
    ankleT= RobustJoint(ankle_xy, patch=18, npts=18)

    # --- BAR PATH: exactamente el mismo del contador_squat ---
    bar = BarPathTracker(enable=(bar_xyR is not None), init_xyR=bar_xyR) if bar_xyR else None

    # conteo
    TH_UP, TH_DOWN, DWELL = 160, 95, 5
    count=0; up=False; down=False; phase_up_ok=phase_down_ok=0
    rep_min_angles=[]; current=[]
    rep_metrics_list=[]
    collecting=False  # para segmentar reps de bar path

    frame_idx=0
    while True:
        ok, frame = cap.read()
        if not ok: break
        frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # actualizar articulaciones
        hip = hipT.update(gray)
        knee = kneeT.update(gray)
        ankle= ankleT.update(gray)

        # dibujar pierna
        ov = np.zeros_like(frame)
        cv2.line(ov, tuple(map(int,hip)), tuple(map(int,knee)), (255,255,0), 20)
        cv2.line(ov, tuple(map(int,knee)), tuple(map(int,ankle)), (255,255,0), 20)
        cv2.line(ov, tuple(map(int,hip)), tuple(map(int,ankle)), (255,255,0), 5)
        cv2.fillPoly(ov, [np.int32([hip,knee,ankle])], (128,0,250))
        frame = cv2.addWeighted(frame, 1.0, ov, 0.7, 0)
        for i,p in enumerate([hip,knee,ankle]):
            cv2.circle(frame, (int(p[0]),int(p[1])), 6, [(0,255,255),(128,0,250),(255,191,0)][i], 4)

        # bar path (misma clase que en contador_squat)
        if bar is not None:
            _, frame = bar.update(frame, draw=True)

        # ángulo y conteo
        ang = angle(hip,knee,ankle)
        if ang is not None:
            current.append(ang)
            phase_up_ok   = phase_up_ok + 1 if ang >= TH_UP else 0
            phase_down_ok = phase_down_ok + 1 if ang <= TH_DOWN else 0

            # inicio de bajada → abrir segmento bar path
            if phase_down_ok == 1 and phase_up_ok == 0:
                collecting = True
                current = []
                if bar is not None: bar.begin_rep()

            if phase_up_ok >= DWELL: up=True
            if up and not down and phase_down_ok >= DWELL: down=True
            if up and down and phase_up_ok >= DWELL:
                # fin de rep
                count += 1
                up = down = False
                phase_up_ok = phase_down_ok = 0

                if collecting and len(current) > 0:
                    rep_min_angles.append(float(np.min(current)))
                collecting = False

                if bar is not None:
                    bar.end_rep()
                    if bar.segmentos:
                        m = _rep_metrics(bar.segmentos[-1], w)  # MISMA métrica
                        m["rep"] = len(bar.segmentos)
                        m["min_angle_deg"] = rep_min_angles[m["rep"]-1] if len(rep_min_angles) >= m["rep"] else None
                        rep_metrics_list.append(m)

        # HUD
        panel_h = 160 if bar is not None else 112
        draw_panel(frame, (8,8), (380, panel_h))
        if ang is not None:
            cv2.putText(frame, f"Angulo: {int(ang)}", (18,65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128,0,250), 2)
        cv2.putText(frame, f"Reps: {count}", (18,95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)
        if bar is not None and len(bar.path)>5:
            m_now = _fit_vertical_metrics(list(bar.path)[-min(150,len(bar.path)):], w)
            if m_now["ok"]:
                cv2.putText(frame, f"Bar RMS: {m_now['rms_px']:.1f}px  Tilt: {m_now['tilt_deg']:.1f}°",
                            (18,130), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (0,255,0), 2)

        out.write(frame)
        if show_progress and frame_idx%150==0:
            print(f"Procesados {frame_idx} frames...")

    cap.release(); out.release()

    # métricas por rep si no hubo bar:
    if (bar is None or not bar.segmentos) and rep_min_angles:
        for i, mmin in enumerate(rep_min_angles, 1):
            rep_metrics_list.append({
                "rep": i, "path_len_px":0.0, "vert_range_px":0.0, "excess_path_px":0.0,
                "efficiency_pct": None, "rms_px": None, "tilt_deg": None, "min_angle_deg": mmin
            })

    avg_min = float(np.mean(rep_min_angles)) if rep_min_angles else None
    depth_label, depth_message = depth_assessment(avg_min)

    # resumen eficiencia (idéntico criterio al automático)
    best_rep = worst_rep = None
    best_eff = worst_eff = None
    effs = [(m["rep"], m["efficiency_pct"]) for m in rep_metrics_list if m["efficiency_pct"] is not None]
    if effs:
        best_rep, best_eff = max(effs, key=lambda x: x[1])
        worst_rep, worst_eff = min(effs, key=lambda x: x[1])

    summary = dict(
        best_rep=best_rep,
        best_efficiency_pct=best_eff,
        worst_rep=worst_rep,
        worst_efficiency_pct=worst_eff,
        avg_min_knee_angle=avg_min,
        depth_label=depth_label,
        depth_message=depth_message
    )

    return output_path, count, rep_metrics_list, summary
