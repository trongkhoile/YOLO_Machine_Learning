"""
=============================================
  SERVER NHẬN DIỆN KHUÔN MẶT - CHẤM CÔNG
  YOLO11 (Ultralytics) + InsightFace ArcFace
=============================================

CÀI ĐẶT:
  pip install ultralytics insightface onnxruntime flask opencv-python numpy

YOLO11n.pt sẽ tự động tải về lần đầu chạy server (~6 MB).

CẤU TRÚC THƯ MỤC:
  server.py
  serviceAccountKey.json
  known_faces/
    Nguyen Van A/
      1.jpg
      2.jpg
    Tran Thi B/
      1.jpg

CHẠY:
  python server.py
"""

import os
import csv
import socket
import numpy as np
import cv2
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, render_template_string
from ultralytics import YOLO
from insightface.app import FaceAnalysis

app = Flask(__name__)

# ===== CẤU HÌNH =====
THU_MUC_ANH    = "known_faces"
FILE_LOG        = "chamcong.csv"
NGUONG_KHOP     = 0.45    # cosine similarity (0→1), cao hơn = nghiêm hơn
CACH_NHAU_PHUT  = 0

# YOLO11n — model chính thức mới nhất của Ultralytics (tự tải về)
# Phát hiện người (class 0), sau đó InsightFace tìm mặt trong vùng đó
YOLO_MODEL_PATH = "yolo11n.pt"
YOLO_CONF       = 0.4    # confidence ngưỡng phát hiện người

# InsightFace model: "buffalo_sc" (nhẹ, CPU), "buffalo_l" (chính xác hơn)
INSIGHT_MODEL   = "buffalo_sc"

# ===== FIREBASE =====
FIREBASE_DB_URL  = "https://savedata-10c01-default-rtdb.firebaseio.com"
KEY_FILE         = "serviceAccountKey.json"

firebase_ok       = False
firebase_students = {}   # { "Ho Ten": "firebase_push_id" }


def init_firebase():
    global firebase_ok
    try:
        import firebase_admin
        from firebase_admin import credentials, db as _fdb
        if not firebase_admin._apps:
            cred = credentials.Certificate(KEY_FILE)
            firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})
        firebase_ok = True
        print("Firebase: Ket noi thanh cong!")
        tai_hoc_sinh_firebase()
    except FileNotFoundError:
        print(f"Firebase: Khong tim thay '{KEY_FILE}'")
        print("         → Tai ve tai Firebase Console → Project Settings → Service accounts")
    except Exception as e:
        print(f"Firebase: Loi - {e}")


def _fdb():
    from firebase_admin import db
    return db


def tai_hoc_sinh_firebase():
    global firebase_students
    if not firebase_ok:
        return
    try:
        students = _fdb().reference("students").get() or {}
        firebase_students = {}
        for sid, s in students.items():
            full_name = f"{s.get('last', '')} {s.get('first', '')}".strip()
            if full_name:
                firebase_students[full_name] = sid
        print(f"Firebase: Da tai {len(firebase_students)} hoc sinh")
    except Exception as e:
        print(f"Firebase: Loi tai hoc sinh - {e}")


def ghi_firebase(ten, ngay):
    if not firebase_ok:
        return
    try:
        sid = firebase_students.get(ten)
        if not sid:
            parts = ten.strip().split()
            first = parts[-1] if parts else ten
            last  = " ".join(parts[:-1]) if len(parts) > 1 else ""
            code  = "HS" + str(len(firebase_students) + 1).zfill(3)
            new_ref = _fdb().reference("students").push({
                "code": code, "last": last, "first": first,
                "cls": "", "email": "", "phone": ""
            })
            sid = new_ref.key
            firebase_students[ten] = sid
            print(f"  [Firebase] Da them hoc sinh moi: {ten}")

        _fdb().reference(f"attendance/{ngay}/records/{sid}").set({
            "st": "P",
            "note": "Nhan dien khuon mat"
        })
        print(f"  [Firebase] Luu OK: {ten} ({ngay})")
    except Exception as e:
        print(f"  [Firebase] Loi: {e}")


# ===== MODELS =====
yolo_model = None   # YOLO face detector
face_app   = None   # InsightFace (detection + ArcFace recognition)


def khoi_tao_models():
    global yolo_model, face_app

    print(f"\nDang tai YOLO11 model '{YOLO_MODEL_PATH}' (tu dong tai neu chua co)...")
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print(f"  YOLO11: OK — phat hien nguoi (class 0)")

    print(f"Dang tai InsightFace '{INSIGHT_MODEL}'...")
    face_app = FaceAnalysis(
        name=INSIGHT_MODEL,
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"]
    )
    face_app.prepare(ctx_id=0, det_size=(640, 640))
    print(f"  InsightFace ArcFace: OK\n")


# ===== KNOWN FACES =====
known_embeddings = []   # list of np.ndarray (512-dim, normalized)
known_names      = []
diem_danh_gan_day = {}
lich_su           = []


def lay_embedding_anh(img_path):
    """Trích ArcFace embedding từ một ảnh (dùng InsightFace)."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    faces = face_app.get(img)
    if not faces:
        return None
    best = max(faces, key=lambda f: f.det_score)
    emb  = best.embedding.astype(np.float32)
    norm = np.linalg.norm(emb)
    return (emb / norm) if norm > 0 else None


def tai_khuon_mat():
    global known_embeddings, known_names
    known_embeddings, known_names = [], []

    if not os.path.exists(THU_MUC_ANH):
        os.makedirs(THU_MUC_ANH)
        print(f"Da tao thu muc '{THU_MUC_ANH}'.")
        print("Bo anh vao day roi chay lai server!")
        return

    for ten_nguoi in os.listdir(THU_MUC_ANH):
        duong_dan = os.path.join(THU_MUC_ANH, ten_nguoi)

        if os.path.isdir(duong_dan):
            dem = 0
            for ten_file in sorted(os.listdir(duong_dan)):
                if not ten_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                emb = lay_embedding_anh(os.path.join(duong_dan, ten_file))
                if emb is not None:
                    known_embeddings.append(emb)
                    known_names.append(ten_nguoi)
                    dem += 1
                else:
                    print(f"    [BO QUA] {ten_file}: khong thay mat")
            if dem > 0:
                print(f"  Da tai: {ten_nguoi} ({dem} anh)")
            else:
                print(f"  [BO QUA] {ten_nguoi}: khong co anh hop le")

        elif ten_nguoi.lower().endswith(('.jpg', '.jpeg', '.png')):
            ten = os.path.splitext(ten_nguoi)[0]
            emb = lay_embedding_anh(duong_dan)
            if emb is not None:
                known_embeddings.append(emb)
                known_names.append(ten)
                print(f"  Da tai: {ten} (1 anh)")
            else:
                print(f"  [BO QUA] {ten_nguoi}: khong thay mat")

    print(f"\nTong: {len(set(known_names))} nguoi, {len(known_embeddings)} mau anh\n")


def nhan_dien_frame(frame):
    """
    Pipeline nhận diện:
      1. YOLO11 phát hiện người (class 0) trong frame
      2. Crop vùng nửa trên (chứa mặt), mở rộng padding
      3. InsightFace ArcFace phát hiện + trích embedding từ crop
      4. Cosine similarity để tìm người khớp nhất

    Returns: (ten_nguoi, tin_cay_pct) hoặc (None, 0)
    """
    if not known_embeddings:
        return None, 0

    # ─── Bước 1: YOLO11 phát hiện người ───
    yolo_out = yolo_model(frame, conf=YOLO_CONF, classes=[0], verbose=False)[0]
    boxes    = yolo_out.boxes

    # Fallback: nếu YOLO không thấy người, thử InsightFace trên toàn frame
    if boxes is None or len(boxes) == 0:
        crops = [frame]
    else:
        crops = []
        for box in sorted(boxes, key=lambda b: -float(b.conf[0])):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            h = y2 - y1
            # Lấy nửa trên của người (vùng đầu/mặt) + padding ngang
            pad_x = int((x2 - x1) * 0.15)
            face_y2 = min(frame.shape[0], y1 + int(h * 0.55))
            cx1 = max(0, x1 - pad_x)
            cx2 = min(frame.shape[1], x2 + pad_x)
            crop = frame[y1:face_y2, cx1:cx2]
            if crop.size > 0:
                crops.append(crop)

    known_emb_arr = np.array(known_embeddings, dtype=np.float32)  # (N, 512)
    best_ten, best_sim = None, 0.0

    for crop in crops:
        # ─── Bước 2: InsightFace phát hiện mặt + trích embedding ───
        faces = face_app.get(crop)
        if not faces:
            continue

        face = max(faces, key=lambda f: f.det_score)
        emb  = face.embedding.astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm == 0:
            continue
        emb = emb / norm

        # ─── Bước 3: Cosine similarity ───
        sims = known_emb_arr @ emb   # (N,)
        idx  = int(np.argmax(sims))
        sim  = float(sims[idx])

        if sim >= NGUONG_KHOP and sim > best_sim:
            best_sim = sim
            best_ten = known_names[idx]

    return best_ten, round(best_sim * 100)


def ghi_log(ten):
    bay_gio = datetime.now()

    if ten in diem_danh_gan_day:
        chenh = bay_gio - diem_danh_gan_day[ten]
        if chenh < timedelta(minutes=CACH_NHAU_PHUT):
            con_lai = int((timedelta(minutes=CACH_NHAU_PHUT) - chenh).total_seconds() / 60)
            return False, f"Da diem danh {con_lai} phut truoc"

    diem_danh_gan_day[ten] = bay_gio
    ngay_str = bay_gio.strftime("%Y-%m-%d")

    file_moi = not os.path.exists(FILE_LOG)
    with open(FILE_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if file_moi:
            w.writerow(["Ten", "Ngay", "Gio"])
        w.writerow([ten, ngay_str, bay_gio.strftime("%H:%M:%S")])

    ghi_firebase(ten, ngay_str)

    lich_su.insert(0, {
        "ten":  ten,
        "gio":  bay_gio.strftime("%H:%M:%S"),
        "ngay": bay_gio.strftime("%d/%m/%Y")
    })
    if len(lich_su) > 50:
        lich_su.pop()

    return True, ""


# ===== TRANG WEB HIỂN THỊ LỊCH SỬ =====
TRANG_WEB = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Cham Cong</title>
  <style>
    body { font-family: sans-serif; background: #1a1a2e; color: #eee; margin: 0; padding: 20px; }
    h1   { color: #e94560; text-align: center; }
    .tong { text-align: center; color: #aaa; margin-bottom: 20px; }
    table { width: 100%; border-collapse: collapse; max-width: 600px; margin: 0 auto; }
    th    { background: #16213e; padding: 10px; color: #e94560; }
    td    { padding: 10px; border-bottom: 1px solid #333; text-align: center; }
    tr:hover { background: #16213e; }
    .ok   { color: #4ecca3; font-weight: bold; }
    .tu-dong { color: #aaa; font-size: 12px; text-align: center; margin-top: 10px; }
  </style>
  <script>setTimeout(() => location.reload(), 10000);</script>
</head>
<body>
  <h1>He thong Cham Cong</h1>
  <p class="tong">{{ so_nguoi }} nguoi dang ky · {{ so_ban_ghi }} lan cham cong hom nay</p>
  <table>
    <tr><th>Ten</th><th>Gio</th><th>Ngay</th></tr>
    {% for d in lich_su %}
    <tr>
      <td class="ok">{{ d.ten }}</td>
      <td>{{ d.gio }}</td>
      <td>{{ d.ngay }}</td>
    </tr>
    {% endfor %}
    {% if not lich_su %}
    <tr><td colspan="3" style="color:#666">Chua co ai cham cong</td></tr>
    {% endif %}
  </table>
  <p class="tu-dong">Tu dong tai lai moi 10 giay</p>
</body>
</html>
"""


# ===== API: ESP32 GỬI ẢNH VÀO =====
@app.route("/nhandien", methods=["POST"])
def nhan_dien():
    img_bytes = request.get_data()
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"[{ts}] Nhan anh: {len(img_bytes) if img_bytes else 0} bytes")

    if not img_bytes:
        return jsonify({"ten": "ERROR", "diemdanh": False, "mausac": "do"})

    arr   = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"ten": "Loi anh", "diemdanh": False, "mausac": "do"})

    ten, tin_cay = nhan_dien_frame(frame)

    if ten is None:
        print(f"[{ts}] Khong thay mat hoac khong nhan ra")
        return jsonify({"ten": "Khong nhan ra", "diemdanh": False, "mausac": "do"})

    ok, msg = ghi_log(ten)
    print(f"[{ts}] {ten} ({tin_cay}%) {'→ DIEM DANH OK' if ok else '→ ' + msg}")

    return jsonify({
        "ten":      ten,
        "tincay":   tin_cay,
        "diemdanh": ok,
        "thongbao": "Diem danh thanh cong!" if ok else msg,
        "mausac":   "xanh" if ok else "vang"
    })


# ===== API: TRANG WEB CAMERA =====
@app.route("/nhandien_web", methods=["POST"])
def nhan_dien_web():
    img_bytes = request.get_data()
    if not img_bytes:
        return jsonify({"ten": "ERROR", "diemdanh": False, "mausac": "do"})

    arr   = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"ten": "Loi anh", "diemdanh": False, "mausac": "do"})

    ten, tin_cay = nhan_dien_frame(frame)

    if ten is None:
        return jsonify({"ten": "Khong nhan ra", "diemdanh": False, "mausac": "do"})

    ok, msg = ghi_log(ten)
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"[{ts}] (web) {ten} ({tin_cay}%) {'→ OK' if ok else '→ ' + msg}")

    return jsonify({
        "ten": ten, "tincay": tin_cay,
        "diemdanh": ok,
        "thongbao": "Diem danh thanh cong!" if ok else msg,
        "mausac": "xanh" if ok else "vang"
    })


# ===== TRANG WEB LỊCH SỬ =====
@app.route("/")
def trang_chu():
    hom_nay    = datetime.now().strftime("%d/%m/%Y")
    so_ban_ghi = sum(1 for d in lich_su if d["ngay"] == hom_nay)
    return render_template_string(
        TRANG_WEB,
        lich_su    = lich_su,
        so_nguoi   = len(set(known_names)),
        so_ban_ghi = so_ban_ghi
    )


@app.route("/lichsu")
def api_lich_su():
    return jsonify(lich_su)


# ===== TRANG CAMERA =====
@app.route("/camera")
def trang_camera():
    ESP32_IP = "172.20.10.2"
    html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Cham Cong - Nhan Dien Khuon Mat</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ background: #1a1a2e; color: #eee; font-family: sans-serif; }}
    h1 {{ text-align: center; padding: 20px; color: #e94560; }}
    .container {{ max-width: 700px; margin: 0 auto; padding: 10px; }}
    .camera-box {{ position: relative; background: #000; border: 2px solid #333;
                   border-radius: 12px; overflow: hidden; text-align: center; }}
    #anh-hien {{ width: 100%; max-height: 480px; object-fit: contain; display: block; }}
    .loading {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%);
                color: #aaa; font-size: 14px; }}
    #ket-qua {{ margin: 16px 0; padding: 16px; border-radius: 10px; text-align: center;
                font-size: 22px; font-weight: bold; background: #16213e; min-height: 60px;
                display: flex; align-items: center; justify-content: center; transition: all 0.3s; }}
    #ket-qua.xanh {{ background: #0d3b2e; color: #4ecca3; border: 1px solid #4ecca3; }}
    #ket-qua.do   {{ background: #3b0d0d; color: #e94560; border: 1px solid #e94560; }}
    #ket-qua.vang {{ background: #3b320d; color: #f5c518; border: 1px solid #f5c518; }}
    .btn-box {{ text-align: center; margin: 16px 0; }}
    button {{ padding: 14px 40px; font-size: 18px; border: none; border-radius: 8px;
              cursor: pointer; background: #e94560; color: white; transition: 0.2s; }}
    button:hover {{ background: #c73652; }} button:active {{ transform: scale(0.97); }}
    button:disabled {{ background: #555; cursor: not-allowed; }}
    .lich-su {{ margin-top: 24px; }}
    .lich-su h2 {{ color: #e94560; margin-bottom: 10px; font-size: 16px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{ background: #16213e; padding: 8px; color: #aaa; font-size: 13px; }}
    td {{ padding: 8px; border-bottom: 1px solid #222; text-align: center; font-size: 14px; }}
    .ten {{ color: #4ecca3; font-weight: bold; }}
  </style>
</head>
<body>
  <h1>He thong Cham Cong</h1>
  <div class="container">
    <div class="camera-box">
      <img id="anh-hien" src="" alt="">
      <div class="loading" id="loading">Bam Chup &amp; Nhan Dien de bat dau</div>
    </div>
    <div id="ket-qua">Chua co ket qua</div>
    <div class="btn-box">
      <button id="btn-chup" onclick="chupVaNhanDien()">Chup &amp; Nhan Dien</button>
    </div>
    <div class="lich-su">
      <h2>Lich su cham cong hom nay</h2>
      <table>
        <tr><th>Ten</th><th>Gio</th><th>Trang thai</th></tr>
        <tbody id="bang-ls"></tbody>
      </table>
    </div>
  </div>
  <script>
    const ESP32 = "http://{ESP32_IP}";
    let dangChup = false;

    async function chupVaNhanDien() {{
      if (dangChup) return;
      dangChup = true;
      const btn = document.getElementById('btn-chup');
      const ketQua = document.getElementById('ket-qua');
      const loading = document.getElementById('loading');
      const anhHien = document.getElementById('anh-hien');
      btn.disabled = true; btn.textContent = 'Dang chup...';
      ketQua.className = ''; ketQua.textContent = 'Dang xu ly...';
      loading.style.display = 'block';
      try {{
        const resp = await fetch(ESP32 + '/capture?t=' + Date.now());
        if (!resp.ok) throw new Error('Loi lay anh tu ESP32');
        const blob = await resp.blob();
        anhHien.src = URL.createObjectURL(blob);
        anhHien.style.display = 'block';
        loading.style.display = 'none';
        btn.textContent = 'Dang nhan dien...';
        const kq = await (await fetch('/nhandien_web', {{
          method: 'POST', body: blob, headers: {{'Content-Type': 'image/jpeg'}}
        }})).json();
        ketQua.className = kq.mausac || '';
        ketQua.textContent = kq.diemdanh
          ? '✓ ' + kq.ten + ' — Diem danh OK! (' + kq.tincay + '%)'
          : kq.ten + (kq.thongbao ? ' — ' + kq.thongbao : '');
        taiLichSu();
      }} catch(e) {{
        ketQua.className = 'do'; ketQua.textContent = 'Loi: ' + e.message;
        loading.style.display = 'none';
      }}
      btn.disabled = false; btn.textContent = 'Chup & Nhan Dien'; dangChup = false;
    }}

    async function taiLichSu() {{
      try {{
        const ls = await (await fetch('/lichsu')).json();
        document.getElementById('bang-ls').innerHTML = ls.map(d =>
          `<tr><td class="ten">${{d.ten}}</td><td>${{d.gio}}</td><td style="color:#4ecca3">Thanh cong</td></tr>`
        ).join('') || '<tr><td colspan="3" style="color:#666">Chua co ai</td></tr>';
      }} catch(e) {{}}
    }}

    taiLichSu();
    setInterval(taiLichSu, 15000);
  </script>
</body>
</html>"""
    return html


# ===== RELOAD KHÔNG RESTART =====
@app.route("/reload")
def reload_anh():
    tai_khuon_mat()
    tai_hoc_sinh_firebase()
    return jsonify({"ok": True, "so_nguoi": len(set(known_names))})


# ===== MAIN =====
if __name__ == "__main__":
    print("=" * 55)
    print("  SERVER NHAN DIEN KHUON MAT - YOLO + InsightFace")
    print("=" * 55)

    khoi_tao_models()

    print(f"Dang tai khuon mat tu '{THU_MUC_ANH}'...\n")
    tai_khuon_mat()

    print("Dang ket noi Firebase...")
    init_firebase()

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except:
        ip = "127.0.0.1"
    finally:
        s.close()

    print("=" * 55)
    print(f"  Server chay tai : http://{ip}:5000")
    print(f"  Xem lich su     : http://{ip}:5000")
    print(f"  Camera web      : http://{ip}:5000/camera")
    print(f"  Reload anh      : http://{ip}:5000/reload")
    print(f"\n  >> DIEN IP VAO app_httpd.cpp: {ip}")
    print("=" * 55)
    print("\nDang cho ESP32 gui anh... (Ctrl+C de dung)\n")

    app.run(host="0.0.0.0", port=5000, threaded=True)
