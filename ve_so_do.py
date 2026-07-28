"""
Vẽ sơ đồ hệ thống nhận diện khuôn mặt chấm công
Xuất file: so_do_he_thong.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

# ── Màu sắc ──────────────────────────────────────────────────────────────────
C_BG      = "#0f1117"
C_TRAIN   = "#1a3a5c"
C_RECOG   = "#1a3d2b"
C_OUT     = "#3d1a2b"
C_BOX_T   = "#2d6fa8"
C_BOX_R   = "#2da86f"
C_BOX_O   = "#a82d6f"
C_BOX_DB  = "#7a4fa8"
C_ARROW   = "#aaaaaa"
C_TEXT    = "#ffffff"
C_TITLE_T = "#5bc8ff"
C_TITLE_R = "#5bffb0"
C_TITLE_O = "#ff5bb0"

fig, ax = plt.subplots(figsize=(20, 11))
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)
ax.set_xlim(0, 20)
ax.set_ylim(0, 11)
ax.axis("off")

# ── Tiêu đề ───────────────────────────────────────────────────────────────────
ax.text(10, 10.5, "Sơ đồ hệ thống nhận diện khuôn mặt – Điểm danh tự động",
        ha="center", va="center", fontsize=15, fontweight="bold",
        color=C_TEXT, fontfamily="DejaVu Sans")

# ─────────────────────────────────────────────────────────────────────────────
# Hàm tiện ích
# ─────────────────────────────────────────────────────────────────────────────

def box(ax, x, y, w, h, color, title, lines=None, radius=0.25):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0,rounding_size={radius}",
                          linewidth=1.5, edgecolor=color,
                          facecolor=color + "33")
    ax.add_patch(rect)
    # Thanh màu trên đầu box
    header = FancyBboxPatch((x, y + h - 0.38), w, 0.38,
                             boxstyle=f"round,pad=0,rounding_size={radius}",
                             linewidth=0, facecolor=color + "99")
    ax.add_patch(header)
    ax.text(x + w/2, y + h - 0.19, title,
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=C_TEXT)
    if lines:
        step = (h - 0.5) / (len(lines) + 0.5)
        for i, line in enumerate(lines):
            ax.text(x + w/2, y + h - 0.5 - step*(i+0.8), line,
                    ha="center", va="center", fontsize=7.8, color="#dddddd")

def arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=C_ARROW,
                                lw=1.5, mutation_scale=14))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my+0.12, label, ha="center", va="bottom",
                fontsize=7, color="#aaaaaa")

def section_bg(ax, x, y, w, h, color, label):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0,rounding_size=0.3",
                          linewidth=1.2, edgecolor=color,
                          facecolor=color + "18", zorder=0)
    ax.add_patch(rect)
    ax.text(x + 0.18, y + h - 0.22, label,
            ha="left", va="center", fontsize=8, fontweight="bold",
            color=color, style="italic")

# ─────────────────────────────────────────────────────────────────────────────
# Vùng nền 3 giai đoạn
# ─────────────────────────────────────────────────────────────────────────────
section_bg(ax, 0.3,  5.8, 19.4, 4.0, C_TITLE_T, "① GIAI ĐOẠN HUẤN LUYỆN  (Khởi động server)")
section_bg(ax, 0.3,  1.5, 19.4, 4.0, C_TITLE_R, "② GIAI ĐOẠN NHẬN DIỆN  (Real-time)")
section_bg(ax, 0.3,  0.1, 19.4, 1.2, C_TITLE_O, "③ ĐẦU RA")

# ─────────────────────────────────────────────────────────────────────────────
# GIAI ĐOẠN 1 — HUẤN LUYỆN  (y ≈ 6.2 … 9.3)
# ─────────────────────────────────────────────────────────────────────────────
BW, BH = 2.7, 2.6
GAP = 3.05
Y1  = 6.5

box(ax, 0.5,  Y1, BW, BH, C_BOX_T, "Ảnh huấn luyện",
    ["known_faces/", "  └─ Người A/1.jpg", "  └─ Người A/2.jpg", "  └─ ... (N ảnh)"])

box(ax, 0.5+GAP*1, Y1, BW, BH, C_BOX_T, "Phát hiện khuôn mặt",
    ["YOLO11n.pt", "(Face Detection)", "→ Bounding box", "× N ảnh"])

box(ax, 0.5+GAP*2, Y1, BW, BH, C_BOX_T, "Căn chỉnh khuôn mặt",
    ["InsightFace", "RetinaFace det_500m", "(Face Alignment)", "× N ảnh"])

box(ax, 0.5+GAP*3, Y1, BW, BH, C_BOX_T, "Trích xuất đặc trưng",
    ["ArcFace w600k_mbf", "(Feature Extraction)", "→ Vector 512 chiều", "× N ảnh"])

box(ax, 0.5+GAP*4, Y1, BW, BH, C_BOX_DB, "Cơ sở dữ liệu\nvector đặc trưng",
    ["known_embeddings[ ]", "→ 1 vector / người", "→ Lưu trong RAM", "(Feature DB)"])

# Mũi tên training
for i in range(4):
    arrow(ax, 0.5 + BW + GAP*i, Y1+BH/2,
              0.5 + GAP*(i+1),   Y1+BH/2)

# Nhãn x10
for i in range(4):
    cx = 0.5 + BW/2 + GAP*i
    ax.text(cx, Y1 - 0.22, "× N ảnh", ha="center", va="top",
            fontsize=7, color="#aaaaaa", style="italic")

# Mũi tên Averaging (nét đứt)
ax.annotate("", xy=(0.5+GAP*4, Y1+BH/2), xytext=(0.5+GAP*3+BW, Y1+BH/2),
            arrowprops=dict(arrowstyle="-|>", color="#ffcc55",
                            lw=1.8, linestyle="dashed", mutation_scale=14))
ax.text(0.5+GAP*3+BW + (GAP-BW)/2, Y1+BH/2+0.18,
        "Averaging\n(Noise Reduction)", ha="center", va="bottom",
        fontsize=7.5, color="#ffcc55", fontweight="bold")

# ─────────────────────────────────────────────────────────────────────────────
# GIAI ĐOẠN 2 — NHẬN DIỆN  (y ≈ 2.0 … 5.0)
# ─────────────────────────────────────────────────────────────────────────────
Y2 = 2.2
BW2 = 2.5

box(ax, 0.5,        Y2, BW2, BH, C_BOX_R, "ESP32 Camera",
    ["Chụp ảnh JPEG", "POST /nhandien", "→ Flask Server", "(192.168.x.x:5000)"])

box(ax, 0.5+GAP*1,  Y2, BW2, BH, C_BOX_R, "Phát hiện người",
    ["YOLO11n.pt", "class 0 = person", "→ Crop vùng mặt", "conf ≥ 0.4"])

box(ax, 0.5+GAP*2,  Y2, BW2, BH, C_BOX_R, "Trích xuất đặc trưng",
    ["InsightFace ArcFace", "Align + Embedding", "→ Vector 512 chiều", "(1 vector)"])

box(ax, 0.5+GAP*3,  Y2, BW2, BH, C_BOX_R, "So khớp đặc trưng",
    ["Cosine Similarity", "So với Feature DB", "→ Điểm tương đồng", "threshold ≥ 0.45"])

box(ax, 0.5+GAP*4,  Y2, BW2, BH, C_BOX_R, "Kết quả nhận diện",
    ["✓ Nhận ra: Tên + %", "✗ Không nhận ra", "(Face Recognition)", "→ Phản hồi ESP32"])

# Mũi tên recognition
for i in range(4):
    arrow(ax, 0.5 + BW2 + GAP*i, Y2+BH/2,
              0.5 + GAP*(i+1),    Y2+BH/2)

# ─────────────────────────────────────────────────────────────────────────────
# GIAI ĐOẠN 3 — ĐẦU RA  (y ≈ 0.2 … 1.1)
# ─────────────────────────────────────────────────────────────────────────────
OW, OH = 5.0, 0.75

def out_box(ax, x, y, w, h, color, text):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0,rounding_size=0.15",
                          linewidth=1.2, edgecolor=color,
                          facecolor=color + "44")
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text,
            ha="center", va="center", fontsize=8, color=C_TEXT, fontweight="bold")

out_box(ax, 0.5,   0.22, OW, OH, C_BOX_DB, "Firebase Realtime Database\nattendance / date / records / sid")
out_box(ax, 6.8,   0.22, OW, OH, C_BOX_O,  "chamcong.csv\nTen  -  Ngay  -  Gio")
out_box(ax, 13.1,  0.22, OW, OH, C_BOX_T,  "Web Dashboard (diemdanh.html)\nThong ke  -  Lich su diem danh")

# Mũi tên từ kết quả nhận diện (box cuối giai đoạn 2) xuống đầu ra
result_cx = 0.5 + GAP*4 + BW2/2
arrow(ax, result_cx - 4.5, Y2, 2.0,  1.0,  "Lưu điểm danh")
arrow(ax, result_cx - 1.5, Y2, 9.3,  1.0,  "Ghi CSV")
arrow(ax, result_cx + 1.5, Y2, 15.6, 1.0,  "Hiển thị web")

# ─────────────────────────────────────────────────────────────────────────────
# Mũi tên từ Feature DB (giai đoạn 1) xuống So khớp (giai đoạn 2)
# ─────────────────────────────────────────────────────────────────────────────
db_cx  = 0.5 + GAP*4 + BW/2
mat_cx = 0.5 + GAP*3 + BW2/2

ax.annotate("", xy=(mat_cx, Y2+BH), xytext=(db_cx, Y1),
            arrowprops=dict(arrowstyle="-|>", color="#ffcc55",
                            lw=2.0, connectionstyle="arc3,rad=0.25",
                            mutation_scale=16))
ax.text((mat_cx+db_cx)/2 + 0.4, (Y2+BH+Y1)/2,
        "Matching", ha="left", va="center",
        fontsize=8.5, color="#ffcc55", fontweight="bold")

# ─────────────────────────────────────────────────────────────────────────────
# Chú thích
# ─────────────────────────────────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor=C_BOX_T+"55",  edgecolor=C_BOX_T,  label="YOLO11 + ArcFace (Huấn luyện)"),
    mpatches.Patch(facecolor=C_BOX_R+"55",  edgecolor=C_BOX_R,  label="YOLO11 + ArcFace (Nhận diện)"),
    mpatches.Patch(facecolor=C_BOX_DB+"55", edgecolor=C_BOX_DB, label="Feature Database / Firebase"),
    mpatches.Patch(facecolor=C_BOX_O+"55",  edgecolor=C_BOX_O,  label="Đầu ra / Lưu trữ"),
]
ax.legend(handles=legend_items, loc="lower right",
          fontsize=8, framealpha=0.3,
          facecolor="#1a1a2e", edgecolor="#555555",
          labelcolor=C_TEXT)

# ─────────────────────────────────────────────────────────────────────────────
# Xuất file
# ─────────────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0.3)
plt.savefig("so_do_he_thong.png", dpi=180, bbox_inches="tight",
            facecolor=C_BG, edgecolor="none")
print("Da luu: so_do_he_thong.png")
plt.show()
