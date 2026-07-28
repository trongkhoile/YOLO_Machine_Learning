"""
=============================================
  HUẤN LUYỆN YOLO11 - FACE DETECTION
  Dataset: Roboflow face-detection-d2hlf
=============================================

CÀI ĐẶT:
  pip install ultralytics roboflow

CHẠY:
  python train_yolo.py
"""

import os
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# ===== CẤU HÌNH =====
ROBOFLOW_API_KEY = "rf_5Oy5zZUmnkdoTDJVPAbaN7ZMAww1"   # ← điền API key tại roboflow.com → Settings → API
WORKSPACE        = "roboflow-100"
PROJECT          = "face-detection-d2hlf"
VERSION          = 4                    # version mới nhất của face-detection-d2hlf

# Nếu đã tải dataset thủ công, đặt đường dẫn tới thư mục chứa data.yaml ở đây
# Để None thì script sẽ tự tải từ Roboflow
DATASET_LOCAL    = r"C:\Users\HI\Documents\New folder\face detection.v4i.yolo11"   # VD: r"C:\Users\HI\Documents\New folder\face-detection-4"

MODEL_BASE       = "yolo11n.pt"        # yolo11n / yolo11s / yolo11m / yolo11l / yolo11x
EPOCHS           = 5
IMG_SIZE         = 640
BATCH            = 16
DEVICE           = None                 # None = tự detect (GPU nếu có, CPU nếu không)
PROJECT_NAME     = "face_detection_yolo11"
RUN_NAME         = "train_v1"


# ===== BƯỚC 1: TẢI DATASET TỪ ROBOFLOW =====
def tai_dataset():
    print("=" * 55)
    print("  BƯỚC 1: Tải dataset từ Roboflow")
    print("=" * 55)

    from roboflow import Roboflow
    rf      = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)

    # Tự động tìm version mới nhất có sẵn
    versions = project.versions()
    if not versions:
        raise RuntimeError("Không tìm thấy version nào trong project!")

    print(f"  Các version có sẵn: {[v.version for v in versions]}")
    # Lấy version mới nhất
    latest = max(versions, key=lambda v: int(str(v.version).split('/')[-1]))
    print(f"  Dùng version: {latest.version}")

    # Dùng yolov8 (tương thích hoàn toàn với YOLO11)
    dataset = None
    for fmt in ["yolov8", "yolov5"]:
        try:
            dataset = latest.download(fmt)
            print(f"  Format: {fmt}")
            break
        except Exception as e:
            print(f"  Format {fmt} không hỗ trợ: {e}")

    if dataset is None:
        raise RuntimeError("Không thể tải dataset với format yolov11 hoặc yolov8")

    loc = dataset.location

    # Giải nén nếu chỉ có file zip
    import zipfile, glob
    yaml_path = os.path.join(loc, "data.yaml")
    if not os.path.exists(yaml_path):
        zips = glob.glob(os.path.join(loc, "*.zip"))
        if zips:
            print(f"  Đang giải nén {zips[0]} ...")
            with zipfile.ZipFile(zips[0], "r") as zf:
                zf.extractall(loc)
            print("  Giải nén xong!")
        else:
            raise RuntimeError(f"Không tìm thấy data.yaml hoặc file zip trong: {loc}")

    return loc


# ===== BƯỚC 2: HUẤN LUYỆN YOLO11 =====
def huan_luyen(data_yaml_path):
    print("\n" + "=" * 55)
    print("  BƯỚC 2: Huấn luyện YOLO11")
    print("=" * 55)

    import torch
    if DEVICE is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    else:
        device = DEVICE

    if device == "cpu":
        print("  [!] Không tìm thấy GPU — đang dùng CPU (rất chậm)")
        print("  [!] Cài PyTorch CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu128")
    else:
        print(f"  GPU: {torch.cuda.get_device_name(device)}")

    model = YOLO(MODEL_BASE)

    results = model.train(
        data      = data_yaml_path,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH,
        device    = device,
        project   = PROJECT_NAME,
        name      = RUN_NAME,
        patience  = 20,          # early stopping nếu không cải thiện sau 20 epoch
        optimizer = "AdamW",
        lr0       = 0.001,
        cos_lr    = True,        # cosine LR scheduler
        augment   = True,
        cache     = True,        # cache ảnh vào RAM để tăng tốc
        verbose   = True,
    )

    return results


# ===== BƯỚC 3: ĐÁNH GIÁ MÔ HÌNH =====
def danh_gia(run_dir):
    print("\n" + "=" * 55)
    print("  BƯỚC 3: Đánh giá và hiển thị biểu đồ")
    print("=" * 55)

    # Các biểu đồ ultralytics tự tạo
    bieu_do = {
        "Ma trận nhầm lẫn (Normalized)": "confusion_matrix_normalized.png",
        "Ma trận nhầm lẫn":              "confusion_matrix.png",
        "Precision Curve":               "P_curve.png",
        "Recall Curve":                  "R_curve.png",
        "Precision-Recall Curve":        "PR_curve.png",
        "F1 Curve":                      "F1_curve.png",
        "Hàm mất mát & Metrics":         "results.png",
    }

    for tieu_de, ten_file in bieu_do.items():
        duong_dan = os.path.join(run_dir, ten_file)
        if os.path.exists(duong_dan):
            img = mpimg.imread(duong_dan)
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(tieu_de, fontsize=14, fontweight="bold", pad=12)
            plt.tight_layout()
            xuat = os.path.join(run_dir, f"xuat_{ten_file}")
            plt.savefig(xuat, dpi=150, bbox_inches="tight")
            plt.show()
            print(f"  [OK] {tieu_de} → {xuat}")
        else:
            print(f"  [!] Không tìm thấy: {ten_file}")


# ===== BƯỚC 4: ĐÁNH GIÁ TRÊN TẬP TEST =====
def kiem_tra(run_dir):
    print("\n" + "=" * 55)
    print("  BƯỚC 4: Chạy validation trên tập test")
    print("=" * 55)

    best_weights = os.path.join(run_dir, "weights", "best.pt")
    if not os.path.exists(best_weights):
        print(f"  [!] Không tìm thấy best.pt tại: {best_weights}")
        return

    model   = YOLO(best_weights)
    metrics = model.val(split="test", verbose=True)

    print(f"\n  mAP50      : {metrics.box.map50:.4f}")
    print(f"  mAP50-95   : {metrics.box.map:.4f}")
    print(f"  Precision  : {metrics.box.mp:.4f}")
    print(f"  Recall     : {metrics.box.mr:.4f}")


# ===== MAIN =====
if __name__ == "__main__":
    # Tải dataset (hoặc dùng thư mục đã tải thủ công)
    if DATASET_LOCAL and os.path.exists(os.path.join(DATASET_LOCAL, "data.yaml")):
        dataset_path = DATASET_LOCAL
        print(f"Dung dataset local: {dataset_path}")
    else:
        dataset_path = tai_dataset()
    data_yaml = os.path.join(dataset_path, "data.yaml")
    print(f"\n  Dataset: {dataset_path}")
    print(f"  data.yaml: {data_yaml}")

    # Huấn luyện
    huan_luyen(data_yaml)

    # Đường dẫn thư mục kết quả
    run_dir = os.path.join(PROJECT_NAME, RUN_NAME)
    print(f"\n  Kết quả lưu tại: {run_dir}")

    # Hiển thị và xuất biểu đồ
    danh_gia(run_dir)

    # Đánh giá trên tập test
    kiem_tra(run_dir)

    print("\n" + "=" * 55)
    print("  HOÀN TẤT!")
    print(f"  Weights tốt nhất: {run_dir}/weights/best.pt")
    print(f"  Tất cả biểu đồ  : {run_dir}/")
    print("=" * 55)
