from pathlib import Path

from fpdf import FPDF
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "XIS_CV_Project_CV_Summary.pdf"
SEGMENTATION_IMAGE = ROOT / "inference" / "output_maskrcnn.jpg"
MEASUREMENT_IMAGE = ROOT / "measurement" / "results" / "annotated" / "measurement_01.jpg_measured.jpg"


class PDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Arial", "B", 9)
        self.set_text_color(70, 70, 70)
        self.cell(0, 8, "XIS Computer Vision Measurement Pipeline", 0, 1, "R")
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("Arial", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", 0, 0, "C")


def section(pdf, title):
    pdf.ln(3)
    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(28, 76, 118)
    pdf.cell(0, 8, title, 0, 1)
    pdf.set_draw_color(28, 76, 118)
    pdf.line(pdf.get_x(), pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)


def paragraph(pdf, text, size=10):
    pdf.set_font("Arial", "", size)
    pdf.set_text_color(35, 35, 35)
    pdf.multi_cell(0, 5.5, text)
    pdf.ln(1)


def bullet_list(pdf, items):
    pdf.set_font("Arial", "", 9.5)
    pdf.set_text_color(35, 35, 35)
    for item in items:
        pdf.multi_cell(0, 5, f"- {item}")
    pdf.ln(1)


def metric_grid(pdf, metrics):
    x0 = pdf.get_x()
    y0 = pdf.get_y()
    col_w = 47
    row_h = 16
    for idx, (label, value) in enumerate(metrics):
        x = x0 + (idx % 4) * col_w
        y = y0 + (idx // 4) * row_h
        pdf.set_xy(x, y)
        pdf.set_fill_color(235, 242, 248)
        pdf.set_draw_color(210, 225, 235)
        pdf.rect(x, y, col_w - 2, row_h - 2, "DF")
        pdf.set_xy(x + 2, y + 2)
        pdf.set_font("Arial", "B", 9)
        pdf.set_text_color(28, 76, 118)
        pdf.cell(col_w - 5, 5, value, 0, 2, "C")
        pdf.set_font("Arial", "", 7.5)
        pdf.set_text_color(70, 70, 70)
        pdf.cell(col_w - 5, 5, label, 0, 0, "C")
    pdf.set_y(y0 + ((len(metrics) + 3) // 4) * row_h + 2)


def image_with_caption(pdf, path, caption, w):
    if not path.exists():
        paragraph(pdf, f"Image missing: {path}", 8)
        return
    x = pdf.get_x()
    y = pdf.get_y()
    with Image.open(path) as img:
        img_w, img_h = img.size
    rendered_h = w * img_h / img_w
    pdf.image(str(path), x=x, y=y, w=w)
    pdf.set_y(y + rendered_h + 2)
    pdf.set_font("Arial", "I", 8)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(w, 4, caption)
    pdf.ln(2)


def build_pdf():
    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=16)

    pdf.add_page()
    pdf.set_fill_color(28, 76, 118)
    pdf.rect(0, 0, 210, 38, "F")
    pdf.set_xy(12, 11)
    pdf.set_font("Arial", "B", 23)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 10, "XIS Computer Vision Measurement Pipeline", 0, 1)
    pdf.set_x(12)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, "Instance segmentation, camera calibration, and metric measurement", 0, 1)

    pdf.set_y(48)
    section(pdf, "Project Summary")
    paragraph(
        pdf,
        "Built an end-to-end computer vision pipeline that segments a physical book "
        "from images and estimates its real-world width and height in millimetres using "
        "a checkerboard reference target and calibrated camera imagery.",
    )

    section(pdf, "My Contribution")
    bullet_list(
        pdf,
        [
            "Structured the repository into calibration, dataset, training, inference, measurement, and documentation modules.",
            "Prepared a custom Roboflow COCO-segmentation dataset for a book object.",
            "Trained a Mask R-CNN ResNet-50 FPN instance segmentation model on Google Colab with GPU acceleration.",
            "Implemented calibrated inference with image undistortion before prediction.",
            "Built a checkerboard-based pixel-to-mm measurement pipeline using homography and segmentation masks.",
            "Produced reports, metrics, annotated outputs, and reproducible scripts for submission.",
        ],
    )

    section(pdf, "Technical Stack")
    paragraph(
        pdf,
        "Python, OpenCV, PyTorch, Torchvision, Mask R-CNN, COCO segmentation annotations, "
        "Roboflow, Google Colab GPU, NumPy, Pillow, and pycocotools.",
    )

    section(pdf, "Segmentation Results")
    metric_grid(
        pdf,
        [
            ("train / val / test", "49 / 14 / 7"),
            ("mask IoU", "0.8083"),
            ("mAP@0.5", "0.5929"),
            ("mAP@0.5:0.95", "0.5483"),
            ("precision", "0.7368"),
            ("recall", "1.0000"),
            ("F1 score", "0.8485"),
            ("val loss", "0.1257"),
        ],
    )
    paragraph(
        pdf,
        "The model was trained for one object class, book, using Mask R-CNN with a ResNet-50 FPN backbone. "
        "The final model checkpoint and metrics log were saved for reproducibility.",
        9,
    )

    pdf.add_page()
    section(pdf, "Metric Measurement Pipeline")
    bullet_list(
        pdf,
        [
            "Undistort each image using Step 1 intrinsic camera calibration.",
            "Detect 9x7 checkerboard inner corners with OpenCV.",
            "Estimate a homography from image pixels to checkerboard-plane millimetres.",
            "Run Mask R-CNN segmentation and keep the best book mask.",
            "Transform mask contour points into metric coordinates.",
            "Estimate width and height with a minimum-area rectangle.",
        ],
    )

    section(pdf, "Measurement Accuracy")
    metric_grid(
        pdf,
        [
            ("ground truth", "129 x 198 mm"),
            ("test images", "10"),
            ("mean confidence", "0.9194"),
            ("width MAE", "4.40 mm"),
            ("height MAE", "2.36 mm"),
            ("width MPE", "3.41%"),
            ("height MPE", "1.19%"),
            ("method", "homography"),
        ],
    )
    paragraph(
        pdf,
        "The checkerboard and book were placed on the same flat plane. The homography-based approach "
        "handles mild perspective changes better than a single global pixels-per-mm ratio.",
        9,
    )

    pdf.add_page()
    section(pdf, "Visual Evidence")
    current_y = pdf.get_y()
    image_with_caption(pdf, SEGMENTATION_IMAGE, "Mask R-CNN segmentation output from the trained model.", 72)
    pdf.set_xy(108, current_y)
    image_with_caption(pdf, MEASUREMENT_IMAGE, "Step 3 annotated measurement output with checkerboard reference and book dimensions.", 72)

    pdf.add_page()
    section(pdf, "Repository Artifacts")
    bullet_list(
        pdf,
        [
            "calibration/calibration_params.json",
            "training/train_maskrcnn.py",
            "inference/predict_maskrcnn.py",
            "measurement/measure_book_dimensions.py",
            "models/maskrcnn_book/best.pt",
            "models/maskrcnn_book/metrics.csv",
            "measurement/results/measurement_results.csv",
            "docs/TRAINING_REPORT.md and docs/MEASUREMENT_REPORT.md",
        ],
    )

    section(pdf, "CV-Ready Description")
    paragraph(
        pdf,
        "Built an end-to-end computer vision measurement system using OpenCV and PyTorch Mask R-CNN, "
        "including camera calibration, COCO segmentation training, calibrated inference, checkerboard-based "
        "homography measurement, and validation against physical dimensions.",
        10,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(OUT)


if __name__ == "__main__":
    build_pdf()
