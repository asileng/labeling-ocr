import cv2
import numpy as np
from pathlib import Path
from paddleocr import PaddleOCR


def extract_text_boxes(image_path, output_dir="cropped_boxes", visualize=True):
    """
    使用 PaddleOCR 检测文字 bounding box 并扣取保存。仅 detection，不做 recognition。

    Args:
        image_path: 输入图片路径
        output_dir: 扣取结果的输出目录
        visualize: 是否生成可视化
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")

    # 使用已下载的 PP-OCRv5_server_det 检测模型
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    result = ocr.predict(str(image_path))

    for res in result:
        json_result = res.json
        boxes = json_result.get("dt_polys", [])

        if not boxes:
            print("未检测到任何文字框。")
            return

        print(f"共检测到 {len(boxes)} 个文字 bounding box。")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # 清理旧文件
        for f in out.glob("box_*.png"):
            f.unlink()

        for idx, box in enumerate(boxes):
            pts = np.array(box, dtype=np.int32)
            x, y, w, h = cv2.boundingRect(pts)

            cropped = img[y:y+h, x:x+w]
            save_path = out / f"box_{idx:04d}.png"
            cv2.imwrite(str(save_path), cropped)

        print(f"扣取完成，结果保存在: {out}")

        # PNG 可视化
        if visualize:
            vis_img = img.copy()
            for box in boxes:
                pts = np.array(box, dtype=np.int32)
                cv2.polylines(vis_img, [pts], True, (0, 0, 255), 2)

            vis_path = out / "detection_result.png"
            cv2.imwrite(str(vis_path), vis_img)
            print(f"可视化图片已保存: {vis_path}")

        # HTML 可视化
        _save_html(out, img, boxes, Path(image_path))


def _save_html(out_dir, img, boxes, image_path):
    """生成带半透明黄框标注的 HTML 可视化页面。"""
    img_h, img_w = img.shape[:2]

    boxes_html = ""
    for idx, box in enumerate(boxes):
        pts = np.array(box, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(pts)

        left = x / img_w * 100
        top = y / img_h * 100
        width = w / img_w * 100
        height = h / img_h * 100

        boxes_html += (
            f'<div class="box" id="box_{idx}" title="Box #{idx}" '
            f'style="left:{left:.4f}%;top:{top:.4f}%;width:{width:.4f}%;height:{height:.4f}%"></div>\n'
        )

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>Text Detection Result — {len(boxes)} boxes</title>
<style>
  .container {{ position: relative; display: inline-block; }}
  .container img {{ display: block; max-width: 100%; height: auto; }}
  .box {{
    position: absolute;
    background: rgba(255, 255, 0, 0.2);
    border: 1px solid rgba(255, 200, 0, 0.7);
    box-sizing: border-box;
  }}
  .box:hover {{
    background: rgba(255, 255, 0, 0.45);
    border-color: #ffc800;
    outline: 2px solid #ffc800;
    z-index: 10;
  }}
  .info {{ font-family: system-ui, sans-serif; margin: 10px 0; color: #666; }}
</style>
</head>
<body>
<h2>检测结果 — {len(boxes)} 个 bounding box</h2>
<p class="info">悬停高亮查看检测区域</p>
<div class="container">
  <img src="../{image_path.name}" alt="original">
  {boxes_html}
</div>
</body>
</html>"""

    html_path = out_dir / "detection_result.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML 结果已保存: {html_path}")


if __name__ == "__main__":
    IMAGE_PATH = "微信图片_20260427213906_135_1095.bmp"

    extract_text_boxes(IMAGE_PATH, output_dir="cropped_boxes", visualize=True)
