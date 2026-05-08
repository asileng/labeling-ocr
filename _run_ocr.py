from paddleocr import PaddleOCR
from xml.etree.ElementTree import Element, ElementTree, SubElement
import xml.dom.minidom
from PIL import Image
import os

ocr = PaddleOCR()
result = ocr.ocr('./box_0003.png')

if not result or not result[0]:
    print('未检测到文本')
else:
    img = Image.open('./box_0003.png')
    img_w, img_h = img.size

    annotation = Element('annotation')
    SubElement(annotation, 'folder').text = 'images'
    SubElement(annotation, 'filename').text = os.path.basename('./box_0003.png')
    SubElement(annotation, 'path').text = os.path.basename('./box_0003.png')
    source = SubElement(annotation, 'source')
    SubElement(source, 'database').text = 'Unknown'
    size = SubElement(annotation, 'size')
    SubElement(size, 'width').text = str(img_w)
    SubElement(size, 'height').text = str(img_h)
    SubElement(size, 'depth').text = '3'
    SubElement(annotation, 'segmented').text = '0'

    for item in result[0]:
        poly = item[0]
        text = item[1][0]
        score = item[1][1]

        if not text or len(text.strip()) == 0:
            continue

        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        xmin = int(round(min(xs)))
        xmax = int(round(max(xs)))
        ymin = int(round(min(ys)))
        ymax = int(round(max(ys)))

        w = xmax - xmin
        h = ymax - ymin
        n = len(text)

        is_vertical = h > w

        for i, ch in enumerate(text):
            obj = SubElement(annotation, 'object')
            SubElement(obj, 'name').text = ch
            SubElement(obj, 'pose').text = 'Unspecified'
            SubElement(obj, 'truncated').text = '0'
            SubElement(obj, 'difficult').text = '0'
            bndbox = SubElement(obj, 'bndbox')

            if is_vertical:
                char_h = h / n
                cy_min = int(round(ymin + char_h * i))
                cy_max = int(round(ymin + char_h * (i + 1)))
                SubElement(bndbox, 'xmin').text = str(xmin)
                SubElement(bndbox, 'ymin').text = str(cy_min)
                SubElement(bndbox, 'xmax').text = str(xmax)
                SubElement(bndbox, 'ymax').text = str(cy_max)
            else:
                char_w = w / n
                cx_min = int(round(xmin + char_w * i))
                cx_max = int(round(xmin + char_w * (i + 1)))
                SubElement(bndbox, 'xmin').text = str(cx_min)
                SubElement(bndbox, 'ymin').text = str(ymin)
                SubElement(bndbox, 'xmax').text = str(cx_max)
                SubElement(bndbox, 'ymax').text = str(ymax)

    raw_xml = xml.dom.minidom.parseString(ElementTree.tostring(annotation, encoding='unicode'))
    pretty_xml = raw_xml.toprettyxml(indent='\t', encoding='utf-8').decode('utf-8')

    out_path = './box_0003_ocr.xml'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(pretty_xml)

    print(f'XML 已保存至 {out_path}，共 {len(annotation.findall("object"))} 个字符标注')
