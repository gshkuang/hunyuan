from PIL import Image
import tesserocr

# 打开图像文件# `tessdata` 路径
img_path = '823691251133809-1.jpg'
image = Image.open(img_path)

# 使用 tesserocr 进行 OCR 识别
text = tesserocr.image_to_text(image)

# 打印识别结果
print("识别到的文字：")
print(text)