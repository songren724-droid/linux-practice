import cv2  # 导入 OpenCV

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # 获取内置模型路径
face_cascade = cv2.CascadeClassifier(cascade_path)  # 加载人脸检测模型

if face_cascade.empty():  # 检查模型是否加载成功
    print("人脸检测模型加载失败")
    exit()

img = cv2.imread("images/test.jpg")  # 读取图片

if img is None:  # 检查图片是否读取成功
    print("图片读取失败")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 将彩色图转换为灰度图

faces = face_cascade.detectMultiScale(  # 在灰度图中检测人脸
    gray,  # 输入灰度图
    scaleFactor=1.1,  # 每次缩小搜索图像的比例
    minNeighbors=5  # 候选区域需要得到的邻居数量
)

print("原图尺寸：", img.shape)  # 输出原图尺寸
print("灰度图尺寸：", gray.shape)  # 输出灰度图尺寸
print("检测到的人脸数量：", len(faces))  # 输出检测到的人脸数量

for (x, y, w, h) in faces:  # 逐个处理检测到的人脸
    face = img[y:y+h, x:x+w]  # 根据检测框截取人脸 ROI
    blurred_face = cv2.GaussianBlur(face, (51, 51), 0)  # 对人脸 ROI 做高斯模糊
    img[y:y+h, x:x+w] = blurred_face  # 用模糊结果覆盖原人脸区域
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 5)  # 绘制绿色检测框

cv2.imwrite("images/blurred_result.jpg", img)  # 保存处理后的图片
print("处理结果已保存为 blurred_result.jpg")  # 提示保存完成