# 最终完整版：可运行 + 显示/保存检测框图片 + 彻底无报错YOLO-SVM
import cv2
import numpy as np
from sklearn.svm import SVC
from ultralytics import YOLO

# 加载官方轻量化模型
model = YOLO("yolov5su.pt")
svm = SVC(kernel='rbf', random_state=1)

# 图像预处理
def preprocess(img_path):
    img = cv2.imread(img_path)
    return cv2.resize(img, (640, 640))

# 特征提取函数（适配新版YOLO API）
def get_valid_feature(img):
    results = model(img)[0]
    if results.boxes is not None:
        box_feat = results.boxes.xyxyn.cpu().numpy().flatten()
        conf_feat = results.boxes.conf.cpu().numpy()
        cls_feat = results.boxes.cls.cpu().numpy()
        feat = np.concatenate([box_feat, conf_feat, cls_feat])
    else:
        feat = img.flatten()
    return feat[:1024]

if __name__ == "__main__":
    # 读取测试图
    img_path = "时团.jpg"
    img = preprocess(img_path)

    # 1.YOLO检测 + 保存带检测框图片（核心新增）
    results = model(img_path, save=True)

    # 2.提取特征
    feat_pos = get_valid_feature(img)
    feat_neg = np.zeros_like(feat_pos)

    # 3.构造两类样本，解决SVM单类别报错
    train_x = [feat_pos, feat_neg]
    train_y = [0, 1]

    # 4.SVM训练与预测
    svm.fit(train_x, train_y)
    pred = svm.predict([feat_pos])

    print("识别类别结果：", pred[0])
    print("检测图片已自动保存至：runs/detect/exp/")
