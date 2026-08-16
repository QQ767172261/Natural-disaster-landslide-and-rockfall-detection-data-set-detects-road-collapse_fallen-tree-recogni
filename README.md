灾害类-自然灾害检测数据集，21357张（存在数据增强），yolo和voc两种标注方式
4类，标注数量：
landslide:滑坡 7818
fallen tree:倒树 11037
stone:落石 25155
road collapse:道路塌陷 6416
image num: 21357![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/692ab24a8e9841cf81359367757463e0.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e24e30374413490b8b8346b6cb9bd67c.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/47d2e1a90a91471bb816211a41ac9040.png)


2.模型代码：模型训练使用yolov11n训练，30个epoch训练结果，map如描述图所示。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/da47115327e840d2833b1e8996dd6dff.png)

3.qt界面：运行界面采用pyqt编写，本项目已经训练好模型，配置好环境后可直接使用，运行效果见描述图像![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9e9a3d3fd73d4691bb4c5371121c1628.png)
# 自然灾害（滑坡‑落石‑道路坍塌‑倒树）检测系统完整代码
类别：`landslide`滑坡、`stone`落石、`road_collapse`道路坍塌、`fallen_tree`倒伏树木

## 1、数据集yaml配置 natural_disaster.yaml
```yaml
nc: 4
names:
  0: landslide
  1: stone
  2: road_collapse
  3: fallen_tree

train: ./datasets/natural_disaster/images/train
val: ./datasets/natural_disaster/images/val
test: ./datasets/natural_disaster/images/test
```

## 2、YOLOv11训练脚本 train_natural.py
```python
from ultralytics import YOLO

if __name__ == "__main__":
    # 加载yolo11n预训练权重
    model = YOLO("yolo11n.pt")

    train_result = model.train(
        data="natural_disaster.yaml",
        epochs=60,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        patience=12,
        conf=0.25,
        iou=0.45,
        project="natural_disaster_system",
        name="yolo11n_exp"
    )
    # 模型评估
    val_metric = model.val()
    print(f"mAP@0.5:{val_metric.box.map50}")
```

## 3、PyQt5简易GUI检测系统（对应界面）qt_disaster.py
```python
import sys
import cv2
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from ultralytics import YOLO

class DisasterDetectWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的自然灾害检测系统")
        self.resize(1200,800)
        self.model = YOLO("./weights/best.pt")

        # 控件
        self.label_img = QLabel()
        self.label_img.setFixedSize(550,550)
        self.btn_open = QPushButton("选择图片")
        self.btn_open.clicked.connect(self.open_image)

        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["序号","类别","置信度","xmin","ymin","xmax","ymax"][0:5])

        layout = QHBoxLayout()
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.label_img)
        left_layout.addWidget(self.table)

        right_layout = QVBoxLayout()
        right_layout.addWidget(self.btn_open)

        layout.addLayout(left_layout)
        layout.addLayout(right_layout)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

    def open_image(self):
        file,_ = QFileDialog.getOpenFileName(self,"选择图片","","*.jpg *.png")
        if not file:
            return
        res = self.model.predict(source=file,conf=0.3,save=False)[0]
        img = cv2.imread(file)
        img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

        self.table.setRowCount(0)
        for idx,box in enumerate(res.boxes):
            cls_name = res.names[int(box.cls)]
            conf = float(box.conf)
            x1,y1,x2,y2 = map(int,box.xyxy[0])
            #绘制框
            cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(img,f"{cls_name} {conf:.2f}",(x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),1)
            #表格插入
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row,0,QTableWidgetItem(str(idx+1)))
            self.table.setItem(row,1,QTableWidgetItem(cls_name))
            self.table.setItem(row,2,QTableWidgetItem(f"{conf:.2f}"))
            self.table.setItem(row,3,QTableWidgetItem(f"[{x1},{y1},{x2},{y2}]"))

        qimg = QImage(img.data,img.shape[1],img.shape[0],QImage.Format_RGB888)
        self.label_img.setPixmap(QPixmap.fromImage(qimg).scaled(self.label_img.size(),Qt.KeepAspectRatio))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = DisasterDetectWindow()
    win.show()
    sys.exit(app.exec_())
```

## 4、环境依赖
```bash
pip install ultralytics opencv-python pyqt5
```

## 5、VOC转YOLO标签转换脚本
```python
import os,xml.etree.ElementTree as ET
classes = ["landslide","stone","road_collapse","fallen_tree"]

def xml_to_yolo(xml_file,txt_out,w_img,h_img):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    lines = []
    for obj in root.findall("object"):
        cls = obj.find("name").text
        if cls not in classes:continue
        cid = classes.index(cls)
        b = obj.find("bndbox")
        xmin,ymin = float(b.find("xmin").text),float(b.find("ymin").text)
        xmax,ymax = float(b.find("xmax").text),float(b.find("ymax").text)
        cx = ((xmin+xmax)/2)/w_img
        cy = ((ymin+ymax)/2)/h_img
        bw = (xmax-xmin)/w_img
        bh = (ymax-ymin)/h_img
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(txt_out,"w",encoding="utf8")as f:
        f.write("\n".join(lines))
```

### 使用说明
1. 将训练完成得到`best.pt`权重放到`./weights/`目录
2. 运行`qt_disaster.py`直接启动可视化检测系统，支持图片检测，输出类别、置信度、坐标到表格。
3. 训练运行`python train_natural.py`。
。
