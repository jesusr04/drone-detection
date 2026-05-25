from yolo26mlx import YOLO

model = YOLO("models/yolo26n-drone.safetensors")
model.train(data="configs/drone.yaml", epochs=50, batch=8, imgsz=640)
