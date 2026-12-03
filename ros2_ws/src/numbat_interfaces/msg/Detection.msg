# One object found by yolo_seg in a base-camera image (context/01 §8.1).

string object_class           # class name from config/objects.yaml
float32 score                 # 0..1

# Axis-aligned box in pixels of the source image (DetectionArray.image_width x image_height)
float32 x_min
float32 y_min
float32 x_max
float32 y_max

# Instance mask cropped to the box: mono8, width = ceil(x_max) - floor(x_min), origin at (floor(x_min), floor(y_min)),
# 255 = object pixel. Used to read depth on the object itself, not the floor (§8.1).
sensor_msgs/Image mask
