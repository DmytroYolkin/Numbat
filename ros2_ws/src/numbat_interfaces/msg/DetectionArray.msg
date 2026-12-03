# yolo_seg -> target_memory, dashboard. Sensor stream: best effort.

# stamp = CAPTURE time of the source image (not publish time): capture-to-detection latency (PER-02),
# image age and depth lookup all use it. frame_id = camera optical frame of the source image.
std_msgs/Header header
uint32 image_width
uint32 image_height
string model                  # active model variant, e.g. "yolo11n-seg fp16" (dashboard)
float32 inference_ms          # preprocess + infer + postprocess for this frame
Detection[] detections
