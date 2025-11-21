class Model():
    model = "Model name to load.<br>YOLO default value is yolo11n.pt<br>We override default value to predefined model path."
    verbose = "Option to display verbose logs on model load.<br>YOLO default value is False."


class Pred():
    source = "Input for inference.<br>Allowed source types:<br><i>image, video or directory path, csv (with paths), glob pattern, image url</i>.<br>YOLO default is None."
    conf = "Option to set lower confidence threshold for detections.<br>YOLO default is 0.25."
    iou = "Option to set lower IoU threshold.<br>YOLO default is 0.7."
    imgsz = "Option to set image size during preprocessing for inference.<br>YOLO default is 640."
    rect = "Option to optimize image size during preprocessing for improved inference speed.<br>YOLO default is True."
    half = "Option for enabling half-precision (FP16) inference on supported GPUs.<br>YOLO default is False."
    device = "Option for specifying device used for inference.<br>YOLO default is None.<br>We override default value to 0."
    batch = "Option for batch processing.<br>Should be used only when source is a <b>directory</b>.<br>YOLO default is 1."
    max_det = "Upper detection count threshold.<br>YOLO default is 300."
    vid_stride = "Option for frame stride for video inputs.<br>YOLO default is 1."
    stream_buffer = "Option for utilizing a buffer for frames of video streams during inference.<br>YOLO default is False."
    embed = "Option for specifying layers for feature extraction.<br>YOLO default is None.<br><i>Note</i>: This affects the return object of the predict function!"
    visualize = "Option for providing visualization of model features during inference.<br>YOLO default is False."
    augment = "Option for enhancing detection robustness at the cost of inference speed.<br>YOLO default is False."
    ag_nms = "Option for merging overlapping detection boxes of different classes.<br>YOLO default is False."
    cls = "Option to filter, which classes to predict.<br>YOLO default is None."
    project = "Option to set inference output directory.<br>YOLO default is None.<br>We override default value to mount/volume path."
    name = "Option to set inference output subdirectory.<br>YOLO default is None."
    stream = "Option for memory-efficient processing of videos or large image datasets.<br>YOLO default is False."
    verbose = "Option to display detailed inference logs in terminal (or in this case docker logs).<br>YOLO default is True."
    compile = "Option to compile model for speedup with a safe fallback.<br>YOLO default is False."
    save = "Option to save annotated output.<br>YOLO default for CLI is True and for Python is False.<br>We override default value to True."
    save_frame = "Option to save video frames as images.<br>YOLO default is False."
    save_txt = "Option to save detection results in a text file with the following format [cls, x_center, y_center, w, h, conf].<br>YOLO default is False."
    save_conf = "Option to include confidence scores in text files.<br>YOLO default is False."
    save_crop = "Option to save cropped images of detections.<br>YOLO default is False.<br>We override default value to True."
    show_lb = "Option to display labels for detections in visual output.<br>YOLO default is True."
    show_conf = "Option to display confidence for detections in visual output.<br>YOLO default is True."
    show_b = "Option to display bounding boxes for detections in visual output.<br>YOLO default is True."
    ln_width = "Option to specify line width of displayed bounding boxes.<br>YOLO default is None."


class Req():
    m_args = "Arguments for YOLO model loading.<br>This interface only supports loading models using model name and doesn't allow setting the task argument.<br>Note:<br>YOLO is capable of downloading models if correct name is provided.<br>To avoid re-downloading models each time a new container is created, we suggest to use a mount/volume with models pre-downloaded."
    p_args = "Arguments for the YOLO predict.<br>This interface <b>limits the range of sources for inference</b>:<br><i>image path, directory, csv, glob pattern, url to image</i><br>The limitation above leads these predict args to be <b>unsupported</b> by this interface as well:<br><i>vid_stride, stream_buffer, retina_masks, embed, stream, compile, show, save_frames</i>"


class ResultBoxes():
    data = "List of <b>detection boxes</b>.<br>Box format:<br><i>[x1, y1, x2, y2, conf, cls]</i>"
    xyxy = "List of <b>detection boxes</b>.<br>Box format:<br><i>[x1, y1, x2, y2]</i>"
    conf = "List of <b>confidence scores</b> for each box."
    cls = "List of <b>class labels</b> for each box."
    xywh = "List of <b>detection boxes</b>.<br>Box format:<br><i>[x, y, w, h]</i>"
    xyxyn = "List of normalized <b>detection boxes</b>.<br>Box format:<br><i>[x1, y1, x2, y2]</i>"
    xywhn = "List of normalized <b>detection boxes</b>.<br>Box format:<br><i>[x, y, w, h]</i>"


class ResultMasks():
    xy = "List of <b>segments</b> in pixel coordinates [x, y]."
    xyn = "List of normalized <b>segments</b> in pixel coordinates [x, y]."


class ResultProbs():
    data = "List of <b>probabilities</b> for each class."
    top1 = "Index of class with highest probability."
    top1conf = "Probability score for top1 index."
    top5 = "List of 5 class indexes with the highest probability."
    top5conf = "List of probabilities for top5 indexes."


class ResultKeypoints():
    data = "List of detections and their <b>keypoints list</b>.<br>Keypoints format:<br><i>[x, y, conf]</i>"
    has_visible = "Indication of visibility info presence for keypoints."
    xy = "List of <b>keypoints coordinates</b>.<br>Keypoints format:<br><i>[x, y]</i>"
    xyn = "List of <b>normalized keypoints coordinates</b>.<br>Keypoints format:<br><i>[x, y]</i>"
    conf = "List of <b>confidence scores</b> for keypoints."


class ResultOBB():
    data = "List of <b>oriented detection boxes</b>.<br>Box format:<br><i>[x, y, w, h, r, conf, cls]</i>"
    xywhr = "List of <b>oriented detection boxes</b>.<br>Box format:<br><i>[x, y, w, h, r]</i>"
    conf = "List of <b>confidence scores</b> for each oriented box."
    cls = "List of <b>class labels</b> for each box."
    xyxyxyxy = "List of <b>oriented detection boxes</b>.<br>Box format:<br><i>[x1, y1, x2, y2, x3, y3, x4, y4]</i>"
    xyxyxyxyn = "List of <b>normalized oriented detection boxes</b>.<br>Box format:<br><i>[x1, y1, x2, y2, x3, y3, x4, y4]</i>"
    xyxy = "List of <b>oriented detection boxes</b>.<br>Box format:<br><i>[x1, y1, x2, y2]</i>"


class Results():
    orig_shape = "Shape (width and height) of the input image."
    boxes = "This sub-result is present for these tasks:<br><i>segmentation, detection, pose</i><br>The following attributes from YOLO Result class were omitted:<br><i>orig_shape, is_track, id</i>"
    masks = "This sub-result is present only for <i>segmentation</i> task.<br>The following attributes from YOLO Result class were omitted:<br><i>data, orig_shape</i>"
    probs = "This sub-result is present only for <i>classification</i> task.<br>The following attributes from YOLO Result class were omitted:<br><i>orig_shape</i>"
    keypoints = "This sub-result is present only for <i>pose</i> task.<br>The following attributes from YOLO Result class were omitted:<br><i>orig_shape</i>"
    obb = "This sub-result is present only for <i>pose</i> task.<br>The following attributes from YOLO Result class were omitted:<br><i>orig_shape, is_track, id</i>"
    speed = "Inference speed info."
    names = "Classes and their ids."
    path = "Input image path."
    save_dir = "Output directory path."
