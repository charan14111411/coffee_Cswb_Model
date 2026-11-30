CWSB microscope detection model: cwsb_micro_det_v2

Classes (id: name): 0: hole, 1: crack, 2: egg, 3: symptoms
Input size: 512 x 512.  Suggested confidence: 0.25 (raise it for fewer false alarms, lower it to miss less).

Run on a Raspberry Pi (Python):
    pip install ultralytics
    from ultralytics import YOLO
    model = YOLO('cwsb_micro_det_v2_ncnn_model')        # fastest on a Pi; or 'cwsb_micro_det_v2.pt' / 'cwsb_micro_det_v2.onnx'
    r = model.predict('frame.jpg', imgsz=512, conf=0.25)[0]
    for c, s, box in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
        print(model.names[int(c)], float(s), box.tolist())

Use the class NAME for the alarm rule, not the number.
Test results are in model_info.json. All training and test frames come from one
coffee stem, so expect weaker results on new plants.
