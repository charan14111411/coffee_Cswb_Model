CWSB outer-layer detection model (sample): cwsb_outer_det_v1

Classes (id: name): 0: Ridges, 1: egg, 2: holes, 3: swellings, 4: symptoms
Input size: 640 x 640.  Suggested confidence: 0.25 (raise it for fewer false alarms, lower it to miss less).

Run on a Raspberry Pi (Python):
    pip install ultralytics
    from ultralytics import YOLO
    model = YOLO('cwsb_outer_det_v1_ncnn_model')        # fastest on a Pi; or 'cwsb_outer_det_v1.pt' / 'cwsb_outer_det_v1.onnx'
    r = model.predict('frame.jpg', imgsz=640, conf=0.25)[0]
    for c, s, box in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
        print(model.names[int(c)], float(s), box.tolist())

Use the class NAME, not the number.
Test results are in model_info.json. The test photos are near-copies of the training
photos (one photo per second, random split), so expect weaker results on new stems.
This is a separate model: not the normal-camera classifier (cwsb_v4), not the microscope model.
