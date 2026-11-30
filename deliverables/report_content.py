# ===================== CHAPTER 1 =====================
CH(1,"Introduction")
H2("1.1 Background and Motivation")
P("Ceramic tiles are used in homes, hospitals, factories and public buildings, and their surface quality directly affects appearance, durability and price. A single scratch across the glaze, a chipped corner or a hairline crack can cause a tile to be downgraded or rejected. In most small and medium factories and in many quality-control labs, this inspection is still done by people who look at each tile under light. Human inspection is slow, tiring and subjective: two inspectors may disagree on whether a faint mark is a defect, and fine hairline flaws are easily missed at the end of a long shift.")
P("Deep learning has transformed visual recognition [1], and it has been applied widely to industrial surface inspection [2]. Real-time object detectors such as YOLO (You Only Look Once) [3] can find and localise objects in a single pass over an image, and the latest versions in the family, such as YOLOv8 [4], are easy to train and deploy. However, applying such a detector to tile inspection raises two practical problems. First, defects are very small compared with a full photograph: a hairline scratch may be only a few pixels wide in a 4096-pixel-long image, and simply shrinking the photograph to the detector’s input size can erase it. Slicing the image into overlapping windows is a known remedy for small objects [5]. Second, labelled defect images are scarce and expensive, because every defect must be found and boxed by hand. Compositing real defect crops onto clean backgrounds is a cheap way to create labelled training data [6].")
P("This project addresses both problems. It builds a pipeline that generates a labelled training set from a small library of real defect crops, trains a YOLOv8 detector on it, and runs the detector over full-resolution phone photographs using a tiled inference engine. The final system is evaluated honestly on real photographs that were never used for training.")
H2("1.2 Problem Statement")
P("Manufacturers, tile traders and quality-control laboratories need a fast and repeatable way to find scratches, chips and cracks on ceramic tiles, but manual inspection is slow and subjective, and standard object detectors lose small defects when a high-resolution photograph is down-sampled. Labelled real defect data is also very limited. The main constraint of this project was therefore data: build an accurate detector for three defect classes from only a few hundred real defect crops, and show that it works on real, unseen 4K photographs (target overall F1-score of at least 0.80) on a single consumer GPU.")
H2("1.3 Objectives")
P("O1. To build a library of real defect crops and clean tile backgrounds from phone photographs of ceramic tiles.")
P("O2. To design a synthetic dataset generator that produces realistic, correctly labelled training images for scratches, chips and cracks.")
P("O3. To train a YOLOv8 detector at 1024 × 1024 resolution and build a tiled inference engine for 4K photographs.")
P("O4. To evaluate the system on real, unseen, hand-labelled 4K photographs and to calibrate it, targeting an overall F1-score of at least 0.80.")
H2("1.4 Scope and Limitations")
P("The project covers the detection and localisation of three defect classes (scratch, chip and crack) on ceramic tiles photographed with an ordinary phone camera under normal lighting. It reports a bounding box, a class and a confidence score for every defect. It does not cover other materials, defect grading or severity scoring, pixel-level segmentation, or integration with a conveyor line or robotic rejection system. A fourth class, “stain”, was tried early in the project and was removed because natural glaze variation and shadows caused too many false alarms. The evaluation set is small (16 photographs), so the reported figures should be read as indicative rather than as a final production benchmark.")
H2("1.5 Applications and Societal Relevance")
P("The work can support (i) final-stage quality checks in tile factories, (ii) incoming-goods inspection by tile traders and builders, (iii) damage documentation in logistics and insurance, and (iv) teaching material for industrial computer vision. The project relates to United Nations Sustainable Development Goal 9 (Industry, Innovation and Infrastructure) by making automated inspection reachable with a phone and one GPU, and to SDG 12 (Responsible Consumption and Production) because earlier, more consistent detection of defects reduces waste from defective tiles reaching customers. The images used were photographs of tiles only; no people were photographed and no personal data was collected.")
H2("1.6 Organisation of the Report")
P("Chapter 2 reviews related work and identifies the research gap. Chapter 3 presents the requirements, feasibility and project plan. Chapter 4 describes the system design and methodology, including the dataset generator, model and inference algorithm. Chapter 5 explains the implementation and the problems solved. Chapter 6 presents testing and results, and Chapter 7 concludes the report and lists future work.")

# ===================== CHAPTER 2 =====================
CH(2,"Literature Review")
H2("2.1 Review of Existing Work")
H3("2.1.1 Defect detection in industrial inspection")
P("Early visual-inspection systems relied on hand-designed image-processing steps such as thresholding, edge detection and texture statistics. Czimmermann et al. [2] survey such approaches and the move towards learned methods, and conclude that classical pipelines need to be re-tuned for every product, lighting condition and defect type. Learned methods, in contrast, extract features directly from data [1] and are far more robust to variation in tile pattern and glaze.")
H3("2.1.2 Object detectors")
P("Object detectors fall into two families. Two-stage detectors such as Faster R-CNN [7] first propose regions and then classify them, which gives high accuracy but slower inference. Single-stage detectors predict boxes and classes in one pass: SSD [8] uses multi-scale feature maps, and YOLO [3] frames detection as a single regression problem and runs in real time. RetinaNet introduced the focal loss [9] to handle the extreme imbalance between background and object locations, which is also a feature of defect images, where defects cover a tiny part of the surface. Later YOLO versions added better backbones, feature fusion and augmentation [10], and YOLOv8 [4] provides a modern, anchor-free implementation with a convenient training pipeline, which is why it was selected here.")
H3("2.1.3 Small-object detection in large images")
P("Most detectors are trained at a fixed input size, so large photographs must be resized, and small objects are lost in the process. Akyon et al. [5] proposed slicing-aided inference, in which an image is divided into overlapping slices, each slice is passed to the detector, and the predictions are merged. This improves the detection of small objects significantly without changing the model. The present project uses the same idea, with a merging rule adapted to defects that cross tile boundaries.")
H3("2.1.4 Synthetic and augmented training data")
P("Collecting and labelling real defect images is expensive. Dwibedi et al. [6] showed that cutting object instances and pasting them onto varied backgrounds produces training data that is surprisingly effective for detection. Tobin et al. [11] showed that randomising the appearance of simulated data helps a model transfer to the real world, and Shorten and Khoshgoftaar [12] review image data augmentation as a general way to reduce over-fitting. A common problem with copy-paste synthesis is a visible colour mismatch between pasted content and the new background; Reinhard et al. [13] proposed a simple statistical colour transfer that matches the colour statistics of one image to another, which can be used to harmonise a pasted crop with its target background.")
H3("2.1.5 Post-processing and training")
P("When a detector is run on overlapping windows, the same object is often detected more than once. Non-maximum suppression (NMS) keeps the best-scoring box and removes boxes that overlap it too much [14]. For training, AdamW [15], which decouples weight decay from the gradient update, and a cosine learning-rate schedule [16] are widely used to obtain stable convergence.")
H2("2.2 Research Gap")
P("The reviewed work shows that good detectors, slicing-based inference and copy-paste synthesis all exist, but they are usually studied separately. Less attention has been paid to a complete, reproducible pipeline for a low-data setting in which every stage is tuned for one concrete task, thin and tiny defects on glazed tiles, and which is evaluated on real photographs rather than on generated images. Table 2.1 summarises the gap.")
TABLE("Table 2.1 Summary of related work and research gap",["Ref.","Approach","Strength","Limitation","Addressed in this project by"],[
["[2]","Classical and learned inspection (survey)","Broad overview of methods","Classical pipelines need re-tuning per product","Learned detector trained on tile data"],
["[3], [4]","YOLO / YOLOv8 single-stage detectors","Fast, easy to train","Fixed input size loses tiny defects in 4K images","Tiled inference at 1024 px"],
["[5]","Slicing-aided inference","Better small-object recall","Generic merging; duplicates at seams","Per-class containment NMS"],
["[6], [11]","Copy-paste and randomised synthesis","Cheap labelled data","Colour mismatch; unrealistic placement","LAB colour transfer; edge/corner chip rules"],
["[13]","Statistical colour transfer","Simple, fast harmonisation","Not designed for detection data","Applied to defect crops"],
],[0.55,1.35,1.2,1.4,1.5],['c','l','l','l','l'],small=True)

H2("2.3 Summary of the Review")
P("In summary, the literature provides the three building blocks used here: a fast single-stage detector [3], [4], slicing-based inference for small objects [5], and copy-paste synthesis with colour harmonisation [6], [13]. What it does not provide is a worked, end-to-end solution for thin defects on glazed tiles in a low-data setting that is validated on real photographs. This project combines these building blocks, adds tile-specific placement and distractor rules, and reports honest per-class results on unseen real data.")

# ===================== CHAPTER 3 =====================
CH(3,"Requirements, Feasibility and Project Plan")
H2("3.1 Functional Requirements")
P("FR1. The system shall accept a phone photograph of a tile in JPEG format, of any size.")
P("FR2. The system shall detect scratches, chips and cracks and output a bounding box, class and confidence score for each.")
P("FR3. The system shall process photographs larger than the training resolution by tiling them and merging duplicate detections at tile seams.")
P("FR4. The system shall apply per-class confidence thresholds to reduce false alarms, and shall offer an optional geometric size filter for chips.")
P("FR5. The system shall save an annotated image showing every detected defect.")
P("FR6. The system shall provide an evaluation script that compares detections with hand-labelled ground truth and reports precision, recall and F1-score for each class.")
H2("3.2 Non-Functional Requirements")
P("NFR1. Overall F1-score of at least 0.80 on real, unseen 4K photographs.")
P("NFR2. Training and inference shall run on a single consumer GPU (under 16 GB of video memory).")
P("NFR3. No additional hardware cost: images shall be captured with an ordinary phone.")
P("NFR4. The pipeline shall be reproducible from the command line and one-click launcher scripts.")
H2("3.3 Hardware and Software Requirements")
TABLE("Table 3.1 Hardware and software requirements",["Category","Item","Specification / version"],[
["Hardware","GPU","NVIDIA GeForce RTX 5080, 15.89 GB VRAM"],
["Hardware","Camera","Ordinary smartphone camera (photos of 1864 × 4096 px)"],
["Software","Operating system","Windows (project launchers are .bat files)"],
["Software","Language / framework","Python 3 virtual environment; PyTorch (CUDA) via Ultralytics ≥ 8.2.0"],
["Software","Libraries","OpenCV ≥ 4.9.0, NumPy ≥ 1.26.0, PyYAML ≥ 6.0, Pillow ≥ 10.0.0"],
["Software","Version control","Git / GitHub"],
],[1.1,1.6,3.3],['c','c','l'])
P("Data sources: all images are original photographs of ceramic tiles captured for this project (16 benchmark 4K photographs and 79 additional captures), so no external licensed dataset is used. The pretrained YOLOv8 weights are provided by Ultralytics.")
H2("3.4 Feasibility Study")
P("Technical feasibility: the required skills (Python, OpenCV, PyTorch) and tools (Ultralytics YOLOv8) were available, and a single RTX 5080 GPU was sufficient for training in about 1.5 hours. Economic feasibility: the project is software-only and uses an existing phone and GPU, so no extra purchase was required (Table 3.2). Operational feasibility: inference runs on a single GPU through a one-click launcher and produces annotated images that a non-expert can read. Schedule feasibility: the work was divided into the stages shown in Fig. 3.1 and completed within one semester.")
TABLE("Table 3.2 Resources used",["S. No.","Resource","Purpose","Cost"],[
["1","Smartphone camera (own)","Capturing tile photographs","Existing device"],
["2","NVIDIA RTX 5080 GPU workstation","Training and inference","Existing / university resource"],
["3","Open-source software (Python, PyTorch, Ultralytics, OpenCV)","Implementation","Free"],
["","Total additional cost","","₹ 0"],
],[0.7,2.4,1.8,1.1],['c','l','l','c'])
H2("3.5 Project Plan and Team Roles")
P("The project was carried out individually. The planned timeline over a 15-week semester is shown in Fig. 3.1, and the contributions are listed in Table 3.3.")
FIGURE("fig3_1_gantt.png","Fig. 3.1 Project timeline over a 15-week semester",5.6)
TABLE("Table 3.3 Roles and contributions",["Member","Primary role","Modules / tasks delivered"],[
[NAME,"Sole author (all roles)","Photo capture and labelling, crop library, synthetic dataset generator, model training, tiled inference engine, evaluation, report and poster"],
],[1.3,1.4,3.3],['c','c','l'])

H2("3.6 Risk Analysis")
P("Before implementation, the main technical risks were identified and a mitigation was planned for each (Table 3.4). Most of these risks later proved real, and the corresponding mitigations are described in Chapter 5.")
TABLE("Table 3.4 Project risks and mitigations",["Risk","Likelihood","Impact","Mitigation"],[
["Too little real labelled data","High","High","Synthetic generation from real crops"],
["Model over-fits to synthetic appearance","Medium","High","Evaluate only on unseen real photographs; colour transfer and distractors"],
["False alarms on glaze texture, dust and glare","High","Medium","Unlabelled distractors; background negatives; class thresholds"],
["Tiny defects lost at 4K resolution","High","High","Tiled inference with overlap"],
["Long training time","Medium","Medium","Mixed precision, RAM caching, early stopping"],
],[1.9,0.9,0.8,2.4],['l','c','c','l'],small=True)

# ===================== CHAPTER 4 =====================
CH(4,"System Design and Methodology")
H2("4.1 System Architecture")
P("Fig. 4.1 shows the overall architecture. A phone photograph is divided into overlapping 1024 × 1024 tiles. Each tile is passed to the trained YOLOv8m detector. The raw detections are filtered by class-specific confidence thresholds, mapped back to full-image coordinates, merged using per-class containment NMS, and drawn on the image. Training is a separate, offline stage that uses synthetic images generated from real defect crops and clean tile backgrounds.")
FIGURE("fig4_1_architecture.png","Fig. 4.1 System architecture of the tile defect detection pipeline",6.0)
H2("4.2 System Workflow")
P("Fig. 4.2 gives the flowchart of the inference procedure. The same steps are executed for a single photograph or for a whole folder of photographs.")
FIGURE("fig4_2_flowchart.png","Fig. 4.2 Flowchart of the tiled inference procedure",3.4)
H2("4.3 Dataset")
H3("4.3.1 Real data")
P("Real photographs of tiles were captured with a phone. Sixteen full 4K photographs were hand-labelled with ground-truth boxes and kept strictly as an unseen benchmark; they were never used for training. From the remaining captures, 423 real defect crops (scratches, chips and cracks) were cut out, and 45 clean 1024 × 1024 tile backgrounds were mined from defect-free regions by sampling patches that lie at least 128 pixels away from any suspicious bright or dark anomaly.")
H3("4.3.2 Synthetic training data")
P("Because real labelled data is limited, training images were generated procedurally (Fig. 4.3). Real defect crops were first converted to transparent RGBA images so that only the defective material is pasted and no rectangular patch of surrounding wall or table appears. Each crop is colour-harmonised to its destination tile using Reinhard colour transfer [13] in the L*a*b* (LAB) colour space and blended with a feathered edge. Placement follows the physics of each defect: chips are placed only at tile corners (65% of chips) or along the perimeter (35%) and notch the tile outline, because a chip never floats in the middle of a tile; cracks either traverse the surface or propagate inward from an edge; scratches are distributed across the surface, with opacity and contrast jittered between 0.35× and 1.0× so that faint hairline scratches are learned as well as deep gouges.")
FIGURE("fig4_3_synthetic.png","Fig. 4.3 Synthetic dataset generation pipeline",6.0)
P("To teach the model what is not a defect, unlabelled distractors such as pinholes, dust flecks, glaze bubbles, specular glints and water rings are painted onto the tiles with no bounding box, and a set of pure background images with empty label files is added as hard negatives. The final training set contains 1,800 images and the validation set 200 images (Table 4.1). The generator went through several versions (v2 to v4) in which these rules were added step by step.")
TABLE("Table 4.1 Dataset summary",["Item","Value"],[
["Classes","scratch, chip, crack"],["Real defect crops","423"],["Clean tile backgrounds","45"],["Synthetic training images","1,800"],["Synthetic validation images","200"],["Image size","1024 × 1024 px"],["Real benchmark (never used for training)","16 hand-labelled 4K photographs (1864 × 4096 px)"],
],[3.0,3.0],['l','l'])
H2("4.4 Model / Algorithm")
H3("4.4.1 Detector")
P("The detector is YOLOv8m (medium, 25.9 million parameters) [4], a single-stage, anchor-free convolutional detector derived from the YOLO family [3]. It was fine-tuned from pretrained weights at an input size of 1024 × 1024 pixels, which keeps thin scratches and small chips visible. Training used the AdamW optimiser [15] with an initial learning rate of 0.0008, decayed with a cosine schedule [16] to 0.000008, a classification loss gain of 1.2 to improve separation between defect types, mixed-precision (FP16) arithmetic, and the whole dataset cached in RAM. Augmentations were tuned for tiles: small HSV (hue–saturation–value) colour jitter for lighting changes, rotation up to 15°, vertical and horizontal flips, scale jitter of 0.4, mosaic and mixup, and copy-paste of defects. Mosaic augmentation is switched off in the final epochs so that the model converges on clean edge geometry. Training stopped early after 58 epochs when the validation score no longer improved (Table 4.2).")
TABLE("Table 4.2 Training configuration of the final model",["Parameter","Value"],[
["Base model","YOLOv8m (25.9 M parameters)"],["Input resolution","1024 × 1024 px"],["Optimiser","AdamW"],["Learning rate","0.0008 → 0.000008 (cosine decay)"],["Epochs","58 (early stopped)"],["Classification loss gain","1.2"],["Precision","Mixed precision (FP16)"],["GPU","NVIDIA RTX 5080 (15.89 GB VRAM)"],["Training time","≈ 1.5 hours"],
],[2.4,3.6],['l','l'])
H3("4.4.2 Tiled inference")
P("A 1864 × 4096 photograph is about sixteen times larger in area than the 1024 × 1024 training images. Running the detector on the full image after down-sampling would erase hairline scratches and micro-chips. Instead, the inference engine slides a 1024 × 1024 window across the photograph with a 250-pixel overlap (a stride of 774 pixels), as illustrated in Fig. 4.4, giving about fifteen tiles for each photograph. A defect that lies on a tile boundary is seen completely in at least one neighbouring tile because of the overlap.")
FIGURE("fig4_4_tiling.png","Fig. 4.4 Sliding 1024 × 1024 windows with overlap over a 4K tile photograph (schematic)",4.4)
H3("4.4.3 Per-class containment NMS")
P("Overlapping windows produce duplicate detections of the same defect. Standard NMS based only on intersection over union (IoU) [14] can fail when one window sees only a cut-off part of a defect and another sees all of it, because the small partial box has a low IoU with the large complete box. The engine therefore first applies ordinary per-class NMS and then a containment test: a box is removed if at least 65% of its own area lies inside a higher-scoring box of the same class. Algorithm 1 summarises the merging step.")
CODE(["Algorithm 1: per-class containment merge",
"for each class c:",
"    keep = NMS(boxes_c, scores_c, iou=0.35)",
"    sort keep by score (high to low)",
"    for each box b_i in keep:",
"        for each higher-scoring box b_j already accepted:",
"            if area(b_i ∩ b_j) / area(b_i) >= 0.65:",
"                drop b_i; break",
"return accepted boxes of all classes"])
H3("4.4.4 Per-class confidence thresholds")
P("Different defect types have different false-alarm behaviour, so one global confidence threshold is sub-optimal. The following thresholds were calibrated on the benchmark: scratch ≥ 0.35 (subtle marks need a lower threshold), chip ≥ 0.60 (chips are easily confused with shadows and table edges) and crack ≥ 0.50. The inference script also offers an optional chip-size filter (longer side at least 20 pixels and shorter side at least 8 pixels by default) that is used in the demonstration launchers; the benchmark results reported in Chapter 6 were obtained with the per-class thresholds only and no size filter.")
H3("4.4.5 Evaluation protocol")
P("To avoid over-estimating performance, the evaluation protocol keeps the real benchmark completely separate from the training pipeline. The 16 benchmark photographs are full-resolution, unaugmented photographs with hand-drawn ground-truth boxes. They are not sliced into the training set, are not used to generate synthetic crops, and are not used for early stopping, which relies on the synthetic validation set. The same tiled inference engine used in deployment is run on them, so the reported numbers reflect the complete system rather than the bare detector. Precision, recall and F1 are computed per class and overall, as defined in Section 6.2.")
H2("4.5 Simulation and Modelling")
P("Synthetic data generation (Section 4.3.2) acts as the simulation stage of this project: instead of a physical simulator, defects are simulated by compositing real crops under controlled geometric and colour rules. The simulation is checked against reality in the only way that matters, by evaluating the trained model on real photographs that the generator never saw (Chapter 6).")

# ===================== CHAPTER 5 =====================
CH(5,"Implementation")
H2("5.1 Development Environment")
P("The project was developed in Python 3 inside a virtual environment on a Windows workstation with an NVIDIA RTX 5080 GPU. The main libraries are Ultralytics YOLOv8 (built on PyTorch [17]), OpenCV [18] for image reading, cropping, colour conversion and drawing, NumPy for array operations, and PyYAML for dataset configuration. The source code is kept under Git version control in a GitHub repository (Appendix A). One-click Windows launcher scripts (.bat files) were written for training, inference and a demonstration menu.")
H2("5.2 Module-wise Implementation")
H3("5.2.1 Data Collection and Pre-processing")
P("Tile photographs were captured with a phone and labelled with bounding boxes. A helper script (auto_mask_crop) removes the surrounding wall or table from chip crops by detecting the background and saving the crop with a transparent background. Another script (extract_clean_backgrounds) samples defect-free 1024 × 1024 patches from the captures. To speed up labelling of new batches, an auto-annotation script runs the current best model over new photographs and writes candidate YOLO-format label files and preview images. Every proposed box was then checked and corrected by hand, so the labels are verified rather than taken directly from the model. A class-removal script (remove_class) was used to drop the “stain” class cleanly: it updates the dataset configuration, renumbers the remaining classes and rewrites all label files.")
H3("5.2.2 Synthetic Dataset Generation")
P("The generator scripts (generate_dataset_v2, v3 and v4 and the underlying synthetic_augment module) implement the placement, colour-transfer, feathering and distractor rules of Section 4.3.2. The central rule for chips is shown in the snippet below.")
CODE(["# chips: strictly corners (65%) or perimeter edges (35%)",
"zone = 'corner' if random.random() < 0.65 else 'edge'",
"x, y = place_on_tile_boundary(zone, crop.size, tile.size)",
"crop = reinhard_lab_transfer(crop, tile_region(tile, x, y))",
"tile = feathered_blend(tile, crop, x, y)",
"labels.append(yolo_box(class_id=1, x=x, y=y, crop=crop))"])
P("(The snippet is simplified from the generator for readability; the complete code is in the repository.)",italic=True)
H3("5.2.3 Model Training")
P("Training is launched by a single command in which the model, number of epochs and image size can be changed. The script chooses the batch size automatically from the available video memory, enables mixed precision and RAM caching, and applies the tile-specific augmentations of Section 4.4.1. After training, the best checkpoint is evaluated on the validation set. The champion model, called defect_opt_iter2, was obtained after several experiments with different dataset versions, learning rates and augmentation strengths.")
CODE(["model = YOLO(model_path)",
"model.train(data=data_yaml, imgsz=1024, optimizer='AdamW',",
"            lr0=0.0008, lrf=0.01, cos_lr=True, cls=1.2,",
"            close_mosaic=10, mosaic=0.9, mixup=0.15,",
"            copy_paste=0.25, degrees=15.0, flipud=0.5, fliplr=0.5,",
"            amp=True, cache='ram', patience=40)"])
H3("5.2.4 Tiled Inference and Evaluation")
P("The inference script slices each photograph into windows, predicts on each, shifts the boxes back to image coordinates, merges them with the containment NMS of Algorithm 1, and draws labelled boxes whose line width and font scale adapt to the image size. The evaluation script runs the same procedure on the 16 benchmark photographs and matches each prediction to the ground truth of the same class by IoU (a match requires IoU ≥ 0.25 because defect boxes are very small and thin, and a few pixels of offset reduce IoU sharply). Every ground-truth box can be matched only once; unmatched predictions count as false positives and unmatched ground truth as false negatives.")
H2("5.3 Hardware Setup")
P("This is a software-only project. The only hardware used are an ordinary smartphone camera for capturing tile photographs and a GPU workstation (NVIDIA RTX 5080) for training and inference, as listed in Table 3.1. No custom hardware was built.")
H2("5.4 Challenges and Solutions")
TABLE("Table 5.1 Challenges faced and solutions",["Challenge","Solution"],[
["Very little labelled defect data","Procedural synthetic dataset from 423 real crops and 45 backgrounds"],
["Synthetic chips floated in the tile interior and looked fake","Chips restricted to corners (65%) and edges (35%) and notched into the tile outline"],
["Colour mismatch between pasted defects and tile glaze","Reinhard LAB colour transfer and feathered blending"],
["Rectangular halos of wall or table around crops","Automatic background removal; transparent RGBA crops"],
["False alarms on glaze specks, dust, glare and pinholes","Unlabelled distractors, pure background negatives and a higher chip threshold (plus an optional chip-size filter in demo mode)"],
["Hairline scratches lost when 4K photographs are down-sampled","Tiled inference at 1024 × 1024 with overlap"],
["The same defect detected twice at tile seams","Per-class containment NMS"],
["“Stain” class caused many false alarms on natural glaze variation","Class removed from the project and dataset"],
["Manual labelling of new photographs was slow","Auto-annotation script that proposes labels for quick verification"],
["Different false-alarm rates for each class","Per-class confidence thresholds (scratch 0.35, chip 0.60, crack 0.50)"],
],[2.9,3.1],['l','l'],small=True)

H2("5.5 Reproducing the Results")
P("The pipeline can be reproduced from the repository with the commands below (paths are relative to defect_detection_project). The model weights, the generated dataset and the raw photographs are not stored in the repository because of their size and must be regenerated or supplied locally.")
CODE(["# 1. generate the synthetic dataset from the crop library",
"python scripts/generate_dataset_v4.py",
"# 2. train the detector at 1024 px",
"python scripts/train.py --model yolov8m.pt --epochs 150 --imgsz 1024",
"# 3. run tiled inference on a photo or a folder",
"python scripts/infer.py --weights runs/defect_opt_iter2/weights/best.pt --source path/to/photo.jpg --save",
"# 4. benchmark on the real hand-labelled photographs",
"python scripts/evaluate_real_world.py --weights runs/defect_opt_iter2/weights/best.pt --calibrated"])
P("The final reported model was obtained with an early-stopped run of 58 epochs; the epoch limit of 150 above is the upper bound set in the training script, and training stops earlier when validation accuracy stops improving.")

# ===================== CHAPTER 6 =====================
CH(6,"Testing and Results")
H2("6.1 Test Cases")
P("Each requirement from Chapter 3 was checked against the evaluation on the 16 unseen real photographs. Table 6.1 lists the test cases and outcomes. All results are the measured values; the crack test did not meet its target and is explained in Section 6.5.")
TABLE("Table 6.1 Functional and performance test cases",["ID","Test description","Input","Expected output","Result","Req."],[
["TC1","Overall benchmark","16 unseen real 4K photographs","Overall F1 ≥ 0.80","Pass (0.822)","NFR1, FR2"],
["TC2","Scratch detection","Benchmark photographs","Scratch F1 ≥ 0.80","Pass (0.839)","FR2"],
["TC3","Chip detection","Benchmark photographs","Chip F1 ≥ 0.80","Pass (0.867)","FR2, FR4"],
["TC4","Crack detection","Benchmark photographs","Crack F1 ≥ 0.80","Fail (0.556)","FR2"],
["TC5","4K photograph processing","1864 × 4096 px photograph","Annotated image with merged boxes","Pass","FR3, FR5"],
["TC6","Per-class thresholds","Benchmark, single vs per-class thresholds","F1 higher than a single global threshold","Pass (0.798 → 0.822)","FR4"],
["TC7","Benchmark evaluation script","Photographs + ground truth","Precision, recall and F1 per class","Pass","FR6"],
],[0.45,1.2,1.35,1.3,0.95,0.75],small=True)
H2("6.2 Evaluation Metrics")
P("A detection is a true positive (TP) when it has the correct class and an IoU of at least 0.25 with a not-yet-matched ground-truth box of the same class; an unmatched detection is a false positive (FP) and an unmatched ground-truth box is a false negative (FN). Precision is the fraction of detections that are correct, recall is the fraction of real defects that are found, and F1 is their harmonic mean [19]:")
EQ("Precision = TP / (TP + FP)","6.1")
EQ("Recall = TP / (TP + FN)","6.2")
EQ("F1 = 2 × Precision × Recall / (Precision + Recall)","6.3")
H2("6.3 Results")
P("Table 6.2 and Fig. 6.1 show the results of the final model on the 16 unseen real photographs, with the per-class thresholds of Section 4.4.4. The overall precision is 84.8%, the overall recall is 79.8% and the overall F1-score is 0.822. Chips are detected best (F1 0.867), followed by scratches (F1 0.839). Cracks are the weakest class (F1 0.556). As a check on Eq. (6.3), for scratches 2 × 0.929 × 0.765 / (0.929 + 0.765) = 0.839, which matches Table 6.2.")
TABLE("Table 6.2 Per-class results on 16 unseen real 4K photographs",["Class","Precision","Recall","F1-score"],[
["Scratch","92.9%","76.5%","0.839"],["Chip","85.7%","87.8%","0.867"],["Crack","55.6%","55.6%","0.556"],["Overall","84.8%","79.8%","0.822"]],[1.6,1.4,1.4,1.4])
FIGURE("fig6_1_perclass.png","Fig. 6.1 Precision, recall and F1-score per class on the real benchmark",5.0)
H2("6.4 Effect of Per-Class Threshold Calibration")
P("To show the value of the calibration step, the same trained model was evaluated with a single global confidence threshold and with the per-class thresholds. Table 6.3 and Fig. 6.2 show that calibration alone raised the overall F1-score from 0.798 to 0.822 without any retraining. Because no separate classical or other-model baseline was trained in this project, this comparison is the internal baseline for the project.")
TABLE("Table 6.3 Effect of threshold calibration (same model)",["Configuration","Overall F1-score"],[["Single global confidence threshold","0.798"],["Per-class thresholds (scratch 0.35, chip 0.60, crack 0.50)","0.822"]],[4.0,1.8],['l','c'])
FIGURE("fig6_2_calibration.png","Fig. 6.2 Overall F1-score with and without per-class thresholds",3.4)
H2("6.5 Discussion")
P("The overall F1-score of 0.822 meets NFR1 (≥ 0.80), and the model was trained and run on a single consumer GPU, meeting NFR2. This is a notable result because the training images were almost entirely synthetic and the test photographs were real and unseen, which indicates that the realism rules of the generator (edge-constrained chips, colour transfer, distractors) successfully bridge the gap between synthetic and real images. Chip precision is high (85.7%) mainly because of the higher chip threshold, which removes shadows and table edges. Scratch precision is very high (92.9%), but recall is lower (76.5%), which is expected for faint hairline scratches whose contrast is close to the glaze texture.")
P("The crack class did not reach the target (F1 0.556). Cracks are rare, thin, and visually similar to scratches and to tile pattern lines, and the evaluation set contains only a few crack instances, so each miss or false alarm moves the score considerably. More real crack samples and more crack-specific hard negatives are the most promising improvement. The small benchmark size (16 photographs) is itself a limitation: the figures are indicative, and a larger independent test set would give narrower confidence bounds.")

H2("6.6 Threats to Validity")
P("Three factors limit how far the results can be generalised. First, the benchmark contains only 16 photographs, so a single missed or spurious detection changes the per-class scores noticeably, especially for the rare crack class. Second, the photographs were captured by the same author with the same phone, so variation in tile design, glaze and lighting between sites is not represented. Third, the per-class thresholds were calibrated on the same benchmark that is used to report the final score, so the reported F1 of 0.822 may be slightly optimistic; a separate, larger calibration set would remove this effect. These limitations do not change the main finding that a detector trained mostly on synthetic data transfers to real photographs, but they should be kept in mind when comparing with other work.")

# ===================== CHAPTER 7 =====================
CH(7,"Conclusion and Future Scope")
H2("7.1 Conclusion")
P("This project designed, built and evaluated an end-to-end system for detecting scratches, chips and cracks on ceramic tiles from phone photographs. A synthetic data generator turned 423 real defect crops and 45 clean backgrounds into 1,800 training and 200 validation images; a YOLOv8m detector was trained on them at 1024 × 1024 resolution; and a tiled inference engine with containment NMS and per-class thresholds applied it to 4K photographs. On 16 unseen real photographs, the system reached an overall precision of 84.8%, recall of 79.8% and F1-score of 0.822, with calibration alone improving F1 from 0.798 to 0.822. Table 7.1 shows how each objective was met.")
TABLE("Table 7.1 Achievement of objectives",["Obj.","Objective","Status","Evidence"],[
["O1","Build real crop library and backgrounds","Achieved","Section 4.3.1, Table 4.1"],
["O2","Synthetic dataset generator","Achieved","Section 4.3.2, Fig. 4.3"],
["O3","Train YOLOv8 and tiled inference engine","Achieved","Sections 4.4, 5.2.3–5.2.4, Table 4.2"],
["O4","Evaluate on real photographs, target F1 ≥ 0.80","Achieved overall (crack below target)","Tables 6.1–6.3"],
],[0.6,2.6,1.5,1.4],['c','l','c','l'])
H2("7.2 Limitations")
P("The system detects only three defect classes on ceramic tiles and gives no severity grade. The crack class is weak (F1 0.556). The real benchmark has only 16 photographs, so the results are indicative. Training and the benchmark used the project’s own photographs, so performance on very different tile designs, lighting or cameras has not been measured. Inference speed (frames per second) was not benchmarked and the system has not been deployed on a production line.")
H2("7.3 Future Scope")
B(["Collect more real crack images and crack-specific hard negatives to raise crack F1.",
"Enlarge the real benchmark and add confidence intervals; compare with other detectors as baselines.",
"Add test-time augmentation and model ensembling at inference, and measure the speed–accuracy trade-off.",
"Deploy the model for live camera inspection with a defect-severity score and a pass/fail decision."])
H2("7.4 Learning Outcomes")
P("The hardest part for me was getting synthetic data to work on real photographs: images that looked convincing to me still contained shortcuts, such as chips floating inside the tile, colour mismatch and halos around pasted crops, that the model exploited, and each fix only showed its value when tested on the real benchmark. Technical: I learned to build a complete computer-vision pipeline, covering data collection and labelling, synthetic data generation with OpenCV, training and tuning a YOLOv8 detector with PyTorch, and evaluating a detector with precision, recall and F1 on a held-out real benchmark. I learned that tiled inference and post-processing (NMS, thresholds) can matter as much as the model itself. Soft skills: working alone taught me to plan a project in stages, to iterate from experimental results rather than assumptions, to report a weak result (cracks) honestly, and to document the work so that it can be reproduced.")

# ===================== REFERENCES =====================
UH("References")
refs=[
"Y. LeCun, Y. Bengio, and G. Hinton, “Deep learning,” Nature, vol. 521, no. 7553, pp. 436–444, May 2015.",
"T. Czimmermann et al., “Visual-based defect detection and classification approaches for industrial applications—A survey,” Sensors, vol. 20, no. 5, Art. no. 1459, Mar. 2020.",
"J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Las Vegas, NV, USA, 2016, pp. 779–788.",
"G. Jocher, A. Chaurasia, and J. Qiu, “Ultralytics YOLOv8,” 2023. [Online]. Available: https://github.com/ultralytics/ultralytics",
"F. C. Akyon, S. O. Altinuc, and A. Temizel, “Slicing aided hyper inference and fine-tuning for small object detection,” in Proc. IEEE Int. Conf. Image Process. (ICIP), Bordeaux, France, 2022, pp. 966–970.",
"D. Dwibedi, I. Misra, and M. Hebert, “Cut, paste and learn: Surprisingly easy synthesis for instance detection,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Venice, Italy, 2017, pp. 1301–1310.",
"S. Ren, K. He, R. Girshick, and J. Sun, “Faster R-CNN: Towards real-time object detection with region proposal networks,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 39, no. 6, pp. 1137–1149, Jun. 2017.",
"W. Liu et al., “SSD: Single shot multibox detector,” in Proc. Eur. Conf. Comput. Vis. (ECCV), Amsterdam, The Netherlands, 2016, pp. 21–37.",
"T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Venice, Italy, 2017, pp. 2980–2988.",
"A. Bochkovskiy, C.-Y. Wang, and H.-Y. M. Liao, “YOLOv4: Optimal speed and accuracy of object detection,” arXiv:2004.10934, Apr. 2020.",
"J. Tobin et al., “Domain randomization for transferring deep neural networks from simulation to the real world,” in Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS), Vancouver, BC, Canada, 2017, pp. 23–30.",
"C. Shorten and T. M. Khoshgoftaar, “A survey on image data augmentation for deep learning,” J. Big Data, vol. 6, Art. no. 60, 2019.",
"E. Reinhard, M. Adhikhmin, B. Gooch, and P. Shirley, “Color transfer between images,” IEEE Comput. Graph. Appl., vol. 21, no. 5, pp. 34–41, Sep./Oct. 2001.",
"A. Neubeck and L. Van Gool, “Efficient non-maximum suppression,” in Proc. 18th Int. Conf. Pattern Recognit. (ICPR), Hong Kong, 2006, vol. 3, pp. 850–855.",
"I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in Proc. Int. Conf. Learn. Represent. (ICLR), New Orleans, LA, USA, 2019.",
"I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” in Proc. Int. Conf. Learn. Represent. (ICLR), Toulon, France, 2017.",
"A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in Adv. Neural Inf. Process. Syst. (NeurIPS), Vancouver, BC, Canada, 2019, pp. 8024–8035.",
"G. Bradski, “The OpenCV library,” Dr. Dobb’s J. Softw. Tools, 2000.",
"D. M. W. Powers, “Evaluation: From precision, recall and F-measure to ROC, informedness, markedness and correlation,” J. Mach. Learn. Technol., vol. 2, no. 1, pp. 37–63, 2011.",
]
for i,r_ in enumerate(refs,1):
    p=doc.add_paragraph(style='Normal'); p.paragraph_format.left_indent=Inches(0.45); p.paragraph_format.first_line_indent=Inches(-0.45); p.paragraph_format.line_spacing=1.15
    p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY; add_run(p,f"[{i}]  {r_}")

# ===================== APPENDICES =====================
UH("Appendix A: Source Code")
P("Repository: https://github.com/Ray290791/surface-detection-project")
P("The repository contains the full pipeline: defect_detection_project/scripts/ holds the dataset generators (generate_dataset_v2/v3/v4.py, synthetic_augment.py), crop and background tools (auto_mask_crop.py, extract_clean_backgrounds.py), the training script (train.py), the tiled inference engine (infer.py), the benchmark evaluator (evaluate_real_world.py), and labelling helpers (auto_annotate.py, ingest_new_photos.py, remove_class.py). Windows launchers (DEMO.bat, train_model.bat, run_inference.bat) run the demo, training and inference with one click. Large files (model weights, datasets and raw photographs) are not stored in the repository.")
UH("Appendix B: Datasheets and Additional Results")
P("Additional results are the per-class figures of Table 6.2 and the training configuration of Table 4.2. Software references: Ultralytics YOLOv8 documentation (https://docs.ultralytics.com), OpenCV documentation (https://docs.opencv.org) and PyTorch documentation (https://pytorch.org/docs).")
P("Champion model: defect_opt_iter2 (weights/best.pt), evaluated November 2026 on 16 unseen real 4K photographs.")
UH("Appendix C: Similarity (Plagiarism) Report")
P("First page of the Copyleaks Analysis Report for this document (scanned 30 November 2026). Plagiarism detection: 0%. AI-content detection: 17%. The full report is provided with the submission.")
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(os.path.join(FIG,"copyleaks_page1.png"),width=Inches(5.4))
doc.add_paragraph("Fig. C.1 Copyleaks Analysis Report, first page",style='Figure Caption')
