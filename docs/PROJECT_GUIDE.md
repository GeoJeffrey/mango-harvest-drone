# Project guide: how the mango drone sees

A plain-language walkthrough of what this system does, how each part works, and why it was built this way. No deep-learning background needed.

## The problem in one paragraph

A drone that harvests mangoes has to do what a human picker does without thinking: spot the fruit among thousands of leaves, decide whether each one is ready, judge how far away it is, and move to it. All of that has to come from a camera, because the drone is too small to carry heavy sensors. This repository is the "eyes and judgement" part. It takes camera frames in and sends flight commands out.

## The four stages

### 1. Finding the fruit: object detection

An **object detector** looks at an image and draws a box around every object of a given kind. I used **YOLOv8** ("You Only Look Once"), a fast, widely used detector. It comes pre-trained on everyday objects (people, cars, cups). I **fine-tuned** it: I kept the general visual knowledge and continued training on 225 labelled orchard photos so it specialises in mangoes. This is called **transfer learning**, and it's why a few hundred images are enough.

How good is it? On 24 photos it never saw during training it scores **0.711 mAP@0.5**. That number combines two things:

- **Precision (0.82):** when it says "mango", it's right 82 % of the time.
- **Recall (0.67):** it finds 67 % of the mangoes that are actually there.

Missed fruit are mostly small or hidden behind leaves. For a harvester, missing a fruit is cheap (the drone can come back), so lower recall is acceptable.

### 2. Judging ripeness: image classification

Each detected box is cut out and passed to a **classifier**, a network that gives one label per image. I used **ResNet34**, again pre-trained and then fine-tuned, on about 3,200 mango photos. It outputs *pick* or *leave*:

- **pick** = breaking, half-ripe and ripe fruit;
- **leave** = unripe fruit, and fruit that is overripe or diseased.

**Why not let the detector do ripeness too?** The detection photos have boxes but no ripeness labels, and the ripeness photos have ripeness labels but no boxes. Two models let each learn from the data that actually exists.

**Result: 92.3 % accuracy on 467 photos it never saw.** The most important error for a harvester is picking a fruit that shouldn't be picked. That happened for 16 % of not-ripe fruit, so it's the first thing to improve.

### 3. Estimating distance: monocular depth

People judge distance with two eyes, and a drone could use two cameras the same way (**stereo**). I tried that first. It failed for practical reasons: calibration didn't work, cheap webcams aren't synchronised, and a wide two-camera rig is heavy.

Instead I used **MiDaS**, a network that predicts depth from a *single* image. It has learned cues people also use with one eye closed: size, overlap, texture, haze. The catch is that MiDaS only knows *relative* depth ("this is closer than that"), not centimetres. To get approximate centimetres I measured two reference distances with a tape (20 cm and 60 cm) and fitted a straight line between them. That's good enough for *"keep approaching / you're in range"*, but not for precise measurement, which is the main limitation of the system.

Each fruit also gets its own **tracker**, so its distance is averaged over several frames to reduce flicker, and fruit don't contaminate each other's estimates.

### 4. Deciding where to fly: guidance

The **target** is the nearest fruit judged ripe. Once chosen, the system **locks on** and doesn't switch to another fruit just because noisy depth makes that one look a centimetre closer. Then three simple rules steer the drone:

1. If the target is left or right of the image centre, **yaw** toward it.
2. If it is above or below the centre, **climb** or **descend**.
3. If it is centred but further than 25 cm, **move forward**.

Only when the fruit is both centred **and** within 25 cm does the system signal *ready to harvest*. Steering by keeping a target in the middle of the camera image is called **visual servoing**.

## The most important lesson: honest evaluation

My first write-up reported **97.9 %** ripeness accuracy. When I rebuilt the project I found that this number was measured on the **same images the model had trained on**. That's like grading students on the exact questions they practised: it tells you about memory, not understanding.

The dataset has a second trap. Many photos appear several times as slightly altered copies (flipped, brightened). If one copy lands in training and another in testing, the model can "recognise" the test photo. So I:

1. split the data by **original photo**, so all copies stay on the same side;
2. retrained, chose the best version using a separate **validation** set, and scored the **test** set exactly once;
3. as a control, also trained on a careless random split.

Results: careful split **92.3 %**, careless split **92.1 %**, original claim **97.9 %**. The copies turned out not to matter much here. Scoring on training data was what inflated the number. The real figure is lower, but it's one I can defend.

The same check found that my detection numbers had come from the validation set, not the test set, and that a model I'd called a "stem detector" had actually been trained to find branches. All of it is corrected in the README.

## Glossary

| Term | Meaning |
|---|---|
| **Fine-tuning / transfer learning** | Starting from a model trained on a big general dataset and continuing training on your small specific one. |
| **Train / validation / test split** | Train = what the model learns from. Validation = used to choose settings and the best checkpoint. Test = looked at once, at the end, to report performance. |
| **Data leakage** | Test information sneaking into training, which makes results look better than they are. |
| **Precision / recall** | Precision: of the things flagged, how many were right. Recall: of the things that exist, how many were found. |
| **mAP@0.5** | Standard detection score. A predicted box counts as correct if it overlaps the true box by at least 50 %; averaged over confidence levels. |
| **Balanced accuracy** | Average of per-class accuracy, so a large class can't hide poor performance on a small one. |
| **IoU** | Intersection over union: how much two boxes overlap (0 = not at all, 1 = identical). |
| **Monocular depth** | Estimating distance from one camera image. |
| **Visual servoing** | Steering a robot so that a target ends up where you want it in the camera image. |

## Where to look in the code

| If you want to see… | Open |
|---|---|
| the whole pipeline in ~100 lines | [`src/mango_harvest/pipeline.py`](../src/mango_harvest/pipeline.py) |
| how the leak-free split works | [`src/mango_harvest/data_split.py`](../src/mango_harvest/data_split.py) |
| the steering rules | [`src/mango_harvest/guidance.py`](../src/mango_harvest/guidance.py) |
| target locking | [`src/mango_harvest/targeting.py`](../src/mango_harvest/targeting.py) |
| depth calibration | [`src/mango_harvest/depth.py`](../src/mango_harvest/depth.py) |
| tests describing expected behaviour | [`tests/test_core.py`](../tests/test_core.py) |
