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

There's a second, simpler trick: **mangoes are all roughly the same size** (about 7.5 cm wide). A camera makes things look smaller in exact proportion to their distance, so if a mango appears 60 pixels wide, its distance follows directly from the camera's focal length. This gives real centimetres from a single box. It's wrong by however much this particular mango differs from 7.5 cm, but that error doesn't drift with the background the way MiDaS does. The pipeline records both estimates for every fruit.

Each fruit also gets its own **tracker**, so its distance is averaged over several frames to reduce flicker, and fruit don't contaminate each other's estimates.

### 4. Deciding where to fly: guidance

The **target** is the nearest fruit judged ripe. Once chosen, the system **locks on** and doesn't switch to another fruit just because noisy depth makes that one look a centimetre closer. Then three simple rules steer the drone:

1. If the target is left or right of the image centre, **yaw** toward it.
2. If it is above or below the centre, **climb** or **descend**.
3. If it is roughly centred and further than 25 cm, **move forward**.

Only when the fruit is centred **and** within 25 cm for three frames in a row does the system signal *ready to harvest*. Steering by keeping a target in the middle of the camera image is called **visual servoing**.

The first version used fixed-speed moves ("yaw right at 20°/s"). The current version uses a **PID controller**: the further off-target, the harder it corrects, and it eases off as it gets close, like a driver steering smoothly instead of jerking the wheel. It also doesn't fly forward while still turning.

### Testing the steering without crashing a drone

To compare the two controllers I wrote a small **simulator**: a virtual camera, a drone that responds with a slight delay, random wind gusts, and a mango in front of it. The "eyes" in the simulator make the same kinds of mistakes as the real detector, using error rates I **measured** on held-out photos: boxes wobble by about 6 % of their size, sizes are off by about 14 %, and about 31 % of the time a fruit is missed in a frame.

Over 500 random approaches with realistic noise, the original controller reached the fruit 67 % of the time and **flew into it 23 % of the time**. The PID controller succeeded 94 % of the time with almost no collisions. To keep this honest, the PID settings were tuned on one set of random scenarios and scored on a different set.

That simulator only *pretends* to see, using a noise model. So I built a second one that really does.

### The full test: a 3D tree with the real "eyes" in the loop

Using **MuJoCo**, a free 3D simulator, I built a mango tree with a trunk, branches, leaves and six mangoes. The mangoes are painted with photos the ripeness model has never seen, so I know which are truly ripe. Every camera frame goes through the *real* detector, ripeness classifier and controller, exactly as on a drone. The simulator also knows the exact distance to every pixel and which object each pixel belongs to, so every decision can be checked.

Two results changed the design:

1. **MiDaS distance failed badly:** a median error of 52 %, always thinking fruit were closer than they were. The drone kept declaring "ready" while still far away, and with MiDaS *neither* controller worked (12–18 % success).
2. **Fruit-size distance worked:** 8 % error. With it, the PID controller succeeded in **85 %** of approaches, and **92 %** of its harvest calls were on truly ripe fruit. The rule-based controller managed 45 %, crashing into the fruit in 30 % of runs.

So fruit-size distance is now the default. The lesson: the control problem couldn't be solved until the sensing problem was, and only a test with real perception in the loop could show that.

## The most important lesson: honest evaluation

My first write-up reported **97.9 %** ripeness accuracy. When I rebuilt the project I found that this number was measured on the **same images the model had trained on**. That's like grading students on the exact questions they practised: it tells you about memory, not understanding.

The dataset has a second trap. Many photos appear several times as slightly altered copies (flipped, brightened). If one copy lands in training and another in testing, the model can "recognise" the test photo. So I:

1. split the data by **original photo**, so all copies stay on the same side;
2. retrained, chose the best version using a separate **validation** set, and scored the **test** set exactly once;
3. as a control, also trained on a careless random split.

Results: careful split **92.3 %**, careless split **92.1 %**, original claim **97.9 %**. The copies turned out not to matter much here. Scoring on training data was what inflated the number. The real figure is lower, but it's one I can defend.

The same check found that my detection numbers had come from the validation set, not the test set, and that a model I'd called a "stem detector" had actually been trained to find branches. All of it is corrected in the README.

## A second honest finding: the drone's-eye view

The ripeness model learned from close-up, well-lit fruit photos. A drone sees small, blurry, half-hidden fruit. I cut 1,558 mangoes out of orchard photos and checked how *confident* the classifier was, which needs no labels. It was unsure (below 80 % confidence) on 31 % of them, versus 7 % of its normal test photos. Its accuracy on drone-like views is therefore probably lower than 92 %. Measuring that properly means labelling a few hundred of these crops, and the tool for that is included.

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
| **PID controller** | A feedback rule: correct in proportion to the error (P), to its build-up over time (I), and to how fast it's changing (D). |
| **Pinhole camera model** | The geometry of a simple camera: an object's size in pixels = focal length × real size ÷ distance. |
| **Domain gap** | The difference between the data a model was trained on and the data it meets in use. |

## Where to look in the code

| If you want to see… | Open |
|---|---|
| the whole pipeline in ~100 lines | [`src/mango_harvest/pipeline.py`](../src/mango_harvest/pipeline.py) |
| how the leak-free split works | [`src/mango_harvest/data_split.py`](../src/mango_harvest/data_split.py) |
| the steering rules | [`src/mango_harvest/guidance.py`](../src/mango_harvest/guidance.py) |
| target locking | [`src/mango_harvest/targeting.py`](../src/mango_harvest/targeting.py) |
| depth calibration | [`src/mango_harvest/depth.py`](../src/mango_harvest/depth.py) |
| the PID and rule-based controllers | [`src/mango_harvest/control.py`](../src/mango_harvest/control.py) |
| the fast closed-loop simulator | [`src/mango_harvest/sim.py`](../src/mango_harvest/sim.py) |
| the 3D tree scene and experiment | [`simulation/mujoco_orchard.py`](../simulation/mujoco_orchard.py), [`simulation/run_mujoco_episodes.py`](../simulation/run_mujoco_episodes.py) |
| tests describing expected behaviour | [`tests/`](../tests/) |
