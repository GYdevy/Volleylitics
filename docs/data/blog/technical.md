# Volleylitics – Technical System Writeup

*Last updated December 30, 2026.*

This writeup summarizes the system design behind **Volleylitics**, a volleyball analytics pipeline built from raw match recordings.  
The structure is kept practical: **goal → what failed → what I learned → what worked → results**.

---

## Table of Contents

- [1. Project Goal](#1-project-goal)
- [2. Pipeline Overview](#2-pipeline-overview)
- [3. Whistle Detection](#3-whistle-detection)
  - [3.1 Goal](#31-goal)
  - [3.2 Problem](#32-problem)
  - [3.3 Annotation and Label Anchoring](#33-annotation-and-label-anchoring)
  - [3.4 DSP Candidate Detection](#34-dsp-candidate-detection)
  - [3.5 Lesson Learned](#35-lesson-learned)
  - [3.6 Final Solution](#36-final-solution)
  - [3.7 Results](#37-results)
- [4. Rally Segmentation](#4-rally-segmentation)
  - [4.1 Goal](#41-goal)
  - [4.2 Problem](#42-problem)
  - [4.3 Failed Attempts](#43-failed-attempts)
  - [4.4 CNN Frame Classifier](#44-cnn-frame-classifier)
  - [4.5 Final Decision Cascade](#45-final-decision-cascade)
  - [4.6 Results](#46-results)
  - [4.7 Model-based ball activity and human review](#47-model-based-ball-activity-and-human-review)
- [5. Main Pipeline Weakness](#5-main-pipeline-weakness)
- [6. Ball Detection](#6-ball-detection)
  - [6.4 Dataset and hard-case iteration](#64-dataset-and-hard-case-iteration)
  - [6.5 Match-specific false-positive exclusions](#65-match-specific-false-positive-exclusions)
- [7. Ground Contact Detection](#7-ground-contact-detection)
  - [7.1 Problem](#71-problem)
  - [7.2 Homography Solution](#72-homography-solution)
  - [7.3 Output Example](#73-output-example)
  - [7.4 Independent ground truth and evaluation](#74-independent-ground-truth-and-evaluation)
  - [7.5 Harris trajectory-corner experiment](#75-harris-trajectory-corner-experiment)
- [8. Ball Trajectory](#8-ball-trajectory)
- [9. Site and Output](#9-site-and-output)
- [10. Future Work](#10-future-work)

---

## 1. Project Goal

The goal was to turn raw volleyball match videos into structured analytics data.

The desired output was not just “detect a ball in a frame”, but a full pipeline that could:

- detect when rallies happen,
- isolate useful rally clips,
- detect ball movement,
- estimate landing / ground-contact points,
- map those points to court coordinates,
- generate data for heatmaps, trajectories, and match inspection.

The initial motivation came from recurring gameplay problems: weak serves, inaccurate freeball reception, poor defensive positioning, and unorganized blocking. Since the matches were already recorded, the project became a way to extract useful information from footage that already existed.

---

## 2. Pipeline Overview

The first naive plan was simple:

1. Load match.
2. Detect ball.
3. Find ground contact.
4. Report result.

The problem was compute cost. Running ball detection on a 25-second rally took about **3 minutes**. A full match is at least one hour, so running ball detection on the entire match would take roughly **7+ hours**.

That forced a pipeline change: instead of detecting the ball everywhere, first detect useful time windows.

<section id="volleylitics-pipeline" aria-label="Interactive Volleylitics processing pipeline">
  <div class="vp-viewport">
    <div class="vp-network">
      <svg class="vp-connectors" viewBox="0 0 1160 340" aria-hidden="true">
        <defs>
          <marker id="vp-arrowhead" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0 L6,3 L0,6 Z"></path>
          </marker>
        </defs>
        <path d="M85 170 H125"></path>
        <path d="M125 170 V80 H155" marker-end="url(#vp-arrowhead)"></path>
        <path d="M125 170 V260 H155" marker-end="url(#vp-arrowhead)"></path>
        <path d="M205 80 H255" marker-end="url(#vp-arrowhead)"></path>
        <path d="M305 80 H355" marker-end="url(#vp-arrowhead)"></path>
        <path d="M405 80 H455" marker-end="url(#vp-arrowhead)"></path>
        <path d="M205 260 H255" marker-end="url(#vp-arrowhead)"></path>
        <path d="M305 260 H355" marker-end="url(#vp-arrowhead)"></path>
        <path d="M405 260 H455" marker-end="url(#vp-arrowhead)"></path>
        <path d="M505 80 H540 V170"></path>
        <path d="M505 260 H540 V170"></path>
        <path d="M540 170 H575" marker-end="url(#vp-arrowhead)"></path>
        <path d="M625 170 H675" marker-end="url(#vp-arrowhead)"></path>
        <path d="M725 170 H775" marker-end="url(#vp-arrowhead)"></path>
        <path d="M825 170 H875" marker-end="url(#vp-arrowhead)"></path>
        <path d="M925 170 H975" marker-end="url(#vp-arrowhead)"></path>
        <path d="M1025 170 H1075" marker-end="url(#vp-arrowhead)"></path>
        <circle class="vp-junction" cx="125" cy="170" r="3"></circle>
        <circle class="vp-junction" cx="540" cy="170" r="3"></circle>
      </svg>
      <div class="vp-lane-name vp-audio-name"><span>01</span> Audio analysis</div>
      <div class="vp-lane-name vp-video-name"><span>02</span> Visual analysis</div>
      <button class="vp-step vp-p-source is-active" type="button" data-title="Raw Match Video" data-description="The synchronized match recording that supplies both the audio signal and the video frames.">
        <span class="vp-icon"><i data-lucide="video" aria-hidden="true"></i></span>
        <span class="vp-stage-number">INPUT</span><span class="vp-label">Raw Match Video</span>
      </button>
      <button class="vp-step vp-p-audio" type="button" data-title="Audio Track" data-description="Extracts the synchronized audio waveform from the original recording.">
        <span class="vp-icon"><i data-lucide="audio-lines" aria-hidden="true"></i></span><span class="vp-label">Audio Track</span>
      </button>
      <button class="vp-step vp-p-stft" type="button" data-title="STFT + DSP Features" data-description="Transforms the signal into frequency-domain features focused on whistle-like energy.">
        <span class="vp-icon"><i data-lucide="chart-no-axes-column-increasing" aria-hidden="true"></i></span><span class="vp-label">STFT + DSP<br>Features</span>
      </button>
      <button class="vp-step vp-p-candidates" type="button" data-title="Whistle Candidates" data-description="A high-recall DSP stage proposes short regions that may contain a whistle.">
        <span class="vp-icon"><i data-lucide="bell-ring" aria-hidden="true"></i></span><span class="vp-label">Whistle<br>Candidates</span>
      </button>
      <button class="vp-step vp-p-whistle-cnn" type="button" data-title="Whistle CNN Classifier" data-description="The CNN rejects false candidates and keeps genuine whistle events.">
        <span class="vp-icon"><i data-lucide="cpu" aria-hidden="true"></i></span><span class="vp-label">Whistle CNN<br>Classifier</span>
      </button>
      <button class="vp-step vp-p-frames" type="button" data-title="Video Frames" data-description="Samples the visual stream for frame-level and temporal rally analysis.">
        <span class="vp-icon"><i data-lucide="images" aria-hidden="true"></i></span><span class="vp-label">Video Frames</span>
      </button>
      <button class="vp-step vp-p-frame-cnn" type="button" data-title="Rally Frame Classifier" data-description="Estimates whether the current visual context belongs to active play.">
        <span class="vp-icon"><i data-lucide="scan-search" aria-hidden="true"></i></span><span class="vp-label">Rally Frame<br>Classifier</span>
      </button>
      <button class="vp-step vp-p-probabilities" type="button" data-title="In-play Probabilities" data-description="Produces a continuous probability trace over the duration of the match.">
        <span class="vp-icon"><i data-lucide="activity" aria-hidden="true"></i></span><span class="vp-label">In-play<br>Probabilities</span>
      </button>
      <button class="vp-step vp-p-cascade" type="button" data-title="Rally Decision Cascade" data-description="Applies thresholds, minimum duration, gap merging, and edge rules to stabilize intervals.">
        <span class="vp-icon"><i data-lucide="list-checks" aria-hidden="true"></i></span><span class="vp-label">Rally Decision<br>Cascade</span>
      </button>
      <button class="vp-step vp-p-rallies" type="button" data-title="Rally Intervals" data-description="Combines the audio and visual evidence into the final rally time windows.">
        <span class="vp-icon"><i data-lucide="timer" aria-hidden="true"></i></span><span class="vp-stage-number">03</span><span class="vp-label">Rally Intervals</span>
      </button>
      <button class="vp-step vp-p-yolo" type="button" data-title="Ball Detection (YOLO26m)" data-description="Uses low-rate ball activity during segmentation and higher-cadence detection in relevant rally clips.">
        <span class="vp-icon"><i data-lucide="focus" aria-hidden="true"></i></span><span class="vp-stage-number">04</span><span class="vp-label">Ball Detection<br><small>(YOLO26m)</small></span>
      </button>
      <button class="vp-step vp-p-track" type="button" data-title="Ball Position Track" data-description="Links detections through time and forms a continuous ball trajectory.">
        <span class="vp-icon"><i data-lucide="route" aria-hidden="true"></i></span><span class="vp-stage-number">05</span><span class="vp-label">Ball Position<br>Track</span>
      </button>
      <button class="vp-step vp-p-contact" type="button" data-title="Ground Contact Estimation + Homography" data-description="Estimates the landing moment and projects the image location onto the court plane.">
        <span class="vp-icon"><i data-lucide="map-pin" aria-hidden="true"></i></span><span class="vp-stage-number">06</span><span class="vp-label">Ground Contact<br>+ Homography</span>
      </button>
      <button class="vp-step vp-p-json" type="button" data-title="Court Coordinates + Trajectory JSON" data-description="Converts the track into court-space coordinates and exports structured trajectory data.">
        <span class="vp-icon"><i data-lucide="braces" aria-hidden="true"></i></span><span class="vp-stage-number">07</span><span class="vp-label">Court Coordinates<br>+ Trajectory JSON</span>
      </button>
      <button class="vp-step vp-p-output" type="button" data-title="Website / Heatmaps" data-description="Turns the processed rallies and court positions into interactive match visualizations.">
        <span class="vp-icon"><i data-lucide="chart-no-axes-combined" aria-hidden="true"></i></span><span class="vp-stage-number">OUTPUT</span><span class="vp-label">Website<br>/ Heatmaps</span>
      </button>
    </div>
  </div>
  <div class="vp-detail" aria-live="polite">
    <strong>Raw Match Video</strong>
    <span>The synchronized match recording that supplies both the audio signal and the video frames.</span>
  </div>
</section>

This changed the project from “detect the ball in a whole match” to a staged system:

1. detect whistles,
2. segment rallies,
3. run ball detection only on relevant clips,
4. map important events to the court.

---

## 3. Whistle Detection

### 3.1 Goal

The first major need was reliable whistle detection.

A whistle gives useful temporal structure because points usually end with a referee whistle. If I can detect whistles, I can avoid processing the entire match and focus around likely rally endings.

---

### 3.2 Problem

Whistle detection looked easy at first because whistles are strong audio events. In practice, it was much harder because other sounds overlap with the same frequency band.

The main false positive was shoe squeaks.

Raw whistle example:

<audio controls src="../data/blog/images/match15_179.wav"></audio>

Band-filtered whistle:

<audio controls src="../data/blog/images/input_3700_4300.wav"></audio>

Shoe squeak:

<audio controls src="../data/blog/images/Shoe_squeak.wav"></audio>

Band-filtered shoe squeak:

<audio controls src="../data/blog/images/shoe_squeak_band.wav"></audio>

The bandpass filter did not solve the problem because shoe squeaks can live in the same 3700–4300 Hz range.

Shoe squeak spectrogram:

![Shoe Squeak Spectrogram](../data/blog/images/squeak.png)

Whistle spectrogram:

![Whistle Spectrogram](../data/blog/images/whistle.png)

The issue was not just “find high energy in whistle frequencies”. The detector had to separate very similar acoustic events.

---

### 3.3 Annotation and Label Anchoring

I manually annotated 4,387 whistle events across 13 matches. These consist of 1,924 serve whistles, 1,922 rally-ending whistles and 541 other whistles in the original labels. A whistle annotation looked like this:

```json
{
  "match_id": "match1",
  "whistle_id": 1,
  "time": 396.473,
  "type": "other",
  "t_raw": 396.473,
  "global_id": 1,
  "t_anchor": 396.303
}
```

The raw timestamp came from the manual key press during annotation. That was not accurate enough, because human clicking introduces anticipation and attention error.

So I added acoustic anchoring around each manual click:

```python
# around each manual whistle click:
# search ±0.60s in the 3700–4300 Hz whistle band

if energy crosses 0.25 and flux is above 0.35:
    if the rise holds for 3 of the next 5 frames:
        anchor = onset
elif peak_energy >= 0.20:
    anchor = local_peak
else:
    anchor = raw_click
```

This made the labels more consistent by moving the manual click toward an acoustic onset or peak.

A major mistake here was that some matches were downloaded from YouTube instead of using raw recordings. That introduced compression artifacts and reduced dataset quality.

---

### 3.4 DSP Candidate Detection

The first detector was based on STFT features.

```python
# Convert audio into overlapping short-time spectral frames
S = stft(audio, sr=22050, n_fft=2048, hop=128)
mag = abs(S)

# Keep only the whistle frequency region
band = mag[(freqs >= 3700) & (freqs <= 4300)]

# Represent each frame by whistle-band properties
band_energy = mean(band, axis=0)
band_peak = max(band, axis=0)
band_mean = mean(band, axis=0) + 1e-8
sharpness = band_peak / band_mean
flatness = spectral_flatness(mag)

# Compare frames using a whistle-likeness score
score = band_energy + sharpness - 1.2 * flatness
```

This was useful for candidate generation, but it was not reliable enough as a final detector.

It was too sensitive to shoe squeaks and other whistle-like sounds.

---

### 3.5 Lesson Learned

The most important lesson was that a classifier trained on perfectly centered whistle snippets does not necessarily work in the real pipeline.

At first, I trained a small CNN on centered positive and negative examples. Validation looked very good, but the full detector performed badly.

The reason was distribution mismatch:

- training samples were clean and centered,
- candidate detector outputs were noisy and not always centered.

So the real lesson was:

> The candidate detector defines the real input distribution.  
> Training data has to be generated the same way inference data is generated.

---

### 3.6 Final Solution

The final whistle detector became a multi-stage system:

1. compute STFT features,
2. score frames using DSP features,
3. group high-scoring regions into candidates,
4. refine candidate timing,
5. filter candidates with rule-based statistics,
6. classify 1-second log-mel snippets with a CNN,
7. apply temporal NMS to remove duplicates.

The learned classifier used a custom PyTorch ResNet18-style model with a 6-channel spectrogram representation:

- full-band log-mel,
- full-band delta,
- full-band delta-delta,
- whistle-band log-mel,
- whistle-band delta,
- whistle-band delta-delta.

In other words, whistle detection was not one model call. It was a sequence of signal processing, candidate generation, learned classification, and temporal cleanup.

---

### 3.7 Results

Final whistle detection results:

- **Precision:** 98.35%
- **Recall:** 99.05%

This was good enough to move on to rally segmentation.

---


---

## 4. Rally Segmentation

### 4.1 Goal

The next goal was to segment the match into actual rallies.

Whistles alone were not enough because volleyball has several whistle types:

- serve whistle,
- point-ending whistle,
- substitution whistle,
- timeout whistle,
- set / match administrative whistles.

The useful interval is not “any whistle minus 2 seconds”. The system needs to decide which whistle intervals contain real gameplay.

---

### 4.2 Problem

Volleyball rallies are discrete events, but they are not visually uniform.

A rally can be:

- a long chaotic exchange,
- a calm serve reception,
- a short missed serve,
- an ace,
- a noisy scene with players moving between points.

This makes simple motion or audio rules unreliable.

---

### 4.3 Failed Attempts

The first idea was motion difference between frames.

That worked in chaotic parts of a rally, but failed at the beginning of points because players are often standing still while waiting for the serve.

The second idea was audio response after a point, since players or spectators often react when the rally ends.

That was also unreliable:

- quiet games have weak reaction audio,
- loud games have constant crowd noise,
- crowd audio does not reliably indicate gameplay state.

---

### 4.4 CNN Frame Classifier

The working approach was a frame-level ResNet18 CNN classifier.

The model predicts whether a sampled frame is “in play” or “not in play”.

In-play example:

![In play frame](../data/blog/images/inplay.png)

Not-in-play example:

![Not in play frame](../data/blog/images/notinplay.png)

The frame classifier reached around **92% F1** in the historical evaluation, which was useful because a rally contains many frames. Even if single-frame classification is imperfect, the timeline can be smoothed and aggregated.

To reduce compute, frames were sampled every 8 frames instead of processing the full 60 FPS stream.

---

### 4.5 Final Decision Cascade

The CNN frame timeline worked well, but short rallies were still often missed.

To fix that, I combined the CNN timeline with a visual motion cue called `yellow_score`.

The `yellow_score` is a simple proxy for ball movement, based on how much yellow motion appears in the upper part of the image.

The final decision cascade looked like this:

```python
inplay_ratio = rally_cnn_vote(interval)
yellow_score = visual_motion_vote(interval)
score = inplay_ratio + 0.02 * yellow_score

if inplay_ratio > 0.35:
    rally = True
elif yellow_score > 12:
    rally = True
elif yellow_score > 10 and duration < 6:
    rally = True
elif inplay_ratio > 0.25 and yellow_score > 4:
    rally = True
elif inplay_ratio > 0.20 and yellow_score > 5:
    rally = True
elif inplay_ratio > 0.15 and yellow_score > 2:
    rally = True
elif 0.1 < score < 0.3:
    send_to_HITL()
else:
    reject()
```

Ambiguous intervals were sent to human-in-the-loop review. In practice, this meant around 30 short clips per match, with each one taking roughly 2–3 seconds to review.

One limitation is that `yellow_score` depends on the ball color. If the league switches to a non-yellow ball, this feature becomes weaker. A better future version would use the ball detector itself instead of color heuristics.

---

### 4.6 Results

<details>
<summary>Rally detection evaluation</summary>

```text
======== Rally Detection Evaluation ========
GT rallies: 116

===================================
MODEL: RAW
===================================
Detected rallies: 113
TP: 105 | FP: 8 | FN: 11
Precision: 0.929
Recall: 0.905
Mean start error: 0.052
Mean end error: 0.059

---- FALSE POSITIVES ----
FP: 00:10:57 → 00:11:04 (dur 6.12s)
FP: 00:11:04 → 00:11:26 (dur 21.98s)
FP: 00:21:15 → 00:21:25 (dur 10.28s)
FP: 00:21:25 → 00:21:29 (dur 4.03s)
FP: 00:33:54 → 00:33:58 (dur 4.16s)
FP: 00:37:21 → 00:37:31 (dur 10.77s)
FP: 00:42:21 → 00:42:27 (dur 5.46s)
FP: 00:42:27 → 00:42:29 (dur 2.68s)

---- FALSE NEGATIVES ----
FN: 00:10:57 → 00:11:25 (dur 28.84s)
FN: 00:11:44 → 00:11:53 (dur 8.34s)
FN: 00:14:23 → 00:14:32 (dur 8.66s)
FN: 00:21:15 → 00:21:29 (dur 14.24s)
FN: 00:28:01 → 00:28:11 (dur 10.1s)
FN: 00:37:19 → 00:37:31 (dur 12.65s)
FN: 00:42:21 → 00:42:29 (dur 8.04s)
FN: 00:43:44 → 00:43:50 (dur 6.15s)
FN: 01:05:26 → 01:05:34 (dur 8.13s)
FN: 01:05:48 → 01:05:58 (dur 9.91s)
FN: 01:07:45 → 01:07:51 (dur 5.96s)

===================================
MODEL: WITH_HITL
===================================
Detected rallies: 115
TP: 113 | FP: 2 | FN: 3
Precision: 0.983
Recall: 0.974
Mean start error: 0.059
Mean end error: 0.058

---- FALSE POSITIVES ----
FP: 00:33:54 → 00:33:58 (dur 4.16s)
FP: 00:37:21 → 00:37:31 (dur 10.77s)

---- FALSE NEGATIVES ----
FN: 00:14:23 → 00:14:32 (dur 8.66s)
FN: 00:37:19 → 00:37:31 (dur 12.65s)
FN: 01:05:26 → 01:05:34 (dur 8.13s)
```

</details>

With HITL:

- **Precision:** 0.983
- **Recall:** 0.974

Some “false positives” were practically acceptable because they referred to the same rally but started slightly later. Since the ground-contact use case only needs the rally ending, small start-time errors are usually not critical.

---

### 4.7 Model-based ball activity and human review

The color cue was replaced by above-net ball confidence from YOLO, using the calibrated net-height boundary. The whistle and frame-CNN evidence remain part of the decision cascade. The pipeline now includes an ambiguity review followed by a set-scoped editable timeline. Rally approvals, deletions, boundary changes, splits and additions feed the revised interval list used for clipping and analytics. Video playback includes audio and volume controls.

Away-venue domain shift is an open investigation. The plan is to compare independently reviewed home and away games, reporting classifier errors separately from upstream whistle and downstream ball-model errors.

---

## 5. Main Pipeline Weakness

The biggest weakness is error propagation.

If whistle detection produces a false whistle near the end of a real rally, the rally can get cut too early. Then a short-rally filter may discard the ending segment, which is exactly the part needed for ground-contact detection.

I tested this failure mode on a real rally from the November 19 recording (rally 143). The recording and model outputs are real. In a controlled failure test, I introduced an additional false-whistle detection boundary shortly before the manually annotated floor contact.

![False whistle detection interrupts a real rally before a labeled floor impact](../data/blog/images/false-whistle-real-rally.png)

The CNN samples the video at 5 Hz. Its probabilities are smoothed, then converted to active/inactive states using hysteresis (enter above 0.65, exit below 0.40). Short runs are removed. The decision cascade accepts an interval through the CNN if more than 35% of its samples are classified as active.

| Interval | Duration | Active samples | In-play ratio | CNN decision |
|---|---:|---:|---:|---|
| Complete rally | 9.34 s | 29/47 | 61.7% | Accept |
| Before false whistle | 8.80 s | 26/44 | 59.1% | Accept |
| After false whistle | 0.54 s | 0/3 | 0.0% | Reject |

The interesting part is what happens after the false whistle. The ball is still in play, and the manually labeled floor impact occurs another 0.32 seconds later (approximately 19 frames at 60 FPS). But the remaining interval is only 0.54 seconds long, so it contains three classifier samples.

Their smoothed probabilities are 0.640, 0.596 and 0.541. When the interval is evaluated on its own, hysteresis starts in the inactive state. None of these values exceeds the 0.65 entry threshold. The resulting in-play ratio is zero, even though the same samples remain active when the complete rally is evaluated without interruption.

I also ran the original ball model for this recording (YOLO26m-960) over those three samples. There were no detections above the calibrated net-height boundary, so the ball-support rules cannot recover the interval either. The false whistle consequently causes the automatic pipeline to accept the first interval and reject the part containing the actual impact.

This is a concrete example of how early-stage timing errors can propagate through the rest of the pipeline. The ball detector and homography stage cannot estimate a floor impact if that part of the video was removed. The manual timeline editor can repair the rally, while improving the automatic handling of short continuation intervals remains an important area of investigation.

---

## 6. Ball Detection

### Goal

Detect the volleyball inside rally clips.

The segmentation stages make high-cadence ball tracking much cheaper by limiting it to relevant clips. The newer rally classifier also uses a lower-rate ball-detection scan as an additional activity signal.

---

### Solution

I initially used my own labeling tool and later moved to Roboflow for dataset management. The older labeling archives contain 3,168 distinct match-frame identifiers after deduplication of exported and augmented copies. I subsequently collected another 943 labeled images in the landing lab, giving approximately **4,100 personally annotated ball-detection frames** across the two collections.

The initial model was YOLOv11n. The current model used for the match33 landing rerun is **YOLO26m**, with 960-pixel inference (`yolo26m_new.pt`). A separate YOLO26m checkpoint was fine-tuned on a hard-case dataset (`yolo26m_hard_finetune_v1_best.pt`).

---

### Results

The newer checkpoint was compared against the earlier YOLO26m-960 model using 63 annotated ball images from the held-out November 19 match. The models used the same evaluation images and 960-pixel inference settings.

| Metric | Earlier YOLO26m-960 | Retrained YOLO26m |
|---|---:|---:|
| Precision | 41.8% | 99.9% |
| Recall | 25.4% | 87.3% |
| mAP@50 | 22.8% | 88.8% |
| mAP@50–95 | 7.7% | 59.7% |

These results describe the difficult, match-specific evaluation subset. The earlier model also achieved 97.6% mAP@50, 74.9% mAP@50–95, 99.4% precision and 93.2% recall in a separate archived benchmark. The difference between that benchmark and the hard-case evaluation illustrates why it is important to measure performance on the actual footage and difficult impact frames used by the pipeline.

![Examples from the held-out match comparing the previous and retrained YOLO26m models against manually drawn ground-truth boxes](../data/blog/images/ball-model-comparison.jpg)

Motion blur, partial occlusion and stationary false-positive objects remain important limitations. The ball is especially difficult to detect at the instant of floor contact, where its shape may be deformed or its appearance may be blurred.

---

### 6.4 Dataset and hard-case iteration

Later training incorporated a larger mixed-source dataset, combining publicly sourced footage with my own annotated match frames and hard cases. The geometric preprocessing investigation focuses on preserving the full field of view and aspect ratio while retaining small-object detail. The changed ball color, motion blur, deformation and partial occlusions are important failure conditions.

The current landing-lab export includes 943 labeled images: 659 train, 166 validation, 118 test. Of these, 59 are explicit no-ball hard negatives. Matches are separated across splits. The 943 images include 400 exact-impact boxes, 484 additional ball frames and 59 no-ball frames. A trajectory miner surfaces jumps and gaps for targeted label collection. Model overlays are revealed only after the initial landing annotation is saved.

Fine-tuning results on the same hard-case validation (141 images) and locked-test (116 images) splits used in that training iteration:

| Split | Model | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|
| Validation | Retrained YOLO26m | 99.1% | 81.2% | 89.4% | 52.4% |
| Validation | Hard-case fine-tuned YOLO26m | 95.0% | 84.8% | 91.6% | 53.6% |
| Test | Retrained YOLO26m | 98.7% | 75.0% | 82.2% | 49.6% |
| Test | Hard-case fine-tuned YOLO26m | 98.7% | 72.7% | 81.5% | 49.2% |

The hard-case run shows a validation improvement but a small reduction in held-out image recall. Trajectory and event-level evaluation is therefore also necessary.

### 6.5 Match-specific false-positive exclusions

![Stationary false detections in match33](../data/blog/images/ceiling-failure.jpg)

In match33, the old ball model repeatedly selected stationary ceiling objects. The calibration tool now supports per-match exclusion rectangles. The heatmap stage filters candidate centers within those rectangles before selecting the highest-confidence detection. Switching to the newer model and applying two exclusions increased accepted landing estimates from 2 to 53 of 138 rallies. These counts measure output coverage; ground truth is needed to determine accuracy.

---

## 7. Ground Contact Detection

### 7.1 Problem

Ground contact is difficult because a single static camera cannot directly recover depth.

While the ball is airborne, its 2D image location does not uniquely determine its 3D court location. Also, actual ground contact can last only 1–2 frames.

So the goal was not full 3D reconstruction. The goal was to find a useful approximation of where the ball landed.

---

### 7.2 Homography Solution

The usable assumption is:

> When the ball contacts the ground, it is close enough to the court plane to project it using homography.

The court half is 9×9 meters. I manually selected the four corners of the near half and mapped them to real court coordinates.

![Court Coordinates](../data/blog/images/court.png)

```python
# The 4 corners
img_pts = np.array([
    [1, 1040],
    [1919, 1034],
    [1426, 779],
    [516, 780]
], dtype=np.float32)

# net line coords
net_line = np.array([
    [471, 530],
    [1441, 530]
], dtype=np.float32)

court_pts = np.array([
    [0, 0],
    [9, 0],
    [9, 9],
    [0, 9]
], dtype=np.float32)

H, _ = cv2.findHomography(img_pts, court_pts)
```

The landing frame is estimated by taking the largest image-space Y-coordinate from the recent ball positions:

```python
pt = np.array([[[985, 575]]], dtype=np.float32)
mapped = cv2.perspectiveTransform(pt, H)
```

This is a heuristic, but it fits the camera setup: in the near side view, larger image-space Y generally means closer to the ground / camera.

---

### 7.3 Output Example

Input frame:

![Match Frame](../data/blog/images/raw.png)

Projected output:

![Transformed Frame](../data/blog/images/image.png)

Example saved result:

<details>
<summary>Example rally output JSON</summary>

```json
[
  {
    "clip_name": "rally_006.mp4",
    "rally_id": 6,
    "start": 470.8136054421769,
    "end": 492.3675283446712,
    "set_id": 1,
    "positions": [
      [1240, 725, 374],
      [1241, 723, 384],
      [1242, 722, 396],
      [1292, 270, 796],
      [1293, 257, 800],
      [1294, 245, 788]
    ],
    "attack_point": [1.3600405679513186, 9.0],
    "landing_point": [-0.2877609431743622, 3.585444211959839],
    "debug_output_path": "/workspace/heatmaps/match14/debug_clips/rally_006_debug.mp4",
    "set": 1
  }
]
```

</details>

---

### 7.4 Independent ground truth and evaluation

The landing lab uses pre-existing rally clips to annotate the exact frame of visible ball-floor compression, with a tight XYXY box and visibility/uncertainty metadata. The annotation is saved before the baseline prediction is revealed. The box center, bottom-center, dimensions and aspect ratio are derived programmatically. The bottom-center approximates the physical contact point.

Current coverage is 1,373 reviewed rallies, including 400 labeled impact frames. Timing is evaluated at ±2 and ±5 frames (approximately 33 ms and 83 ms at 60 FPS). Report event precision/recall/F1, signed and absolute timing error, pixel error, court-space localization error in centimeters, and exact-impact bounding-box recall/IoU separately. The detector need not observe the ball at exact contact if surrounding trajectory evidence is adequate.

### 7.5 Harris trajectory-corner experiment

Rasterize observed image-space ball centers, bridge bounded gaps, calculate a Harris response, and map candidate corners back to the trajectory frame index. A selected corner is an impact candidate. The best prior single-scale configuration used thickness 5, block size 31, kernel size 3 and k=0.04. Experiments compared linear, cubic-spline, PCHIP and local quadratic interpolation between observations with maximum gaps from 5 to 30 frames, retaining an 80 px/frame teleport safeguard. The 43-failure interpolation experiment recovered two events within ±2 after local quadratic interpolation (30-frame gap), compared with one using the previous best configuration; no completely missed event was recovered in that run. This was an exploratory failure-only comparison.

![Harris response on rally 79](../data/blog/images/harris-rally79-response.png)

![Observed and interpolated track example](../data/blog/images/harris-interpolation.png)

A selected example from October 22, rally 83, reduced the original prediction's 51-frame error to zero. The projected point still differed by approximately 0.62 m from the annotated court location.

![Ground-truth and original prediction frames](../data/blog/images/harris-recovery-comparison.jpg)

On a separate full-match locked-test comparison (198 rallies, 56 positive landings, fresh detections), the results were:

| Detector weights | Method | TP ±2 | FP ±2 | F1 ±2 | TP ±5 | Paired MAE (frames) | Paired n |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26m base | Max-Y | 25 | 30 | 0.450 | 25 | 16.30 | 37 |
| YOLO26m base | Harris | 39 | 120 | 0.363 | 42 | 8.38 | 53 |
| Hard fine-tuned | Max-Y | 27 | 25 | 0.500 | 27 | 13.08 | 37 |
| Hard fine-tuned | Harris | 34 | 127 | 0.313 | 35 | 12.25 | 55 |

The paired MAEs use different sample counts. Harris recovered more timed events but produced many false landing predictions. An inspected false positive corresponded to a real player-ball contact followed by the ball leaving the image; this suggests a possible separate contact-spotting application. Future filtering will test lower-court geometry and trajectory consistency without using ground truth during candidate generation or ranking.

![Court-space projection of rally 148, an independent example](../data/blog/images/harris-court.png)

---

## 8. Ball Trajectory

### Goal

Estimate the direction of the attack, not just the landing point.

---

### Problem

The difficult part is deciding where the attack trajectory begins. With one camera, exact 3D trajectory reconstruction is not available.

---

### Solution

Use the net line as a proxy for the ball crossing moment.

```python
# net line coords
net_line = np.array([
    [471, 530],
    [1441, 530]
], dtype=np.float32)
```

Since the ball must cross the net before landing, the estimated net-crossing point can be connected to the ground-contact point.

![Ball trajectory and net crossing point](../data/blog/images/track.png)

This does not produce a perfect physical trajectory, but it gives a useful top-down approximation of attack direction.

---

## 9. Site and Output

The final outputs are saved as JSON and passed to the frontend.

The site is used to inspect:

- matches,
- rally clips,
- heatmaps,
- landing points,
- trajectories.

The frontend itself is mostly generated / assisted, but it provides a useful interface for reviewing results.

---

The local match-processing workflow includes model selection, calibrated court/net boundaries, set ranges and the review stages. The website publishes match JSON and heatmaps through an Add Match form and supports club-team filtering. Site data is validated before deployment.

---

## 10. Future Work

The current system is infrastructure for a larger analytics project.

At the current annotation snapshot, the project contains approximately 9,150 saved annotations across the following collections:

| Annotation collection | Count |
|---|---:|
| Original ball-detection frames (deduplicated by filename) | 3,168 |
| Landing lab images | 943 |
| Whistle events | 4,387 |
| Player action events | 582 |
| Jersey labels | 71 |

These are annotation counts across different tasks. The 400 exact-impact labels are already included in the landing-lab image count. The 1,373 manually reviewed rallies provide the wider context for evaluating ground-contact detection.

Possible next steps:

- add a camera on the opposite side of the court,
- add an orthogonal camera for depth,
- evaluate action-first and visual-only game-state classification against the current model-based ball activity cascade,
- add pose and action detection,
- extract serve statistics,
- generate top-down tactical views,
- build a full match statistics generator.

The main challenge is that each additional feature increases compute cost and complexity, so the pipeline needs to remain staged and efficient.
