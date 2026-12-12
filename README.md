# Experiment 6 · Field notes

Can a picture influence an explorer's next move without a conversation about the picture? The default session starts two explorers. Use --light to begin with one. This is a local research sandbox. Each explorer has separate state and shares a single frozen model with the other.

## First memory results · 12 December 2026

[What makes a frame personal?](results/frame.md) compares history, action preferences and the limits of the field analogy.

After six exposures to the same new picture, Qwen’s immediate response still favored its own earlier photograph. **Aligned feedback beat all three shuffled controls on 10 of 10 scenes.** The two copies favored different actions in only one aligned scene.

[Read the analysis, including the live run and limitations](results/2026-12-12.md) · [Inspect all 50 final measurements](results/round6.csv)

## One-click test

On Windows you can double-click **start.bat** after installation. Open [Field notes](http://127.0.0.1:7863) and click **Run memory test**. There is no need to wait for the explorers to build histories. When Finished appears click **Copy report for AI** and then **Return to live**. If the time limit pauses the worker, press Resume. Allow several minutes. Stopping a test keeps its partial results.

The test uses up to ten distinct photos in filename order, with at least three unique RGB inputs required. Each shared photo is preceded by different starting photos for A and B, the next two in cyclic order. Each starting state is its image-only delta. The five conditions restart from these states with the same six exposures to the common photo. Qwen uses image gain 0.06, real link and either zero frame gain, aligned 0.02 or coordinate-shuffled 0.02 with seeds 5142, 5143 and 5144. The shuffled map is shared by the two copies. The app caches photo signals and evaluates the four-option ballot on exposure six only. No live actions, text histories or painting enter this comparison.

The earlier photo trace is the mean cosine advantage of the explorer's own starting delta over the opposite starting delta, measured in the current response. A positive value means the original image direction is still detectable. The slow average carries history mechanically. A scene counts as a win when the aligned immediate trace exceeds both zero gain and the mean of three shuffles. Scenes with invalid comparisons, nearly identical starting vectors or mismatched visual deltas are excluded. This within-run comparison reuses photos and does not establish semantic recall or statistical significance. The full report is in world6/last_test.json. The clipboard includes final exposures only for this test.

## Ask for a painting

With the default settings type **try painting a picture** into either Ask box. A simple English pattern registers the request. The next eligible decision offers paint, later or decline. After three postponements it expires. A spoken reply does not authorize painting. Requests can wait for cooldown or budget. An accepted vote may search up to 48 moves for canvas space. Stop task cancels a search. A successful painting stores an impression when available and briefly holds the view. Visit last painting steers toward the latest canvas for up to 100 moves, subject to collisions. Clear memory forgets the destination. Repeated speech delays the next unsolicited speech vote by 30, 60, 120 or 240 seconds, or the configured speech interval if longer.

## Run on Windows

Stop Experiment5 first to free GPU memory. Use the Python environment that already runs CUDA PyTorch. From the parent of your Experiment5 folder run

```powershell
git clone https://github.com/anttiluode/Experiment6.git
cd Experiment6
python3.13 -m pip install -r requirements.txt
python3.13 live.py
```

The standard launch enables both explorers, talk mode, Qwen action selection, real image link, image gain 0.06, frame gain 0.02, clock, peer and user messages, 20-second decisions and speech intervals, and autonomous frame painting. Image labels stay out of chat. The shared session cap is three paintings with 300 seconds between successes. For one explorer without Qwen or painting, run `python3.13 live.py --light`.

Open [localhost on port 7863](http://127.0.0.1:7863). Provide at least four JPG, PNG or WebP files in photos/ or use `--photos PATH`. If photos/ is missing the app tries ../Experiment5/photos then ../Experiment4/photos. Generated pictures and logs go into world6/. Use `--world trial2` for a new world. The server listens on loopback only.

The first use of each model may download weights from Hugging Face. Eye mode loads facebook/deit-small-patch16-224. Silent and talk add Qwen/Qwen3-1.7B and Aluode/LilBuddyLenses. Painting adds stabilityai/sdxl-turbo using the same checkpoint names as Experiment4. Allow substantial disk and system RAM for offload. Memory use and throughput on a 12 GB card are unverified.

## Valley and observation controls

**Valley** is the default CPU-rendered environment. The trees, paths, river and skyline are decorative. Only photographs, paintings and active explorers affect collisions. The scenery reaches DeiT and can bias every downstream readout. Select **plain** for the original background. Switching worlds resets visual vectors and preserves conversations, poses and artwork.

- **Hold** freezes one body while sampling continues. **Release** restores movement. Hold still permits paint and messages according to the other controls.
- **Home** relocates one explorer to a safe spot near the gallery on its next active turn. It clears the trail and requests a fresh measurement, preserving memory. Use Clear memory separately for a clean comparison.
- **Return radius** defaults to 12 units from the origin. Past the dashed circle the controller steers inward until back inside. This is a navigation aid, not a trained behavior or guaranteed path through obstacles. Set zero for unrestricted travel.
- Compare the large live view with the small snapshot beside the Qwen readout. The snapshot shows the input to the last measurement. The slow frame still includes earlier samples.

## Controls

| Loop | Work performed |
|---|---|
| eye | Seven candidate views scored by visual fatigue, with no Qwen calls or painting |
| silent | Adds periodic image-vector measurements in Qwen on a fixed text carrier. No decoding, language votes or chat history |
| talk | Same visual measurements plus on-demand Ask and optional proactive messages |

Enable B alternates A and B on one worker. B leaves the scene when disabled and keeps its position unless blocked on return. The dashboard shows each last observation before the displayed next move. The two snapshots are asynchronous. The map and distance are for the viewer. Changing the loop, bridge or gains resets visual vectors and retains both conversation notebooks. Clear memory resets one explorer in place.

In talk mode the local clock is opt-in. Ask bypasses the proactive vote. Message me permits messages on the page only. Talk to peer enables the local text channel within eight units. There is no map, file access or external messaging tool available to the model. With the executive off, a proactive vote compares single-letter send and quiet probabilities. Sending requires at least 0.5 probability and 0.10 lift over that explorer's running baseline. The first vote calibrates it. When both destinations are available the program samples the recipient. Text can still be invented. Speech never feeds the visual measurement or the painter as a prompt.

## Qwen action selection

Use **talk → Qwen chooses**. This optional executive replaces the ordinary proactive speech ballot. Set **Decision · sec** for each explorer (30 by default, minimum 10). **Speech · sec** sets the independent minimum interval for unsolicited speech (90 by default, minimum 10). Ask, meeting greetings, Share and the single peer reply still bypass that interval. The executive stays off in eye and silent modes. Manual commands and an active meeting task take priority.

| Choice | Effect |
|---|---|
| Observe | Hold position for three local turns with regular visual measurements |
| Explore | Add a forward preference for four local turns, respecting collision and return controls |
| Speak | Write to a permitted recipient, subject to range and speech cooldown |
| Paint | Request one render if autonomous painting is eligible |
| Remember | Copy the current slow vector and its labels into one of three RAM slots |
| Recall | Cycle a saved vector back into the slow frame. Positive frame gain lets it influence the next measurement |
| Find | Start the cooperative search when peer interaction is enabled and contact is missing |
| Rest | Stay in place for three local turns and skip routine Qwen measurements during the break |

The model receives the visual intervention and context including recent notes, previous choice and contact status. It scores letters in two forward passes with reversed action order. The displayed vote is a softmax of averaged letter logits over available actions. It is not a calibrated probability of intent. Each explorer maintains a separate moving baseline per menu. The controller picks the highest score using log vote lift plus 0.25 times log vote probability minus 1.5 times exponentially decaying action fatigue. First use of each menu initializes its baseline from the current vote. Each action also has a short lockout. These are engineered selection rules. Visual fatigue remains separate.

The card shows the last available menu and winning step. steps.jsonl records decisions on voting steps. Toggling the executive clears its slots and vote statistics. Clear memory and loop, scene, bridge or gain changes also reset them. No extra model loads are required.

For a conservative trial select **autonomous**, **frame**, session cap **2**, rest **300**. No render is guaranteed. Paint disappears from the ballot when there is no signal, no remaining budget or an active cooldown. The first vote can paint immediately. Paint once remains available for manual experiments. Every successful render records its trigger (manual, timer or vote) in paint.jsonl.

## Finding the other explorer

Select **talk**, check **Enable B** and **Talk to peer**, and release both bodies. Press **Find** on either card or ask “There is another explorer. Can you find him?” The program recognizes a few English phrases using a pattern matcher. Find is the unambiguous control. The task persists across turns until a meeting, Stop task, a reset or disabling the required controls. Hold overrides motion. Home cancels the search.

- **Find** starts a cooperative search for both explorers. Outside contact they scan and steer toward the gallery using their own position. Every 12 worker steps a simulated beacon calls and the other body automatically answers within 16 units. Each receives a bearing rounded to 22.5 degrees. **Call** does this once without starting navigation. This is a simulation signal, with no microphone or generated dialogue.
- The controller uses the partner sprite's visible pixels from the renderer, accounting for canvas occlusion. Sight takes priority over an old bearing. Close and approximately centered visual contact records a meeting. Collision avoidance is local and can get stuck. The usual return radius yields to the search.
- A meeting pauses travel for 12 steps and requests a Qwen greeting. **Share** requests a comment when within 8 units. Each opening message permits one automatic reply, then ordinary voting resumes. These exchanges bypass the proactive timer. Check the event labels for A → B or B → A. Replies to Ask go to the user.
- Each notebook keeps six user-channel entries and six partner entries, plus the explorer's own position at the last meeting. Partner prompts exclude the user-channel entries. The controller supplies task, visibility and recent bearing as text during social mode. **Share image labels** additionally supplies current and recent classifier guesses as text. Leave it off for vector-only image transfer. Previous messages can still contain guesses, so clear both memories between conditions.
- The notebook lives in RAM. Steps record the task, visibility, bearing cue and guidance, without message text. These explicit skills demonstrate communication plumbing and programmed navigation. They do not establish that Qwen learned to seek another agent from pixels alone.

## Reading the status bar

Version 5.3 shows the step, worker task, elapsed seconds and pending questions. One worker serves both explorers. Loading SDXL or rendering can temporarily stop both views. A failed render disables painting and reports the error in Events. Other worker errors may pause the session.

Each explorer can have four pending questions. Accepted questions survive settings changes and pause. An inactive explorer waits until enabled in talk mode. Failed model calls leave questions queued for retry on resume. This queue and the notebooks are in RAM and do not survive restarting Python. Use Clear memory to reset the notebook, after any queued questions are answered.

## Resource limits

- Both presets use 1200 ms rest after each step and 10 seconds between regular Qwen measurements per explorer. Ask, painting requests and speech votes can trigger extra measurements. Generation uses a fresh per-call KV cache and at most 36 new tokens.
- The session pauses after 30 minutes. Resume restarts the time window and retains the paint count. Closing the tab alone does not stop the server. Pause and setting changes take effect between jobs. Stop with Ctrl+C.
- Painting starts on autonomous with the standard preset and off with --light. Manual permits Paint once. Timer (internally auto) adds a timer, with the first automatic attempt after a cooldown from session start. It is an engineered schedule. Manual, timer and autonomous routes share a 300-second cooldown and three successful paintings per process by default. Zero cap disables painting. There is a persistent limit of 100 additional canvases. Pictures require free space ahead. Old pictures stay in place.
- Qwen moves to CPU for painting. SDXL uses model CPU offload on CUDA. Switching painting off releases the pipeline on the next active step. Eye mode parks Qwen weights on CPU. Pause retains allocated memory. Python worker errors pause the session. These measures cannot prevent a driver crash, overheating or an OS shutdown.
- steps.jsonl rotates at about 8 MB and keeps one previous segment. paint.jsonl records settings and seed. Chat events are held in memory. Restart restores the paintings, not agent memories or limits.

## What the frame measures

Experiment4 often reported the same words while the scene changed. Here DeiT class logits over shared ImageNet names weight corresponding Qwen J-lens directions from the pack. Names are matched during setup. Runtime input is numerical, with a supervised vocabulary shared by design. This replaces the earlier patch-to-gradient rotation and can inherit label biases. Shuffled permutes that dictionary. Off zeros the sensory push while keeping ordinary visual movement.

Three parallel copies of the same short carrier run for **one explorer** at a time. Read the final position at layer 15 under clean, visual and visual-plus-previous-frame conditions. The intervention uses the pack's layer-9 later-channel map. The image-minus-clean difference is shown separately from the slow frame. Display words are approximate standardized projections. The dashboard's DeiT guesses are a separate classifier output.

The slow frame averages the third state minus clean with update rate 0.15. Standard frame gain starts at 0.02. Try 0.02 to feed the stored direction back on the next measurement. Movement scores projected candidate views against the last combined difference with fatigue, a small forward preference, a repeated-turn penalty and collision checks. There is no learned motor policy. The frame is an external feedback mechanism inspired by LilBuddy. It does not reproduce LilBuddy's full forecast controller or establish biological ephaptic coupling.

Painting uses the current weighted eye direction or the slow frame, through Experiment4's five SDXL conditioning maps. The prompt stays fixed at “a photo of a thing”. The shuffled control acts upstream on the visual dictionary. There is no paired SDXL control in this version.

## Reading the frame comparison

The measured bridge lists the three highest weights after restricting DeiT to matched classes and applying softmax at temperature 2. These are mixture weights, not classifier confidence. A multi-word top class may be excluded unless an eligible synonym is present. The display marks missing classes. Diagnostic names stay out of prompts with label sharing off.

The passive average accumulates the same image-only differences with the same 0.15 update rate. It gets neither recurrent feedback nor recall. Feedback change measures the norm of the difference between the combined and image-only branches divided by the image-only norm. It measures the current intervention, not semantic accuracy. With feedback gain zero and no recalls, the averages should agree up to numerical noise. They share the actual path and do not simulate what another body would have done.

For a fixed-view comparison, use Hold and disable Qwen chooses to prevent recalls. Inspect the thumbnail and compare image-only, passive and slow readouts over multiple measurements. Long near-duplicate automatic messages are filtered before entering either notebook. User-initiated answers remain available.

## First comparison

Keep speech and paint off. Observe eye, then silent with frame gain zero. Compare real, shuffled and off. Check whether delta words vary with pictures. Repeat with feedback enabled. Mode switches reset visual memory but preserve position and conversation, so live differences are exploratory. Matched scenes and repeated trials are needed for causal claims.

Run `python -m unittest -v` for model-free session and hook tests. These do not measure neural grounding or GPU stability.

Based on [Experiment4](https://github.com/anttiluode/Experiment4) and [LilBuddy](https://github.com/anttiluode/LilBuddy). MIT code license. Model licenses apply separately.

## Same-view test and AI reports · v5.5

Use the **How it works** tab for the field guide. Enable both explorers in silent or talk mode with a positive image gain and a real or shuffled bridge. Let each get a measurement. Select A or B and check **Same-view test**. Hold the source first to keep a particular scene. The test captures its latest raw view at the next worker boundary. The last live cards stay frozen below the test.

Quick mode runs six rounds. These run at the Qwen interval on copies of the original histories. Each round measures the same pixels twice. The bodies, messages, live memories and paintings wait. The session clock and cooldowns continue. Uncheck to resume. The latest result stays available until a new trial or restart, and is written to last_test.json inside the chosen world folder.

The table reports A/B cosine similarity for image-only deltas, immediate responses with feedback, the evolving slow memories, and a zero-feedback control initialized from those same memories. The control accumulates image-only deltas. It differs from the longer passive history in the live cards. A dash means undefined. In talk mode with Qwen chooses enabled, identical prompts score a four-action ballot without names, notebooks, baseline adjustment, fatigue or execution. A divergence can reflect history or numerical sensitivity. Repeat with zero gain and other scenes.

**Copy report for AI** copies a live snapshot plus the most recent trial if available. Images and trails are excluded. Check the separate option to include notebook and message text. Clipboard fallback provides selectable text. No report is sent automatically.

### Controls sweep

Select **Controls · 7 × 30** before checking Same-view test. The worker caches each copy's DeiT signal and runs one pair per normal step rest. Allow at least 4 minutes at 1200 ms. Uncheck to cancel. A session timeout pauses the sweep until Resume.

Each branch starts fresh from the captured histories. Aligned gains are 0, 0.01, 0.02 and 0.05. Compare the next three branches against aligned 0.02. Shuffled applies one common fixed permutation to the projected feedback coordinates. Random replaces feedback with independent fixed directions per explorer at the same norm. Swap exchanges the initial slow memories. It should exchange their votes and preserve pair cosines up to numerical noise. This checks wiring.

The full file includes every round. Rounds 1, 6, 15 and 30 include slow labels and optional votes. Check image agreement first, then compare slow similarity and vote differences across matched rounds. Gain zero should match the averaging control. Arbitrary persistent pushes can also hold states apart. Repeat across different scenes and histories before generalizing.
