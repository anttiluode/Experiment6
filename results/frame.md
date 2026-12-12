# What makes a frame personal?

Two copies of the same frozen model see the same picture. What would count as evidence that each brought its own past to the encounter?

**A difference between their answers is weak evidence. A difference that points back toward the right earlier experience is more informative.** Experiment 6 measured both, and they came apart.

## A second reading of the ten-photo run

These are additional calculations on the [same 50 final rows](round6.csv), not a replication. Each row represents a pair after six shared exposures. For the last column, take the absolute difference between A and B’s raw observe probabilities in each row, then average within condition.

| Feedback | Earlier-photo margin in current response | Mean A/B gap in observe vote |
|---|---:|---:|
| Off | 0.000000 | 0.00 percentage points |
| Aligned | +0.078857 | 5.11 percentage points |
| Shuffled | −0.002705 | 6.45 percentage points |

Aligned feedback beat all three shuffled maps on the earlier-photo margin in every scene. It produced a larger vote gap than the scene's mean shuffled gap in only four of ten scenes. The shuffled mean includes a large 35.79-point gap. The mean difference between conditions is descriptive, with just ten reused photos and three permutations.

This changes how we read photo 4. The different winning actions show that history can tip a ballot. They tell us little about whether either choice was appropriate for the earlier photo. There was no correct action in this test. Increasing disagreement would be a poor design goal.

## What the slow state adds

In [the implementation](../engine.py), the large Qwen weights and the map R are fixed and shared. Each explorer owns a changing **vector**. At a measurement, the previous vector is projected through R, normalized, scaled and added to the visual intervention at layer 9. The layer 15 response relative to a clean pass becomes the new observation. The next vector is 85% of the previous vector plus 15% of that response.

Three operations matter here.

1. **Storage.** A moving average retains the past even with feedback off. After six updates the direct coefficient of the starting vector is about 0.377. Time here is counted in measurements, so a slower computer stretches that interval in seconds.
2. **Access.** Returning the vector to an earlier layer makes that past available during the next computation. In this run the aligned map preserved its direction better than the tested coordinate shuffles.
3. **Use.** The ballot receives the combined intervention in a separate forward pass. The measured layer 15 response and the ballot share an input. We have yet to show that the measured trace mediates the vote, or that a choice exploits the old picture correctly.

This gives the system a limited form of individuality through history. It can temporarily matter which stream of experience a copy received. The test did not require a separate personality prompt or separate trained weights. It also did not establish enduring traits, self-awareness or subjective experience. The controlled copies start with one photo each. The richer live notebooks, physical positions and action baselines are separate sources of differences.

## How far does the field analogy go?

[Pinotsis and Miller](https://pubmed.ncbi.nlm.nih.gov/37420330/) studied memory-related electric fields and neural activity in a delayed eye-movement task. The useful engineering question is whether a collective state produced by activity can in turn constrain later activity. Here we explicitly programmed that return path. Its slow time constant is a design choice.

[Johnjoe McFadden’s CEMI theory](https://doi.org/10.1093/nc/niaa016) makes a stronger physical claim about spatial integration in a causally active electromagnetic field. This software averages vectors over time. We neither measured nor manipulated an electromagnetic field. The experiment cannot adjudicate that theory.

[Gurnee and colleagues](https://arxiv.org/abs/2607.15495) offer a way to think about verbalizable representations between input processing and output commitment. A language model's commitment to a token does not supply a walking controller. In this system, DeiT supplies class evidence, Qwen scores a menu, and external code handles movement and collisions. The slow vector averages visual interventions on fixed text. It does not record an ongoing stream of private thoughts.

## The next distinction to test

Does the old picture simply add a residual signal, or does it change how the new picture is processed? Freeze two histories H1 and H2. Present both with each of two new images X and Y, without updating the histories between probes. Measure the unnormalized response vectors and calculate

    [response(X,H1) − response(X,H2)] − [response(Y,H1) − response(Y,H2)]

A fixed additive memory offset cancels. A reproducible remainder above repeat noise would show an interaction between past and present. Compare with matched shuffles and a simple linear baseline. Nonlinearity alone would still leave meaning unresolved.

For a behavioral test, show one target photo, then distractors, then two possible destinations. Randomize which side contains the matching object. Use new examples of the object to test generalization. Keep object labels and target positions out of the prompt. Let the body controller handle each step while the stored goal stays separate from the incoming view. Read out the target before movement, during the journey and on arrival. Swap only the stored goal halfway through matched runs and ask whether the destination changes accordingly.

That would move the question from “Can we detect where this explorer has been?” to “Does that history help it get where it meant to go?”
