# Jadal QA

Jadal QA looks at 10-second pieces of head-camera video from factories and marks each one accept, reject or review. The idea is to throw out bad clips before anyone trains a robot on them. I built it on my own, with AI coding agents, for the Awign Physical AI hackathon.

It does fairly well on the first dataset, but on new factories it is close to guessing.

| Model | Tested on | Pieces | AUROC (95% range) |
|---|---|---|---|
| Best model, an average of several | IndEgo videos | 150 | 0.834 (0.715 to 0.914) |
| Same model | New factories (Egocentric-10K) | 160 | 0.566 (0.433 to 0.693) |
| The simpler pipeline below | New factories (Egocentric-10K) | 160 | 0.600 (0.474 to 0.724) |

An AUROC of 1 is perfect and 0.5 is guessing. One person labelled them all, and the 150 pieces come from only 7 videos. The targets set before testing were 0.85, with a lower limit of 0.72, and the best model missed both.

![Rules first, then a small model, then human review](docs/assets/funnel.svg)

## How it works

1. Simple rules check the opening frames for video that is black, too dark or frozen.
2. A small model scores each piece using 26 measurements of the image and motion.
3. Anything scoring between 0.25 and 0.75 is marked for a person to review.

Every decision is saved with its score and a hash (a kind of fingerprint), which helps you spot a record that was changed by accident. The records are not signed.

A rejected piece looks like this:

```json
{
  "window_id": "f069_w004_c00077_t0000",
  "verdict": "reject",
  "stage": "S1",
  "reasons": [
    {"code": "S1_UNUSABLE", "evidence": {"feature": "s1_score", "value": 0.0013, "op": "<", "threshold": 0.6}}
  ],
  "score": 0.0013,
  "features_digest": "4af5b2a6…",
  "receipt_sha256": "ca3ae717…"
}
```

The 0.6 in there is an old setting. The real cut-off for rejecting is 0.25.

## Try it

The demo site:

```bash
cd site
npm ci --ignore-scripts
npm run dev
```

Then open http://127.0.0.1:8874/. To run the tests (Python 3.12):

```bash
PYTHONNOUSERSITE=1 python3 -m unittest discover -s tests
```

The full video datasets are not in this repo.

## What still needs work

- New factories, as above. The result files for those two rows are not in the repo yet.
- It rejects too much good video. On the labelled factory set, it rejected 53 of the 138 good pieces.
- The reasons are thin. In a run on 1,587 unlabelled pieces the simple rules caught nothing, so all 702 rejections came from the model's score alone.
- I haven't timed it on a Raspberry Pi.

The videos come from IndEgo (Fraunhofer IPK) and Egocentric-10K (Build AI). Details are in [docs/ATTRIBUTIONS.md](docs/ATTRIBUTIONS.md). There is no licence on this repo yet.
