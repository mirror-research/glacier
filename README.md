# Glacier 4B
![Glacier 4B](assets/banner.png)

A focused Android action model by Mirror. Frozen OS-Atlas-Pro-4B plus 3,145,728-parameter adapter.

## Highlights
MDI-150: 137/150 operation (91.33%), 48/70 point grounding (68.57%), 107/150 exact action (71.33%). Original Atlas on the same cases: 121/150, 39/70, 89/150. Recorded state measurements, not generalized Android task success. See the model card for all comparison rows and caveats.

![Matched comparison](assets/ablation.png)

## Local usage and offline scoring
    python -m pip install -e .
    python -m glacier.eval mdi150 --manifest /path/to/authorized-manifest.json --predictions /path/to/saved-predictions
    python -m unittest discover -s tests

Manifest and predictions not bundled. The separate earlier pre-DPO Mirror adapter evaluation is accessible with the androidcontrol-earlier subcommand, and must never be presented as DPO652. CUDA inference requires the pinned base and authorized adapter. Local GPU validation reproduced 10/10 frozen saved outputs exactly, with matched action and scoring parity.

## Related pages
Model card: https://huggingface.co/naise444/Glacier-4B (private). Dataset card: https://huggingface.co/datasets/naise444/MDI-150 (private, ID-only selection index). Research website is not published yet.

## Licence
Apache-2.0 for Mirror-owned code only, subject to preservation of upstream terms and notices. No rights granted for weights, screenshots, labels or third-party source. See NOTICE and LICENSES/InternVL-MIT.txt. The separate model and dataset cards disclose the source-terms conflict.


