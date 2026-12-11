# Development history and next steps

**Abdul Mohaimen Raad** · [Run the current version](app/README.md) · [Detailed results and data](research/README.md)

## How the project reached the current model

```mermaid
flowchart TD
    A["Pilot with 20 labelled images"] --> B["Boreal class-weight experiments"]
    B --> C["Further training on Pyro-SDIS and D-Fire"]
    C --> D["36 additional photos and the current desktop model"]
    D --> E["Four class-weight variants compared individually"]
    E --> F["Next: one majority vote per photo"]
```

| Stage | What changed | What the test showed |
|---|---|---|
| Pilot | Adapted pretrained MobileNetV3-Small to two classes using 20 labelled Boreal images. | Two additional demonstration photos were classified correctly. |
| Class weights | Trained on the same 3,817 Boreal images and varied the weight of the smoke-free class. | On 1,132 Karkkila images, a weight of 16.43 reduced false alarms from 28 to 15 and increased missed smoke from 1 to 2. |
| Training sources | Continued training the weighted model with Pyro-SDIS and D-Fire data. | On the same 4,306 D-Fire test images, accuracy moved from 54.48% to 85.11%. False alarms fell from 1,759 to 152 and misses rose from 201 to 489. Several training conditions changed. |
| Current desktop model | Started from the joint model and trained on 36 extra photos for five rounds, with equal class weights. | Both the joint and desktop versions got 21 of 24 local photos right and made the same three mistakes. |
| Four new variants | Started four independent copies of the desktop checkpoint and trained each on the same 23 images with a different class-weight setting. | On 409 test images, the current app and the equal-weight variant each got 373 correct. The smoke ×4 variant got 375 correct, with 30 missed smoke images and four false alarms, compared with 33 misses and three false alarms for the current app. |

[Original result tables and CSVs](research/README.md) · [How to reproduce the four-variant run](research/personal_photos/README.md)

The 409-photo results come from the recorded individual-model comparison. Independence from all historical training data remains unverified. Report these scores as results on that collection.

## Next: four-model vote

**Status** · The [four-model runner](vote_smoke.py) supports live photos and saved predictions on the [development branch](https://github.com/Qysser/UAV-Forest-Smoke-Classification/tree/development/majority-vote). The [current app](app/README.md) still runs the single saved checkpoint.

One image goes to all four variants. Every model has one vote. The class weights below apply during training.

| Variant | Smoke-free training weight | Smoke training weight |
|---|---:|---:|
| `same_1_1` | 1 | 1 |
| `smoke_x2` | 1 | 2 |
| `no_smoke_x2` | 2 | 1 |
| `smoke_x4` | 1 | 4 |

```mermaid
flowchart TD
    A["One image, four model votes"] --> B{"Count votes"}
    B -->|"3 or 4 smoke"| C["Smoke detected"]
    B -->|"3 or 4 smoke-free"| D["No smoke detected"]
    B -->|"2–2 tie or unavailable vote"| E["Human review"]
```

**First replay on 409 previously evaluated photos**

| Reference | Voted smoke | Voted no smoke | Human review |
|---|---:|---:|---:|
| Smoke (336) | 303 | 32 | 1 |
| No smoke (73) | 3 | 69 | 1 |

The vote decided 407/409 images (99.51% coverage), with 372/407 correct automatic decisions (91.40%). The single desktop model got 373/409 correct (91.20%). Both percentages use different denominators. The two ties moved one previously missed smoke image and one previously correct clear image to review. All 407 automatic labels matched the desktop model. This replay used the saved votes. A fresh-flight evaluation remains pending.

### Batch inference on 675 labelled photos

The project owner ran all four checkpoints on the test photographs on the laptop. The terminal reported:

| Reference | Voted smoke | Voted no smoke | Human review |
|---|---:|---:|---:|
| Smoke (337) | 304 | 32 | 1 |
| No smoke (338) | 9 | 327 | 2 |

The ensemble decided 672 of 675 images (99.56% coverage). Of those decisions, 631 were correct (93.90%). It missed 32 of 337 smoke images (9.50%) and raised false alarms on 9 of 338 clear images (2.66%). The three review outcomes are counted separately. The terminal summary does not distinguish ties from unavailable votes. The earlier 409-image collection had a different class balance. A direct comparison with the single model requires evaluating it on this same 675-image list. Historical training overlap has not been checked for this batch.

**Evaluation plan**

1. Check the expected outcomes for all vote splits from 0–4 to 4–0, including ties and unavailable votes.
2. Run the current desktop checkpoint and the new vote on the same labelled images from fresh flights or events. Keep those events out of training and model selection.
3. Record each model's vote, the final label, false alarms, missed smoke, and the number sent to review. Report the review rate alongside accuracy on automatically classified images.
4. Save the per-image votes and summary with the model versions. The four variants share a starting checkpoint, so measure how often they agree on the same mistake.

[Flight integration roadmap](research/fieldwork-roadmap.md)

## Separate training sets and two test reports

Run `python -m pip install pyyaml` in the project environment. From the project root run `python train_four_sets.py --data "PATH/TO/EXPERIMENT" --yaml "PATH/TO/ORIGINAL/data.yaml"`. With exactly one YAML in the experiment root or test_shared, the YAML argument is optional.

Each model starts from the same desktop checkpoint. A–D use train_A through train_D respectively (smoke and no_smoke subfolders), equal loss weights and five full-batch head updates. Both test sets use the identical four trained models plus the original app baseline. test_shared pairs images with same-stem YOLO text files in labels; empty annotations mean no labelled smoke. test_shared_2 uses the smoke/no_smoke folder names as provisional references. Keep frames of each flight or video together; exact hashes and identifiable source IDs are checked against the new training splits. Overlap with historical training requires a separate check.

Open the printed run folder for model_A.pt through model_D.pt and separate test_shared and test_shared_2 reports. Each summary.csv lists all individual models, the baseline and the vote. Each inspect.csv flags disagreements for manual inspection, including ties. Training and scoring never edit source labels.
