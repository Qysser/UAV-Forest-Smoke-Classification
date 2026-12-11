# Forest smoke classification in UAV images

Abdul Mohaimen Raad · Politehnica University of Timișoara · Smart Vehicle Systems: AI Foundations · Embedded

## 1. Research questions

1. How do false alarms and missed smoke change after training on images from a different source? The historical experiments below document the observed change.
2. With the new personal dataset, what happens when four copies of the current desktop model learn from the same photos with different class weights? [Run the four-model experiment](research/personal_photos/README.md).

- **Pilot.** I trained MobileNetV3-Small on 20 labelled photos. It correctly classified two additional photos, one with smoke and one without.
- **Class weights.** I trained on 3,817 photos and tested on 1,132 from Karkkila. Raising the smoke-free weight from 1 to 16.43 cut false alarms **from 28 to 15**. Missed smoke cases rose **from 1 to 2**. Doubling the weight again gave 26 false alarms and 3 misses.
- **Training source.** On the same 4,306 D-Fire test photos, accuracy went from **54.48%** (Boreal) to **85.11%** (further training on Pyro-SDIS and D-Fire). False alarms fell from 1,759 to 152, while misses rose from 201 to 489.

[All model comparisons and the CSV evidence](research/README.md)

## 2. Desktop application

- Choose a photo and click **Analyse image**. The app displays **Smoke detected** or **No smoke detected** locally on the laptop.
- The app uses the joint model after further training on **36 photos**. Both versions correctly classified **21 of 24** local test photos.
- Start it with `python smoke_app.py`. Ground-station integration is the next step.

[Application and setup](app/README.md)

[Future field studies and ground-station features](research/fieldwork-roadmap.md)

## 3. December 11 unified evaluation and next phase

[New evaluation report and raw historical evidence](research/evidence/2026-12-11/README.md). Selected candidate: D + Joint + Equal weighted soft voting, 87.43% pooled exploratory accuracy; overlapping test entries, not independent validation. The legacy app described above is still the repository version. [Read-only weather context prototype](app/context/README.md).
