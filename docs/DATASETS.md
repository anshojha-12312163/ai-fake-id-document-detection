# Data kahan se lein

Real Aadhaar/PAN/passport images **kabhi GitHub par mat daalo** (privacy + legal issue).

| Option | Kya hai | Use |
|---|---|---|
| Built-in `make-demo` | synthetic cards (script se) | pipeline test, paper ke experiments |
| SIDTD | synthetic ID/travel documents + forged versions (Scientific Data 2024, arXiv:2401.01858) | best for fake-vs-genuine |
| MIDV-500 / MIDV-2020 | specimen ID documents, mobile capture | genuine class / recognition |
| Consented samples | apne/friends ke documents, written permission + personal info masked | small real test |

## Folder banana
```
data/genuine/*.jpg   # label 0
data/fake/*.jpg      # label 1
```
SIDTD me forged images alag folder me hote hain: unhe `data/fake/` me, original ko `data/genuine/` me copy karo.
Dataset download page: paper ke references [7][8][9] ke arXiv/Zenodo links se lo (license check karna).

## Fake khud banana (agar dataset na mile)
Genuine specimen image lo -> photo/text region ko edit karo (paste, blur, AI face-swap) -> JPEG save -> `data/fake/`.
Edited copy aur original same split me rahe (train/test leak na ho).
