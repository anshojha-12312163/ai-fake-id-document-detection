# Repo GitHub par kaise dalein

1. github.com -> New repository -> name `fake-id-detector` -> **empty** rakho (README/gitignore mat add karo).
2. Zip extract karo, terminal us folder me kholo:
```bash
git init
git add .
git commit -m "Initial commit: fake ID document detector (ML module)"
git branch -M main
git remote add origin https://github.com/<username>/fake-id-detector.git
git push -u origin main
```
3. Pehle `python fake_id_detector.py make-demo && python fake_id_detector.py train` chala ke results/ ke plots README me add kar sakte ho (`git add -f results/*.png`).
4. Repo Settings -> About me description + topics: `machine-learning`, `deepfake-detection`, `image-forensics`, `scikit-learn`.
5. Resume/report me link: `https://github.com/<username>/fake-id-detector`.
