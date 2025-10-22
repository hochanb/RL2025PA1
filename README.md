# Reinforcement Learning Algorithms in GridWorld

This repository contains lab session materials (code) for the SNU Reinforcement Learning course, 2025 Fall.

---
## Materials
Download slides from here: [Google Drive Link](https://drive.google.com/drive/folders/1MszHErtjOB1yrbHIbXdS5S410WMdZMG4?usp=drive_link)

## 🛠️ Installation

```bash
# clone the repository
git clone https://github.com/SNU-IntelligentMotionLab/2025Fall_RL_Lab.git

# create and activate a virtual environment
python3 -m venv lab_env
# Windows
.\lab_env\Scripts\activate 
# Linux/Mac
source lab_env/bin/activate

# install required packages
pip install -r requirements.txt
```
---

## PA1 Implementation
PA1-1 and PA1-2 had implemented separately to PA1_1 and PA1_2
Please move your working directory to which you want to run.
example
```bash
cd PA1_1
python train.py --algo=pi --eps=0.05 --map_size=8