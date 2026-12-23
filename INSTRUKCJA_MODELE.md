# Krótka instrukcja: Detectron2 (Faster R-CNN)

## Detectron2 (model Faster R-CNN)

1. Na Windows zainstaluj **Visual Studio Build Tools z C++** („Desktop development with C++”).
2. W aktywnym środowisku Pythona zainstaluj Detectron2:

```powershell
cd C:\Users\admin\Desktop\praca_inż\DermaAI   --- ścieżka folderu dermaAI
.\.venv\Scripts\Activate.ps1
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
```


lub w conda:
```
conda env create -f Models\prod\environment.yml
conda activate derma-env
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
```

3. Sprawdź instalację:

```powershell
python -c "import torch, torchvision, detectron2; print('Detectron2 OK')"
```

4. Skopiować wagi modelu do folderu:

```
Models\new_model_placeholder\runs\acne_train_production_v3\model_0016999.pth
```

5. W pliku `Models\.env` mają być wpisy:

```
FASTER_RCNN_WEIGHTS_PATH=Models/new_model_placeholder/runs/acne_train_production_v3/model_0016999.pth
FASTER_RCNN_DEVICE=cpu
FASTER_RCNN_MIN_SCORE=0.40
```