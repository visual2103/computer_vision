<div align="center">

# CNN de la zero vs. transfer learning in doua domenii

**Clasificarea imaginilor medicale (radiografii toracice) si satelitare (EuroSAT)**

Tema de studiu - Viziune Artificiala 2026-2027, Universitatea Tehnica din Cluj-Napoca

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
[![EuroSAT](https://img.shields.io/badge/HF-torchgeo%2Feurosat-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/torchgeo/eurosat)
[![Radiografii](https://img.shields.io/badge/HF-chest--xray--pneumonia-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia)

[Pe scurt](#pe-scurt) · [Cum am lucrat](#cum-am-lucrat) · [Rezultate](#rezultate) · [Optimizari](#optimizari) · [Cum se ruleaza](#cum-se-ruleaza) · [Limitari](#limitari-si-directii-viitoare) · [Surse](#ce-este-preluat-si-de-unde)

<img src="poster/poster.png" alt="Posterul temei" width="900">

<sub>Posterul prezentat in saptamana 14 (click pe imagine pentru marime completa)</sub>

</div>

---

## Pe scurt

Tema din Cursul 7: alegem doua seturi de imagini din domenii diferite si proiectam, implementam,
evaluam si optimizam un model de viziune artificiala studiat la curs (aici: retele neuronale
convolutionale) pe ambele.

| | :satellite: EuroSAT (satelitar) | :hospital: Radiografii (medical) |
|---|:---:|:---:|
| imagini | 27.000, 64x64, RGB | 5.856, alb-negru, redimensionate la 128x128 |
| clase | 10, echilibrate | 2, dezechilibrate (~1 normal : 3 pneumonie) |
| cel mai bun macro F1 pe test | **0.980** (ResNet-18 fine-tuning) | **0.819** (CNN-ul nostru, E3) |
| ce a ajutat cel mai mult | fine-tuning complet al ResNet-18 | augmentare + ponderi pe clase |
| validare vs. test | aproape identice | validare mult prea optimista (~0.97 vs ~0.82) |

> [!TIP]
> **Ideea principala:** acelasi tip de model si acelasi cod dau rezultate foarte diferite.
> Transfer learning ajuta mult cand imaginile seamana cu ImageNet (satelit) si aproape deloc
> cand domeniul e departe de el si testul vine din alt lot (radiografii).

## Cum am lucrat

```mermaid
flowchart LR
    A["Date de pe<br/>Hugging Face Hub"] --> B["Preprocesare<br/>redimensionare + cache uint8"]
    B --> C["CNN de la zero<br/>E1 baseline"]
    C --> D["+ BatchNorm + Dropout<br/>E2"]
    D --> E["+ augmentare, LR step,<br/>early stopping - E3"]
    B --> F["ResNet-18 preantrenat<br/>inghetat / partial / complet"]
    E --> G["Evaluare pe test<br/>macro F1, ROC, matrice de confuzie"]
    F --> G
    G --> H["Demo live<br/>modelele salvate cu torch.jit"]
```

Aceeasi structura in ambele notebook-uri, ca sa putem compara domeniile:

| notebook | ce face |
|---|---|
| [`01_eurosat_cnn.ipynb`](01_eurosat_cnn.ipynb) | domeniul 1, imagini satelitare: date, CNN de la zero, ablatii, ResNet-18, evaluare, optimizari de cod |
| [`02_radiografii_cnn.ipynb`](02_radiografii_cnn.ipynb) | domeniul 2, radiografii: aceeasi structura + split pe pacienti, ponderi pe clase, ROC/AUC, alegerea pragului |
| [`03_comparatie_si_demo.ipynb`](03_comparatie_si_demo.ipynb) | comparatia celor doua domenii, graficele pentru poster si demo-ul live |

<details>
<summary><b>Arhitecturile si deciziile de proiectare</b> (click pentru detalii)</summary>

- **CNN de la zero (stil VGG):** blocuri conv 3x3 + BatchNorm + ReLU, global average pooling la final
  in loc de straturi dense mari, dropout inainte de clasificator. E de ~10 ori mai mic decat ResNet-18.
- **ResNet-18 preantrenat pe ImageNet**, in trei variante: inghetat (antrenam doar ultimul strat),
  partial (deblocam `layer4`) si complet (fine-tuning pe toata reteaua).
- **Antrenare:** Adam, LR scazut in trepte (StepLR), weight decay, early stopping cand loss-ul pe
  validare nu mai scade.
- **Radiografii:** validarea e facuta pe pacienti (acelasi pacient nu apare si in train si in validare),
  ponderi pe clase pentru dezechilibru, prag ales cu indicele Youden pe curba ROC.
- **Metrica principala:** macro F1, pentru ca la radiografii acuratetea singura ascunde clasa mica.

</details>

<details>
<summary><b>Seturile de date</b></summary>

| | EuroSAT (RGB) | Chest X-Ray Images (Pneumonia) |
|---|---|---|
| domeniu | imagini satelitare (Sentinel-2) | imagini medicale (radiografii pediatrice) |
| sursa folosita | Hugging Face Hub: `torchgeo/eurosat` | Hugging Face Hub: `hf-vision/chest-xray-pneumonia` (aceeasi impartire ca pe Kaggle) |
| imagini | 27.000, 64x64, 3 canale | 5.856, dimensiuni variabile, 1 canal |
| clase | 10, echilibrate | 2, dezechilibrate (~1 normal : 3 pneumonie) |
| articol | Helber et al., IEEE JSTARS 2019 | Kermany et al., Cell 2018 |

<p align="center">
  <img src="figuri_eurosat/02_exemple_clase.png" alt="Exemple EuroSAT" width="49%">
  <img src="figuri_radiografii/02_exemple.png" alt="Exemple radiografii" width="49%">
</p>

</details>

## Rezultate

Macro F1 pe setul de test:

| experiment | EuroSAT | Radiografii |
|---|:---:|:---:|
| E1 CNN baseline | 0.939 | 0.627 |
| E3 CNN optimizat | 0.957 | **0.819** |
| ResNet-18 inghetat | 0.911 | 0.795 (AUC 0.949) |
| ResNet-18 fine-tuning complet | **0.980** | 0.814 |
| modelul ales dupa validare | ResNet-18 fine-tuning | ResNet-18 complet |

<p align="center">
  <img src="figuri_comparatie/01_macro_f1_pe_domenii.png" alt="Macro F1 pe domenii" width="80%">
</p>

<details>
<summary><b>Radiografii: de ce testul e mult mai slab decat validarea</b></summary>

Pe validare toate modelele au ~0.97, pe test scad la ~0.82. Aproape toate greselile sunt radiografii
normale clasificate ca pneumonie. Cu pragul ales pe validare (0.42), modelul ales nu rateaza nicio
pneumonie (sensibilitate 1.0), dar greseste 107 din 234 de radiografii normale (specificitate 0.54).

<p align="center">
  <img src="figuri_radiografii/07_roc_si_confuzie.png" alt="ROC si matrice de confuzie" width="80%">
</p>

</details>

<details>
<summary><b>EuroSAT: unde greseste modelul</b></summary>

Greselile sunt mai ales intre clase care seamana vizual, de exemplu autostrada si rau.

<p align="center">
  <img src="figuri_eurosat/07_matrice_confuzie.png" alt="Matrice de confuzie EuroSAT" width="60%">
</p>

</details>

<details>
<summary><b>Demo: predictii pe imagini de test</b></summary>

<p align="center">
  <img src="figuri_comparatie/05_demo_eurosat.png" alt="Demo EuroSAT" width="95%">
  <img src="figuri_comparatie/05_demo_radiografii.png" alt="Demo radiografii" width="95%">
</p>

</details>

Valorile pot varia putin la o noua rulare pe GPU.

## Optimizari

| ce am schimbat | inainte | dupa | castig |
|---|---|---|---|
| cache `.npz` in loc de decodare JPEG la fiecare rulare (EuroSAT) | 6.8 s | 0.24 s | ~28x mai rapid |
| cache `.npz` in loc de decodare JPEG (radiografii) | 36.3 s | 0.11 s | ~325x mai rapid |
| un pas de antrenare pe GPU Apple (`mps`) in loc de CPU | 944 ms | 134 ms | ~7x mai rapid |
| date tinute ca `uint8` in loc de `float32` (EuroSAT) | 1.327 MB | 332 MB | 4x mai putina memorie |
| radiografii la 64 px in loc de 128 px | 16.6 s / epoca | 4.0 s / epoca | ~4x mai rapid, macro F1 0.836 vs 0.819 |

<p align="center">
  <img src="figuri_comparatie/04_optimizari_cod.png" alt="Optimizari de cod" width="80%">
</p>

## Cum se ruleaza

```bash
git clone https://github.com/visual2103/computer_vision.git
cd computer_vision
pip install -r requirements.txt
jupyter notebook
```

Ordinea: `01` -> `02` -> `03`.

- `01` si `02` descarca singure datele la prima rulare (~94 MB EuroSAT, ~1.2 GB radiografii) si
  ponderile ResNet-18 (~45 MB).
- Pe un MacBook Air M2 (8 GB) fiecare dintre ele dureaza aproximativ 20-30 de minute.
- Pentru o verificare rapida se pune `QUICK_RUN = True` in celula de Setup.
- `03` ruleaza in cateva secunde: foloseste modelele din `modele/`, rezultatele din `rezultate/` si
  imaginile din `demo_imagini/`, care sunt deja in repository, deci demo-ul merge si fara sa rulezi
  01 si 02.

<details>
<summary><b>Pe Google Colab</b></summary>

1. Se deschide notebook-ul in Colab (File -> Open notebook -> GitHub -> `visual2103/computer_vision`).
2. Runtime -> Change runtime type -> GPU.
3. Pentru `03`, in prima celula se cloneaza repository-ul, ca sa existe folderele `modele/`,
   `rezultate/` si `demo_imagini/`:

   ```python
   !git clone https://github.com/visual2103/computer_vision.git
   %cd computer_vision
   ```

4. *Run all*.

</details>

<details>
<summary><b>Structura folderului</b></summary>

| fisier / folder | ce contine |
|---|---|
| `requirements.txt` | bibliotecile necesare |
| `data/` | seturile de date descarcate + cache-urile `.npz` (se creeaza automat, nu se pune pe GitHub) |
| `rezultate/` | metricile salvate in `.json` de notebook-urile 01 si 02 |
| `modele/` | modelele alese, salvate cu `torch.jit.trace` (pentru demo) |
| `figuri_*/` | toate graficele, gata de pus pe poster |
| `demo_imagini/` | cateva imagini de test pentru demo |
| `poster/` | posterul exportat din Canva |

</details>

## Limitari si directii viitoare

- [ ] un singur seed pe experiment, deci nu stim cat de mult variaza rezultatele intre rulari
- [ ] imaginile sunt redimensionate mic (64 / 128 px), se pierd detalii
- [ ] modelele nu stiu sa spuna "nu stiu": o imagine satelitara data modelului pentru radiografii
      primeste tot NORMAL sau PNEUMONIA, uneori cu incredere mare
- [ ] la radiografii trebuie verificat ce regiuni folosesc modelele (de exemplu cu Grad-CAM)
- [ ] testare pe radiografii din alte spitale

## Ce este preluat si de unde

<details>
<summary><b>Lista completa a surselor</b></summary>

| ce | sursa |
|---|---|
| setul EuroSAT | P. Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS 12(7), 2019; https://github.com/phelber/EuroSAT; https://huggingface.co/datasets/torchgeo/eurosat |
| setul de radiografii | D. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 172(5), 2018; Mendeley Data doi:10.17632/rscbjbr9sj.2; https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia; https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia |
| pasii de antrenare, sanity checks, regularizare, grila de transfer learning | Curs 7 Viziune Artificiala 2026-2027; CS231n *Neural Networks Part 3*, https://cs231n.github.io/neural-networks-3/ |
| structura notebook-urilor, metricile calculate prin numarare | notebook-urile de laborator VA-C04, VA-C05, VA-C06 |
| CNN in stil VGG (convolutii 3x3 suprapuse) | K. Simonyan, A. Zisserman, ICLR 2015 |
| Batch Normalization | S. Ioffe, C. Szegedy, ICML 2015 |
| Dropout | N. Srivastava et al., JMLR 15, 2014 |
| initializarea He | K. He et al., *Delving Deep into Rectifiers*, ICCV 2015 |
| Adam | D. Kingma, J. Ba, ICLR 2015 |
| ResNet-18 si ponderile preantrenate | K. He et al., CVPR 2016; https://pytorch.org/vision/stable/models.html |
| feature extraction vs. fine-tuning | https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html |
| ponderile "balanced" pe clase | https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html |
| indicele Youden (alegerea pragului) | W. J. Youden, *Index for rating diagnostic tests*, Cancer 3(1), 1950 |
| augmentarea afina pe batch | https://pytorch.org/docs/stable/generated/torch.nn.functional.affine_grid.html |
| decodarea JPEG cu `draft` | https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.draft |
| GPU Apple (`mps`) | https://pytorch.org/docs/stable/notes/mps.html |
| badge-urile din antet | https://shields.io |

Restul codului (impartirea datelor, functiile de antrenare si evaluare, experimentele, graficele,
demo-ul) este scris de noi.

</details>
