<div align="center">

# CNN de la zero vs. transfer learning in doua domenii

**Clasificarea imaginilor medicale (radiografii toracice) si satelitare (EuroSAT)**

<img src="poster/poster.png" alt="Posterul temei" width="900">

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
| descarcat de pe | Hugging Face Hub: `torchgeo/eurosat` | Hugging Face Hub: `hf-vision/chest-xray-pneumonia` (aceeasi impartire ca pe Kaggle) |
| imagini | 27.000, 64x64, 3 canale | 5.856, dimensiuni variabile, 1 canal |
| clase | 10, echilibrate | 2, dezechilibrate (~1 normal : 3 pneumonie) |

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

## Limitari si directii viitoare

- [ ] un singur seed pe experiment, deci nu stim cat de mult variaza rezultatele intre rulari
- [ ] imaginile sunt redimensionate mic (64 / 128 px), se pierd detalii
- [ ] modelele nu stiu sa spuna "nu stiu": o imagine satelitara data modelului pentru radiografii
      primeste tot NORMAL sau PNEUMONIA, uneori cu incredere mare
- [ ] la radiografii trebuie verificat ce regiuni folosesc modelele (de exemplu cu Grad-CAM)
- [ ] testare pe radiografii din alte spitale
