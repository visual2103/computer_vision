# Tema de studiu Viziune Artificiala 2026-2027

**Clasificarea imaginilor medicale (radiografii toracice) si satelitare (EuroSAT) cu CNN:
antrenare de la zero vs. transfer learning**

Tema din Cursul 7: alegem doua seturi de imagini din domenii diferite si proiectam, implementam,
evaluam si optimizam un model de viziune artificiala studiat la curs (aici: retele neuronale
convolutionale) pe ambele.

## Structura

| fisier / folder | ce contine |
|---|---|
| `01_eurosat_cnn.ipynb` | domeniul 1, imagini satelitare: date, CNN de la zero, ablatii, ResNet-18, evaluare, optimizari de cod |
| `02_radiografii_cnn.ipynb` | domeniul 2, radiografii toracice: aceeasi structura + split pe pacienti, ponderi pe clase, ROC/AUC, prag |
| `03_comparatie_si_demo.ipynb` | comparatia celor doua domenii, graficele pentru poster si demo-ul live |
| `requirements.txt` | bibliotecile necesare |
| `data/` | seturile de date descarcate + cache-urile `.npz` (se creeaza automat, nu se pune pe GitHub) |
| `rezultate/` | metricile salvate in `.json` de notebook-urile 01 si 02 |
| `modele/` | modelele alese, salvate cu `torch.jit.trace` (pentru demo) |
| `figuri_*/` | toate graficele, gata de pus pe poster |
| `demo_imagini/` | cateva imagini de test pentru demo |

## Cum se ruleaza

```bash
pip install -r requirements.txt
jupyter notebook
```

Ordinea: `01` -> `02` -> `03`. Primele doua descarca singure datele la prima rulare (~94 MB EuroSAT,
~1.2 GB radiografii) si ponderile ResNet-18 (~45 MB). Pe un MacBook Air M2 (8 GB) fiecare dintre
primele doua notebook-uri dureaza aproximativ 20-30 de minute; `03` ruleaza in cateva secunde.
Pentru o verificare rapida se pune `QUICK_RUN = True` in celula de Setup.

Pe Google Colab: se incarca notebook-ul, se alege un runtime cu GPU si *Run all*. Notebook-ul 03 are
nevoie de folderele `rezultate/`, `modele/` si `demo_imagini/` create de 01 si 02.

## Rezultate pe scurt (setul de test)

| | EuroSAT (satelitar) | Radiografii (medical) |
|---|---|---|
| CNN baseline (E1), macro F1 | 0.939 | 0.627 |
| CNN optimizat (E3), macro F1 | 0.957 | **0.819** |
| ResNet-18 inghetat, macro F1 | 0.911 | 0.795 (AUC 0.949) |
| ResNet-18 fine-tuning complet, macro F1 | **0.980** | 0.814 |
| modelul ales dupa validare | ResNet-18 fine-tuning | ResNet-18 complet |

Pe EuroSAT, transfer learning-ul cu fine-tuning complet castiga clar. Pe radiografii, augmentarea si
ponderile pe clase conteaza mai mult decat modelul. Acolo validarea (macro F1 ~0.97) este mult mai
optimista decat testul oficial (~0.82), iar aproape toate greselile sunt radiografii normale
clasificate ca pneumonie. Detaliile, limitarile si graficele sunt in notebook-uri si in `figuri_*/`.
Valorile pot varia putin la o noua rulare pe GPU.

## Seturile de date

| | EuroSAT (RGB) | Chest X-Ray Images (Pneumonia) |
|---|---|---|
| domeniu | imagini satelitare (Sentinel-2) | imagini medicale (radiografii pediatrice) |
| sursa folosita | Hugging Face Hub: `torchgeo/eurosat` | Hugging Face Hub: `hf-vision/chest-xray-pneumonia` (aceeasi impartire ca pe Kaggle) |
| imagini | 27.000, 64x64, 3 canale | 5.856, dimensiuni variabile, 1 canal |
| clase | 10, echilibrate | 2, dezechilibrate (~1 normal : 3 pneumonie) |
| articol | Helber et al., IEEE JSTARS 2019 | Kermany et al., Cell 2018 |

## Ce este preluat si de unde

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

Restul codului (impartirea datelor, functiile de antrenare si evaluare, experimentele, graficele,
demo-ul) este scris de noi.
