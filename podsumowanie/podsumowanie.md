# Podsumowanie — MiniProjekt CV (Oxford-IIIT Pet)


**Uruchomienie frontendu:** z katalogu głównego projektu: `streamlit run src/frontend.py` (po `pip install -r requirements.txt`) i wybór folderu modelu.

---

## Pierwszy model (baseline)

Poniżej: wykresy wygenerowane z historii treningu (`outputs/model_1/metrics.json`) — **5 epok**, Adam, learning rate `0.001`, batch size `32`, obrazy `128×128`.

### Wykresy z treningu

**Wykres 1: Loss i accuracy**

![Loss i accuracy (train vs test) — epoki 1–5](./model_baseline_curves.png)

**Wykres 2: Macro precision / recall / F1**

![Macro precision, recall i F1 — epoki 1–5](./model_baseline_macro_metrics.png)

### Wyniki z frontendu (model_1)

- Final test accuracy: **6,62%**
- Best test accuracy: **6,62%**
- Final macro precision: **7,35%**
- Final macro recall: **6,74%**
- Final macro F1: **3,46%**

### Struktura sieci (`SimpleCNN`)

Wejście: tensor obrazu **3 × 128 × 128** (RGB po normalizacji).

| Blok | Warstwy | Wyjście przestrzenne (przy 128×128) |
|------|---------|-------------------------------------|
| 1 | `Conv2d(3→32, k=3, pad=1)` → `ReLU` → `MaxPool2d(2)` | 32 × 64 × 64 |
| 2 | `Conv2d(32→64, k=3, pad=1)` → `ReLU` → `MaxPool2d(2)` | 64 × 32 × 32 |
| 3 | `Conv2d(64→128, k=3, pad=1)` → `ReLU` → `AdaptiveAvgPool2d(1×1)` | 128 × 1 × 1 |
| Klasyfikator | `Flatten` → `Linear(128 → num_classes)` | wektor logitów (37 klas dla Oxford-IIIT Pet) |

**Schemat przepływu (uproszczony):**

```
RGB (3×128×128)
  → Conv+ReLU+Pool → (32×64×64)
  → Conv+ReLU+Pool → (64×32×32)
  → Conv+ReLU → AdaptiveAvgPool → (128)
  → Linear → logity (num_classes)
```

**Uwaga:** przy obecnym treningu accuracy na teście jest niskie (~6%) — model jest słaby względem zadania; kolejne eksperymenty (więcej epok, głębsza sieć, augmentacja, dropout/BatchNorm itd.) powinny to poprawić.

---
## Drugi model (model_2_bn_dropout)

Poniżej: wykresy wygenerowane z historii treningu (`outputs/model_2/metrics.json`) — **7 epok**, Adam, learning rate `0.001`, batch size `32`, obrazy `128×128`.

### Wykresy z treningu

**Wykres 1: Loss i accuracy**

![Loss i accuracy (train vs test) — model_2](./model_2_curves.png)

**Wykres 2: Macro precision / recall / F1**

![Macro precision, recall i F1 — model_2](./model_2_macro_metrics.png)

### Wyniki z frontendu (model_2)

- Final test accuracy: **11,91%**
- Best test accuracy: **11,91%**
- Final macro precision: **12,37%**
- Final macro recall: **11,93%**
- Final macro F1: **9,92%**

### Struktura sieci (`Model2BnDropoutCNN`)

To rozszerzenie baseline: głębsza część konwolucyjna + `BatchNorm` po konwolucjach + `Dropout(0.3)` przed klasyfikatorem.

| Blok | Warstwy | Wyjście przestrzenne (przy 128×128) |
|------|---------|-------------------------------------|
| 1 | `Conv2d(3→32)` → `BatchNorm2d` → `ReLU` → `Conv2d(32→32)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 32 × 64 × 64 |
| 2 | `Conv2d(32→64)` → `BatchNorm2d` → `ReLU` → `Conv2d(64→64)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 64 × 32 × 32 |
| 3 | `Conv2d(64→128)` → `BatchNorm2d` → `ReLU` → `AdaptiveAvgPool2d(1×1)` | 128 × 1 × 1 |
| Klasyfikator | `Flatten` → `Dropout(0.3)` → `Linear(128 → num_classes)` | wektor logitów (37 klas) |

**Wniosek po modelu 2:** wyraźna poprawa względem baseline (accuracy ~6,62% -> ~11,91% i macro F1 ~3,46% -> ~9,92%).

---
## Trzeci model (model_3_deep_aug)

Poniżej: wykresy wygenerowane z historii treningu (`outputs/model_3/metrics.json`) — **25 epok**, Adam, learning rate `0.001` ze **StepLR** (×0.5 co 10 epok), batch size `32`, obrazy **224×224**, **Data Augmentation** (RandomHorizontalFlip, RandomRotation(15), ColorJitter).

### Wykresy z treningu

**Wykres 1: Loss i accuracy**

![Loss i accuracy (train vs test) — model_3](./model_3_curves.png)

**Wykres 2: Macro precision / recall / F1**

![Macro precision, recall i F1 — model_3](./model_3_macro_metrics.png)

### Wyniki z frontendu (model_3)

- Final test accuracy: **20,69%**
- Best test accuracy: **20,69%**
- Final macro precision: **19,29%**
- Final macro recall: **20,84%**
- Final macro F1: **18,22%**

### Struktura sieci (`Model3DeepAugCNN`)

Znacznie głębsza sieć z większą liczbą filtrów (64→128→256), BatchNorm po każdej konwolucji, dwuwarstwowy klasyfikator z Dropout.

Wejście: tensor obrazu **3 × 224 × 224** (RGB po normalizacji + augmentacja na zbiorze treningowym).

| Blok | Warstwy | Wyjście przestrzenne (przy 224×224) |
|------|---------|-------------------------------------|
| 1 | `Conv2d(3→64)` → `BatchNorm2d` → `ReLU` → `Conv2d(64→64)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 64 × 112 × 112 |
| 2 | `Conv2d(64→128)` → `BatchNorm2d` → `ReLU` → `Conv2d(128→128)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 128 × 56 × 56 |
| 3 | `Conv2d(128→256)` → `BatchNorm2d` → `ReLU` → `Conv2d(256→256)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 256 × 28 × 28 |
| 4 | `Conv2d(256→256)` → `BatchNorm2d` → `ReLU` → `AdaptiveAvgPool2d(1×1)` | 256 × 1 × 1 |
| Klasyfikator | `Flatten` → `Dropout(0.5)` → `Linear(256→256)` → `ReLU` → `Dropout(0.3)` → `Linear(256→37)` | wektor logitów (37 klas) |

**Schemat przepływu (uproszczony):**

```
RGB (3×224×224) + augmentacja (flip, rotacja, kolor)
  → [Conv+BN+ReLU]×2 + Pool → (64×112×112)
  → [Conv+BN+ReLU]×2 + Pool → (128×56×56)
  → [Conv+BN+ReLU]×2 + Pool → (256×28×28)
  → Conv+BN+ReLU → AdaptiveAvgPool → (256)
  → Dropout(0.5) → FC(256) → ReLU → Dropout(0.3) → FC(37)
```

### Analiza per-class accuracy (top 5 / bottom 5)

**Najlepsze klasy:**

| Rasa | Accuracy |
|------|----------|
| Bombay | 59,1% |
| Newfoundland | 53,0% |
| Egyptian Mau | 51,5% |
| Birman | 51,0% |
| Samoyed | 47,0% |

**Najsłabsze klasy:**

| Rasa | Accuracy |
|------|----------|
| English Cocker Spaniel | 0,0% |
| American Pit Bull Terrier | 1,0% |
| Maine Coon | 2,0% |
| Boxer | 2,0% |
| Beagle | 3,0% |

**Wniosek po modelu 3:** kolejny duży skok (accuracy ~11,91% → ~20,69%, macro F1 ~9,92% → ~18,22%). Augmentacja danych, większy obraz (224px), głębsza sieć i więcej epok wyraźnie pomagają. Krzywe loss/accuracy wciąż nie osiągnęły plateau po 25 epokach — model nadal się uczy, co sugeruje potencjał dalszej poprawy z dłuższym treningiem. Różnica train/test accuracy jest niewielka (~22,6% vs ~20,7%), co oznacza, że model wciąż **underfituje** — pojemność sieci lub czas treningu nadal są niewystarczające.

---
## Czwarty model (model_4_wider)

Poniżej: wykresy wygenerowane z historii treningu (`outputs/model_4/metrics.json`) — **40 epok**, Adam, learning rate `0.001` z **CosineAnnealingLR** (eta_min=1e-5), **weight_decay=1e-4**, batch size `32`, obrazy **224×224**, **silna augmentacja** (RandomResizedCrop(224, scale=0.7–1.0), RandomHorizontalFlip, RandomRotation(20), ColorJitter z hue).

### Wykresy z treningu

**Wykres 1: Loss i accuracy**

![Loss i accuracy (train vs test) — model_4](./model_4_curves.png)

**Wykres 2: Macro precision / recall / F1**

![Macro precision, recall i F1 — model_4](./model_4_macro_metrics.png)

### Wyniki z frontendu (model_4)

- Final test accuracy: **29,22%**
- Best test accuracy: **29,22%**
- Final macro precision: **28,63%**
- Final macro recall: **29,33%**
- Final macro F1: **26,97%**

### Struktura sieci (`Model4WiderCNN`)

Najgłębsza i najszersza sieć w projekcie — 4 pełne bloki konwolucyjne (po 2 conv każdy) z filtrami do 512, BatchNorm, dwuwarstwowy klasyfikator z Dropout.

Wejście: tensor obrazu **3 × 224 × 224** (RGB po normalizacji + silna augmentacja na zbiorze treningowym).

| Blok | Warstwy | Wyjście przestrzenne (przy 224×224) |
|------|---------|-------------------------------------|
| 1 | `Conv2d(3→64)` → `BatchNorm2d` → `ReLU` → `Conv2d(64→64)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 64 × 112 × 112 |
| 2 | `Conv2d(64→128)` → `BatchNorm2d` → `ReLU` → `Conv2d(128→128)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 128 × 56 × 56 |
| 3 | `Conv2d(128→256)` → `BatchNorm2d` → `ReLU` → `Conv2d(256→256)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2)` | 256 × 28 × 28 |
| 4 | `Conv2d(256→512)` → `BatchNorm2d` → `ReLU` → `Conv2d(512→512)` → `BatchNorm2d` → `ReLU` → `AdaptiveAvgPool2d(1×1)` | 512 × 1 × 1 |
| Klasyfikator | `Flatten` → `Dropout(0.5)` → `Linear(512→512)` → `ReLU` → `Dropout(0.3)` → `Linear(512→37)` | wektor logitów (37 klas) |

**Schemat przepływu (uproszczony):**

```
RGB (3×224×224) + silna augmentacja (RandomResizedCrop, flip, rotacja 20°, kolor+hue)
  → [Conv+BN+ReLU]×2 + Pool → (64×112×112)
  → [Conv+BN+ReLU]×2 + Pool → (128×56×56)
  → [Conv+BN+ReLU]×2 + Pool → (256×28×28)
  → [Conv+BN+ReLU]×2 + AdaptiveAvgPool → (512)
  → Dropout(0.5) → FC(512) → ReLU → Dropout(0.3) → FC(37)
```

### Analiza per-class accuracy (top 5 / bottom 5)

**Najlepsze klasy:**

| Rasa | Accuracy |
|------|----------|
| Egyptian Mau | 78,4% |
| Bombay | 67,0% |
| Bengal | 60,0% |
| Samoyed | 57,0% |
| Sphynx | 52,0% |

**Najsłabsze klasy:**

| Rasa | Accuracy |
|------|----------|
| American Pit Bull Terrier | 2,0% |
| English Cocker Spaniel | 2,0% |
| Japanese Chin | 6,0% |
| Boxer | 6,1% |
| Havanese | 7,0% |

**Wniosek po modelu 4:** kolejna wyraźna poprawa (accuracy ~20,69% → ~29,22%, macro F1 ~18,22% → ~26,97%). Kluczowe zmiany to: szersza sieć (blok 512), CosineAnnealingLR (łagodniejsze krzywe niż StepLR w modelu 3), weight decay i silniejsza augmentacja z RandomResizedCrop. Krzywe wciąż nie w pełni się ustabilizowały, ale gap train/test rośnie (~30,1% vs ~29,2%) — model zaczyna się nasycać, choć jeszcze nie overfituje mocno. Najsłabsze klasy (American Pit Bull Terrier, English Cocker Spaniel) to rasy wizualnie podobne do innych — sieć CNN bez skip connections ma z nimi trudność.

---
## Wnioski końcowe

### Progresja wyników

| Model | Accuracy | Macro F1 | Kluczowa zmiana |
|-------|----------|----------|-----------------|
| model_1 (baseline) | 6,62% | 3,46% | — |
| model_2 (BN+Dropout) | 11,91% | 9,92% | BatchNorm + Dropout |
| model_3 (deep+aug) | 20,69% | 18,22% | głębsza sieć + augmentacja + 224px + więcej epok |
| model_4 (wider) | 29,22% | 26,97% | blok 512 + CosineAnnealingLR + weight decay + silna augmentacja |

### Co okazało się najlepsze?

- **Data Augmentation** — największy pojedynczy czynnik poprawy. RandomResizedCrop okazał się szczególnie skuteczny, bo zmusza model do rozpoznawania zwierząt z różnych perspektyw.
- **Zwiększanie pojemności sieci** (więcej filtrów: 32→64→128→256→512) — przy 37 klasach sieć potrzebuje dużo cech do rozróżniania podobnych ras.
- **CosineAnnealingLR** — łagodniejsze obniżanie learning rate daje stabilniejsze krzywe treningu niż StepLR.
- **Więcej epok** — przy każdym modelu krzywe sugerowały, że model nie dotarł do plateau; wydłużenie treningu zawsze pomagało.

### Co można jeszcze poprawić?

- **Transfer learning** (np. pretrained ResNet-18/50) — pozwoliłby wykorzystać cechy nauczone na ImageNet i znacząco podnieść accuracy (typowo >80% na tym datasecie).
- **Skip connections** (architektura ResNet-like) — obecna sieć ma problem z gradientami przy głębszych architekturach; residual connections mogłyby to rozwiązać.
- **Label smoothing** — pomogłoby z klasami, które są wizualnie niemal identyczne (np. American Pit Bull Terrier vs Staffordshire Bull Terrier).
- **Mixup / CutMix** — zaawansowana augmentacja, która poprawia generalizację bez zwiększania rozmiaru datasetu.

---
## Tabela wyników modeli / eksperymentów

| Nazwa / wersja | Co zmieniliśmy (krótko) | Final test accuracy | Best test accuracy | Uwagi |
|----------------|------------------------|---------------------|--------------------|-------|
| model_1 (baseline) | `SimpleCNN`, 5 epok, Adam lr=0.001, batch 32, 128×128, trainval/test | **6,62%** | **6,62%** | macro P/R/F1: 7,35% / 6,74% / 3,46% |
| model_2_bn_dropout | głębsza sieć + BatchNorm + Dropout(0.3), 7 epok, 128×128 | **11,91%** | **11,91%** | macro P/R/F1: 12,37% / 11,93% / 9,92% |
| model_3_deep_aug | głębsza sieć (64→128→256) + BN + Dropout + augmentacja + 224px + StepLR, 25 epok | **20,69%** | **20,69%** | macro P/R/F1: 19,29% / 20,84% / 18,22% |
| model_4_wider | szersza sieć (→512) + silna augmentacja + CosineAnnealingLR + weight_decay, 40 epok | **29,22%** | **29,22%** | macro P/R/F1: 28,63% / 29,33% / 26,97% |

*Wartości modeli z `outputs/model_x/metrics.json`: ostatnia pozycja `test_acc` = final; `max(test_acc)` = best. Macro metryki z `final_test_metrics` oraz z frontendu Streamlit.*
