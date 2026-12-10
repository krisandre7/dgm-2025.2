# Hyperspectral Melanoma Synthetic Image Generation

This repository implements the generative and classification pipeline described in **“From Scarce Data to Synthetic Hyperspectra: Generative AI for Hyperspectral Melanoma Research.”**

The supported software scope is:

- **FastGAN** for unconditional hyperspectral image generation
- **CycleGAN** for unpaired RGB-to-HSI translation
- **DenseNet201** for melanoma versus dysplastic-nevi classification

Legacy VAE, SHS-GAN, WGAN, segmentation, and MNIST implementations were removed during code refactoring.

## Abstract

Hyperspectral imaging (HSI) combines lesion morphology with wavelength-dependent spectral information beyond conventional RGB dermoscopy. Hyperspectral deep learning in dermatology remains limited by the scarcity of large public datasets.

This work uses generative models to create a synthetic hyperspectral skin-lesion dataset from the Hyperspectral Dermoscopy Dataset. The dataset used in the paper’s preprocessing and training procedures contains 330 biopsy-validated images: 85 melanoma, 175 dysplastic-nevus, and 70 other-lesion cases. Each image has 16 spectral bands from 465 to 630 nm.

The paper’s abstract also reports 260 images, corresponding to the 85 melanoma and 175 dysplastic-nevus cases; this is a subset description, while the methods section uses all 330 source images during preprocessing. The discrepancy should be resolved before publication.

FastGAN was trained separately for melanoma and dysplastic-nevus generation and produced 1,000 synthetic cubes: 500 melanoma and 500 nevi. CycleGAN was evaluated for unpaired RGB-to-HSI translation and produced spectrally plausible melanoma images. Generated FastGAN and CycleGAN images were then tested for usefulness in DenseNet201 classification.

## Dataset and Preprocessing

The source data is stored and accessed through the data modules in `src/data_modules/`. Dataset files are not modified by this repository.

The preprocessing procedure consists of:

1. Convert each 16-channel HSI cube into a false-RGB representation by averaging the spectral bands and replicating the result across three channels.
2. Use LabelMe and SAM 2 to propose and refine skin-lesion boundaries.
3. Apply a bounding box expanded by 50% in each direction to preserve the lesion and surrounding healthy skin.
4. Crop the original 16-channel HSI cube.
5. Resize each crop to 256 x 256 pixels for generation or 224 x 224 pixels for classification.
6. Normalize the hyperspectral channels.

The crop and mask workflow is primarily a dataset-preparation step. It is not required during normal FastGAN, CycleGAN, or DenseNet201 training after the cropped data has already been created.

### Normalization

The paper uses percentile-based min-max normalization:

- The 2nd and 98th percentile values are computed across the hyperspectral dataset.
- Classification uses values in `[0, 1]`.
- GAN training uses values in `[-1, 1]`.
- Augmentation is applied before normalization.

## Experimental Protocol

### Data Splits

- Generation realism: 70% training, 15% validation, and 15% test.
- Classification usability: five-fold cross-validation.
- No test-set samples are used to train the generative models used in a classification fold.
- Each classification fold uses its own generative-model training and synthetic dataset, preventing test information from leaking through generated samples.

### FastGAN

FastGAN generates from a random noise vector. It does not provide conditional generation in this paper, so separate generators were trained for melanoma and dysplastic nevus.

Adaptations for HSI include:

- 16-channel generator and discriminator inputs
- 256-dimensional latent vector
- 256 x 256 image size
- Batch size of 32
- AdamW optimizer
- Learning rate of 0.0002
- Auto-encoding and perceptual regularization
- A 16-channel InceptionV3 adaptation for FID calculation

The repository generated 1,000 synthetic FastGAN samples for the paper:

- 500 melanoma
- 500 nevi

### CycleGAN

CycleGAN learns unpaired RGB-to-HSI translation and does not require aligned RGB-HSI pairs.

The paper uses:

- Cropped melanoma data from MILK10K as the RGB domain
- Cropped HSI melanoma data as the HSI domain
- 256 x 256 RGB/HSI images
- Batch size of 30
- Learning rate of 0.0002
- Adversarial losses plus cycle-consistency constraints

### Realism Metrics

Synthetic images were assessed with:

| Metric | Purpose | Better |
|---|---|---:|
| SAM | Spectral angular similarity | Lower |
| SSIM | Spatial structural similarity | Higher |
| PSNR | Pixel-level reconstruction fidelity | Higher |
| FID | Distribution similarity and diversity | Lower |

Because InceptionV3 expects three RGB channels, its first convolutional layer was adapted to 16 HSI channels.

## Paper Results

The paper reports the following generation and classification results:

| Model | Conditional | SAM | SSIM | PSNR | FID | F1 |
|---|---|---:|---:|---:|---:|---:|
| Real | — | 0.000 | 1.000 | inf | — | 0.593 |
| FastGAN | No | 0.191 | 0.638 | 13.540 | 138.068 | 0.629 |
| CycleGAN | Yes | 0.240 | 0.672 | 16.221 | 159.962 | 0.636 |

Key findings:

- CycleGAN reproduced finer spatial details and obtained better SSIM and PSNR.
- FastGAN produced more diverse feature-space coverage and obtained the lower FID and better spectral agreement.
- FastGAN achieved SAM 0.191 compared with CycleGAN SAM 0.240.
- Adding FastGAN synthetic melanoma samples improved F1 from 0.593 to 0.629.
- Adding CycleGAN synthetic melanoma samples improved F1 to 0.636.

These results suggest that synthetic hyperspectral samples can improve downstream melanoma classification, but further validation is required across acquisition systems and populations.

### DenseNet201 Classification

DenseNet201 was selected because dense connections act as regularization for limited-data training.

Classification setup:

- Binary melanoma versus dysplastic-nevus prediction
- 16-channel adaptation of the first convolution
- Pretrained ImageNet initialization
- Frozen convolutional backbone
- One trainable linear classification layer
- 224 x 224 input size
- Batch size of 8
- Learning rate of 1e-5
- Cross-entropy loss
- AdamW optimizer
- Five-fold cross-validation

For the paper’s FastGAN usability experiment:

- Real-only training is compared with real plus synthetic melanoma training.
- Synthetic melanoma samples balance the melanoma training class.
- The balanced synthetic experiment reported F1 0.629.
- The real-only baseline reported F1 0.593.

## Logical Code Flow

```mermaid
flowchart TD
    A[src/main.py] --> B[CustomLightningCLI]
    B --> C[Load default, data, and model YAML]
    C --> D{Selected model}

    D -->|FastGAN| E[HSIDermoscopyDataModule]
    E --> F[Load 16-channel cropped HSI data]
    F --> G[Create train, validation, and test splits]
    G --> H[Apply HSI augmentation and normalization]
    H --> I[FastGANModule]
    I --> J[Generate melanoma or nevus HSI cubes]

    D -->|CycleGAN| K[JointRGBHSIDataModule]
    K --> L[Load paired dataloaders for unpaired RGB and HSI domains]
    L --> M[CycleGANModule]
    M --> N[Generate HSI from RGB and reconstruct the cycle]

    D -->|DenseNet201| O[HSIDermoscopyDataModule]
    O --> P[Load real and optional synthetic HSI data]
    P --> Q[DenseNet201 with 16-channel input]
    Q --> R[Melanoma versus dysplastic-nevus logits]

    J --> S[Generation metrics: SAM, SSIM, PSNR, FID]
    N --> S
    R --> T[Classification metrics: F1, precision, recall, specificity]
    S --> U[Save checkpoints and generated samples]
    T --> U
    U --> V[Optional synthetic-data classifier evaluation]
```

## Training

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure W&B credentials:

```bash
wandb login
```

### FastGAN

```bash
python src/main.py fit \
  -c configs/data/hsi_dermoscopy_croppedv2.yaml \
  -c configs/model/hsi_fastgan.yaml
```

### CycleGAN

```bash
python src/main.py fit \
  -c configs/data/joint_rgb_hsi_dermoscopy.yaml \
  -c configs/model/hsi_cycle_gan.yaml
```

### DenseNet201

Real-data baseline:

```bash
python src/main.py fit \
  -c configs/data/hsi_dermoscopy_croppedv2.yaml \
  -c configs/model/hsi_classifier_densenet201_best.yaml
```

Synthetic or mixed classification variants:

```bash
python src/main.py fit \
  -c configs/data/hsi_dermoscopy_train-synth.yaml \
  -c configs/model/hsi_classifier_densenet201_best.yaml
```

```bash
python src/main.py fit \
  -c configs/data/hsi_dermoscopy_mixed-train03.yaml \
  -c configs/model/hsi_classifier_densenet201_best.yaml
```

## Validation and Testing

```bash
python src/main.py validate \
  -c RUN_CONFIG.yaml \
  --ckpt_path CHECKPOINT.ckpt
```

```bash
python src/main.py test \
  -c RUN_CONFIG.yaml \
  --ckpt_path CHECKPOINT.ckpt
```

## Output Locations

- Generated and logged runs: `logs/hypersynth/`
- Saved model checkpoints: `checkpoints/`
- Exported RGB/HSI datasets: `export/`
- Inception embeddings: `embeddings_inception/`
- Paper figures and visualization assets: `images/`

## Limitations

- The source HSI dataset is small and has limited biological and acquisition diversity.
- FID values depend on the adapted 16-channel InceptionV3 implementation and should not be compared directly with RGB-only FID studies.
- CycleGAN can preserve spatial detail but does not guarantee spectral correctness.
- Synthetic samples can improve controlled validation experiments but are not a substitute for real independent test data.
- Results currently come from a single hyperspectral dermoscopy dataset and need cross-system, cross-population validation.

## Conclusion

FastGAN and CycleGAN both produced plausible synthetic hyperspectral melanocytic lesions from a limited dataset. CycleGAN achieved stronger spatial fidelity, while FastGAN achieved stronger spectral agreement and lower FID. Adding synthetic images improved melanoma-classification F1 in the paper’s experiments: 0.593 for the real-only baseline, 0.629 with FastGAN, and 0.636 with CycleGAN.

Synthetic hyperspectral data is therefore promising for data augmentation, but it should complement rather than replace real HSI samples. The implementation is intended as a reproducible starting point for hyperspectral skin-lesion synthesis and downstream classifier evaluation.
