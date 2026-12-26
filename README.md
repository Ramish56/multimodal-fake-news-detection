# Evidence-Sensitive Multimodal Fake News Detection

This project explores whether combining news text and images can help with fake news classification.

Instead of treating the headline and image as two completely separate inputs, I experimented with learning features from both and then using a model to combine them. I also tried different architectures and training approaches to see which worked better.

The project is built using PyTorch and the Fakeddit dataset. Everything, from preprocessing to training and evaluation, is currently implemented in a Google Colab notebook.

## What the project does

- Classifies news posts into REAL and FAKE categories.
- Extracts features from text and images using separate CNN-based encoders.
- Combines both modalities using a trainable evidence-sensitive gating mechanism.
- Experiments with learning relationships between text and image pairs.
- Uses modality dropout and text transformations during training.
- Compares multiple models instead of evaluating only one architecture.
- Includes an evidence-quality head that estimates whether the model's prediction is likely to be correct.
- Supports an abstention mechanism, where the model can decline to make a prediction when its estimated reliability is below a threshold.

## Model architecture

I implemented a custom architecture called `EvidenceSensitiveNet`.

The model has a few main components:

**1. Text encoder**

Uses an embedding layer followed by 1D CNN layers with different kernel sizes to extract features from headlines and optional article text.

**2. Image encoder**

A custom CNN extracts visual features from the input image. The network is trained from scratch without pretrained weights.

**3. Cross-modal relationship learner**

Combines the text and image representations using concatenation, absolute difference and element-wise multiplication. An MLP then learns a representation from these combined features.

**4. Evidence-sensitive fusion**

A trainable gating mechanism assigns weights to the text and image representations before they are passed to the classifier.

**5. Classification and reliability heads**

The classification head predicts REAL or FAKE. A separate evidence-quality head estimates the likelihood that the model's prediction is correct. The system can abstain from predictions below a validation-selected threshold.

## Experiments

I trained and compared six configurations:

- Text-only CNN
- Image-only CNN
- Simple multimodal concatenation
- Gated multimodal model
- Full proposed model
- Full model without the relationship objective (ablation)

The full model also uses image-swapped training pairs, modality dropout and text-transformation consistency training.

## Results

The following results are from my QUICK-mode experiment, using 800 held-out test examples per model.

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| Text-only CNN | 77.63% | 75.43% | 87.42% |
| Image-only CNN | 59.63% | 37.35% | 60.93% |
| Multimodal concatenation | 77.88% | 76.54% | 86.28% |
| Gated multimodal | 78.63% | 76.79% | 87.81% |
| **Full proposed model** | **79.38%** | **79.10%** | **88.10%** |
| Without relationship objective | 75.50% | 75.40% | 86.82% |

The full model achieved the best overall results in this experiment. Removing the relationship objective also reduced performance, although further experiments with different seeds and larger datasets would be needed to establish whether this difference is consistent.

## Additional evaluation

Apart from the main classification results, I also experimented with:

- Missing-modality evaluation (text only, image only and text + image).
- Image-swap stress testing.
- Text transformation consistency.
- Confusion matrices and training-loss comparisons.
- Temperature scaling and calibration.
- Bootstrap confidence intervals.
- Prediction abstention based on an estimated reliability score.

One limitation I found was that the auxiliary text-image pairing task performed close to chance in this run. This means the pairing score should not be treated as a reliable signal yet.

## Dataset

This project uses [Fakeddit](https://github.com/entitize/Fakeddit).

The notebook uses the multimodal version of the dataset and its official train, validation and test splits.

The QUICK configuration uses up to:
- 4,000 training examples
- 800 validation examples
- 800 test examples

The notebook checks the dataset files, cleans the data, validates labels and filters unavailable or invalid images before training.

## Tech stack

- Python
- PyTorch
- NumPy and Pandas
- Scikit-learn
- PIL
- Matplotlib
- Google Colab

## Running the project

1. Open the notebook in Google Colab.
2. Download the required Fakeddit TSV files from the official dataset repository.
3. Place the files in the expected dataset directory (`/content/fakeddit_data`).
4. Make sure the image data is available locally or allow the notebook to download images.
5. Run the notebook from top to bottom.

The default configuration is `QUICK`. There is also a `FULL` configuration for larger experiments, which requires considerably more data and compute.

## Limitations

This project is an experiment in multimodal classification, not a fact-checking tool.

Fakeddit uses distant-supervision labels derived from subreddit categories. These labels do not represent independent verification of the factual accuracy of every post.

A text-image mismatch does not prove that a news claim is false. Similarly, the evidence-quality score estimates the model's prediction reliability, not the truth of a claim.

The current experiment also uses a single training seed and a relatively small QUICK-mode test set. More experiments are needed before drawing broader conclusions.

## Future improvements

- Train and evaluate on larger dataset splits.
- Repeat experiments with multiple random seeds.
- Improve cross-modal relationship learning.
- Explore stronger image and text encoders.
- Test generalisation on other fake news datasets.
- Build a simple interface for testing new text and image inputs.

