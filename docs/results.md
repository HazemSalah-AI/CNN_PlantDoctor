# Evaluation report

The shipped MobileNetV2 checkpoint correctly classified **3,062 of 3,091** test images after an exact-duplicate audit. Tomato target spot and tomato early blight accounted for 20 of the 29 errors.

## Protocol

The [dataset inventory](classes.csv) covers 20,638 images across 15 classes. Stratification with seed 42 assigned 14,446 images to training, 3,096 to validation and 3,096 to testing. The split operates on image paths. The checkpoint selected by minimum validation loss came from stage 3, epoch 10. The measured validation loss of 0.039008 agrees with the checkpoint metadata.

| Checkpoint and partition | Images | Accuracy | Macro F1 | Cross-entropy |
| --- | ---: | ---: | ---: | ---: |
| Baseline, validation | 3,096 | 93.992% | 93.777% | 0.204362 |
| Fine-tuned, validation | 3,096 | 98.676% | 98.400% | 0.039008 |
| Fine-tuned, original test | 3,096 | 99.063% | 99.002% | 0.029946 |
| Fine-tuned, filtered test | 3,091 | 99.062% | 99.002% | 0.029994 |

Accuracy counts correct top predictions. Macro F1 averages the F1 scores of all 15 classes with equal weight. Both metrics include predictions below the app's warning threshold.

## Duplicate audit

SHA-256 identified 14 groups of byte-identical files across the collection. The filtered evaluation excludes any test image already present in training or validation and keeps the first occurrence of each remaining file. This removed four tomato late blight images and one healthy tomato image. All five had been classified correctly. Training and model selection used the original partitions.

Different photographs of the same physical leaf, recropped files and other near-duplicates may still cross partitions. A stronger evaluation would group photographs by leaf before training and include an independent field collection.

## Error analysis

On the filtered test split, the model missed 12 of 211 tomato target spot images. It predicted spider mite damage for five of those 12. It also missed eight of 150 tomato early blight images, including three labeled as target spot. The healthy potato class had only 23 examples, so its perfect recall has limited support.

### Filtered test results by class

| PlantVillage label | Precision | Recall | F1 | Images |
| --- | ---: | ---: | ---: | ---: |
| `Pepper___Bacterial_spot` | 1.00000 | 0.99329 | 0.99663 | 149 |
| `Pepper___healthy` | 0.99550 | 1.00000 | 0.99774 | 221 |
| `Potato___Early_blight` | 1.00000 | 1.00000 | 1.00000 | 150 |
| `Potato___healthy` | 1.00000 | 1.00000 | 1.00000 | 23 |
| `Potato___Late_blight` | 0.98684 | 1.00000 | 0.99338 | 150 |
| `Tomato___Bacterial_spot` | 0.99686 | 0.99373 | 0.99529 | 319 |
| `Tomato___Early_blight` | 0.97931 | 0.94667 | 0.96271 | 150 |
| `Tomato___healthy` | 0.99167 | 1.00000 | 0.99582 | 238 |
| `Tomato___Late_blight` | 0.99298 | 1.00000 | 0.99648 | 283 |
| `Tomato___Leaf_Mold` | 0.98611 | 0.99301 | 0.98955 | 143 |
| `Tomato___Septoria_leaf_spot` | 0.98519 | 1.00000 | 0.99254 | 266 |
| `Tomato___Spider_mites_Two_spotted_spider_mite` | 0.97638 | 0.98805 | 0.98218 | 251 |
| `Tomato___Target_Spot` | 0.97549 | 0.94313 | 0.95904 | 211 |
| `Tomato___Tomato_mosaic_virus` | 1.00000 | 0.98214 | 0.99099 | 56 |
| `Tomato___Tomato_YellowLeaf_Curl_Virus` | 0.99792 | 0.99792 | 0.99792 | 481 |

## Reproduction

See the [training guide](training.md) for the commands. The measurements used Python 3.11, PyTorch 2.6.0, torchvision 0.21.0, scikit-learn 1.9.1 and CUDA. The baseline figures refer to the original local checkpoint. The repository distributes only the fine-tuned weights.

Bundled checkpoint SHA-256

```text
c8787e03addb4090961808353b605c390a1073bcf78fbe9312f41023fa461b88
```
