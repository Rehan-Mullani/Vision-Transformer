# Vision Transformer for MNIST

## Overview

This project implements a Vision Transformer (ViT) in PyTorch for
classifying handwritten digits from the MNIST dataset.

The model divides each 28 × 28 grayscale image into non-overlapping
patches, converts the patches into embeddings, adds a learnable
classification token and positional embeddings, and processes the
resulting sequence with Transformer encoder blocks. The classification
token is then used to predict one of the 10 digit classes.

## Model configuration

The current implementation uses:

  Setting                                Value
  ---------------------------- ---------------
  Dataset                                MNIST
  Image size                           28 × 28
  Input channels                             1
  Patch size                             7 × 7
  Number of patches                         16
  Embedding dimension                       64
  Attention heads                            4
  Transformer encoder blocks                 4
  MLP hidden dimension                     128
  Batch size                                64
  Learning rate                          0.001
  Epochs                                     5
  Optimizer                               Adam
  Loss function                  Cross-entropy

## Requirements

-   Python 3
-   PyTorch
-   Torchvision

Install the required packages:

``` bash
pip install torch torchvision
```

## Dataset

The script uses `torchvision.datasets.MNIST`.

-   The training split is downloaded automatically into the `./data`
    directory.
-   The test split is used as the validation/evaluation dataset.
-   Images are converted to tensors using `transforms.ToTensor()`.

An internet connection is required the first time the dataset is
downloaded.

## Run

Save the Python file as `Vision_Transformer.py`, then run:

``` bash
python Vision_Transformer.py
```

The script automatically selects CUDA when available; otherwise, it runs
on the CPU.

## Training and evaluation

During training, the script prints the average training loss and
training accuracy after each epoch. After training, it evaluates the
model on the MNIST test split and prints the validation accuracy.

## Main components

-   `PatchEmbedding`: Converts each image into a sequence of patch
    embeddings using a convolution whose kernel size and stride equal
    the patch size.
-   `TransformerEncoder`: Applies layer normalization, multi-head
    self-attention, residual connections, and an MLP.
-   `MLPHead`: Normalizes the classification-token representation and
    maps it to 10 class scores.
-   `VisionTransformer`: Combines patch embeddings, a learnable class
    token, positional embeddings, Transformer blocks, and the
    classification head.

## Notes

-   The model is trained from randomly initialized parameters; no
    pretrained weights are loaded.
-   The script runs for 5 epochs with the hyperparameters defined near
    the beginning of the file.
-   The reported validation accuracy is produced by the script at
    runtime; no fixed accuracy is assumed here.
