# DualDiT: A Conditional Dual-Output Diffusion Transformer for Joint Image and Segmentation Mask Generation

<p float="left">
  <img src="x8000_grid.png" width="35%" />
  <img src="x8000_grid_mask.png" width="35%" />
</p>

## Description
We propose DualDiT, a conditional dual-output Diffusion Transformer designed to jointly synthesise OCT B-scans of rodent retinas along with their corresponding segmentation masks for the upper retinal cell layer (URCL). DualDiT encodes both images and masks into a shared latent space using a pretrained variational autoencoder. It then concatenates these latent representations and performs conditional diffusion over the resulting joint latent tensor. DualDiT demonstrates that transformer-based diffusion models can effectively learn the joint distribution of OCT images and segmentation masks, producing realistic and structurally consistent synthetic pairs, highlighting its potential as a data augmentation strategy for annotation-scarce medical imaging applications.

---

## Usage

### 1. Clone the repository

```bash
git clone https://github.com/cvblab/DualDiT

```

### 2. Install dependencies

Make sure you have Python 3.8+ installed. Then run:

```bash
pip install -r requirements.txt
```


### 3. Run the code

To train the model, run the following command in the terminal:

```bash
apt-get update && apt-get install -y libgl1 && pip uninstall -y opencv && pip install -r requirements.txt && ls -l ../data && ls -l ../results && python train.py --model dualdit
```
You can also train other available architectures:
```bash
python train.py --model ddpm
```
```bash
python train.py --model ldm
```
Make sure you configure `train.py` or individual scripts with the correct paths to your data and model files.

Once trained, you can run `sample_dit.py` to generate synthetic samples.

## Acknowledgements

This repository is mainly based on [StableDiffusion-PyTorch](https://github.com/explainingai-code/StableDiffusion-PyTorch) code base. We sincerely thank prior authors on this topic for their code base.

## Citation

*A DOI or final citation will be added once the article is officially published.*


