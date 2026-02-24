# Learning Probability Density Function using GAN (PyTorch)

## Objective

The objective of this assignment is to learn the probability density function (PDF) of a random variable using only data samples.

- No analytical form of the distribution is assumed.
- A Generative Adversarial Network (GAN) is used to approximate the unknown distribution.

This implementation is done using **PyTorch**.

---

## Dataset

**Dataset:** India Air Quality Dataset  
**File Used:** `data.csv`  
**Feature Used:** `no2` column (NO₂ concentration values)

### Preprocessing Steps

- Missing values were removed using `dropna()`
- Extreme outliers were removed by discarding values above the 99th percentile
- Only a single feature (NO₂) was used to focus purely on probability density learning

---

## Data Transformation

Each NO₂ value \( x \) is transformed using:

\[
z = x + a \sin(bx)
\]

where:

- \( r = 102303137 \) (University Roll Number)
- \( a = 0.5 (r \mod 7) \)
- \( b = 0.3 ((r \mod 5) + 1) \)

This nonlinear transformation increases the complexity of the distribution and makes density learning more challenging.

The transformed values are converted into a PyTorch tensor of shape `(N,1)`.

---

## GAN Architecture

A simple **1-Dimensional GAN** is implemented.

### Generator (G)
Linear(1 → 16)
ReLU
Linear(16 → 1)


- Input: Noise sampled from Normal(0,1)
- Output: Generated sample

### Discriminator (D)
Linear(1 → 16)
ReLU
Linear(16 → 1)
Sigmoid


- Input: Real or generated sample
- Output: Probability of being real

---

## Training Details

- **Framework:** PyTorch
- **Loss Function:** Binary Cross Entropy (BCELoss)
- **Optimizer:** Adam
- **Learning Rate:** 0.001
- **Batch Size:** 32
- **Epochs:** 2500
- **Noise Distribution:** Normal(0,1)

### Training Procedure

For each epoch:

1. Random batch sampled from real transformed data
2. Discriminator trained on:
   - Real samples (label = 1)
   - Fake samples from generator (label = 0)
3. Generator trained to fool the discriminator
4. Loss printed every 500 epochs

---

## Results

After training:

- 8000 new samples were generated using the trained generator
- Histogram-based density estimation was used
- Real and generated histograms were plotted together

plt.hist(real, density=True)
plt.hist(fake, density=True)

<img width="728" height="571" alt="image" src="https://github.com/user-attachments/assets/4bde8e16-d33e-42f6-9ce2-321b6ee7d27d" />


The generated distribution closely follows the real transformed distribution.

---

## Training Parameters

| Parameter        | Value  |
|-----------------|---------|
| Epochs          | 2500    |
| Batch Size      | 32      |
| Learning Rate   | 0.001   |
| Noise Samples   | 8000    |

---

## Observations

- Major modes of the distribution were captured successfully
- Generated distribution appears smoother than real data
- Initial training instability was observed
- Loss stabilized after several hundred epochs

---

## Conclusion

This project demonstrates that:

- GANs can learn probability density functions directly from data
- Even a simple 1D GAN with small networks can approximate complex nonlinear distributions
- PyTorch provides an efficient framework for adversarial training

The model successfully learned the transformed NO₂ distribution without assuming any parametric form.


