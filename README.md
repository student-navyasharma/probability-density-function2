# probability-density-function2
Learning Probability Density Functions using Data Only (GAN Based)
1. Objective

The objective of this assignment is to learn an unknown probability density function (PDF) of a transformed random variable using a Generative Adversarial Network (GAN).

The GAN learns the distribution only from samples without assuming any parametric form such as Gaussian or Exponential.

2. Dataset

Dataset: India Air Quality Dataset

Feature used: NO₂ concentration

Source: Kaggle India Air Quality Data

The model extracts the NO₂ column automatically after dataset upload in Google Colab.

3. Step-1: Transformation

Each NO₂ value 
𝑥
x is transformed into:
z=x+ar​sin(br​x)

Where:

ar​=0.5(rmod7)
br​=0.3(rmod5+1)

This produces a nonlinear transformed variable 
𝑧
z whose PDF is unknown.

4. Step-2: PDF Estimation using GAN

The GAN is trained only using samples of 
𝑧
z.

Generator

Input: Gaussian noise 
𝑁
(
0
,
1
)
N(0,1)

Dense(32) + ReLU

Dense(64) + ReLU

Dense(1)

Discriminator

Dense(64) + LeakyReLU

Dense(32) + LeakyReLU

Dense(1) + Sigmoid

Loss Function: Binary Cross Entropy

Optimizer: Adam

Training: 5000 epochs

The discriminator distinguishes between:

Real samples (z)

Fake samples generated from noise

The generator learns to approximate the true data distribution.

5. Step-3: PDF Approximation

After training:

10,000 samples are generated from the generator.

Kernel Density Estimation (KDE) is applied.

The estimated PDF is plotted.

The generated PDF is compared with the real histogram.

6. Observations
Mode Coverage

The generator captures the main modes of the transformed distribution.

Training Stability

Training remains stable without severe mode collapse.

Quality of Generated Distribution

The KDE plot closely follows the real distribution, indicating successful implicit PDF learning.

7. How to Run

Open Google Colab.

Run the provided Python code.

Upload the dataset CSV file when prompted.

The model trains automatically.

Final PDF plot will be displayed.

8. Conclusion

This assignment demonstrates that GANs can learn an unknown probability distribution purely from data samples without any analytical knowledge of the PDF.

The generator implicitly models the density, and KDE provides a smooth approximation of the learned distribution.
