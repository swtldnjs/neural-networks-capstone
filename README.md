# Neural Networks: Mathematics Capstone

**Siwon Song** · Mathematics Capstone (MATH 498), University of Wisconsin–Superior · Spring 2023
Supervised by Dr. Josh Stangle.

A 25-page undergraduate paper that builds a neural network from first principles. It shows why a single-layer perceptron cannot solve XOR, how a multilayer perceptron can, and how backpropagation trains one. The derivation is worked by hand and then checked by training the network in code(Java).

## Paper

[Capstone_Paper_Siwon_Song.pdf](Capstone_Paper_Siwon_Song.pdf)

Presentation slides: [Capstone.pptx](Capstone.pptx) (29 slides, May 2023). GitHub does not preview .pptx files, so download the file to view it.

| Section | Content |
|---|---|
| 1. Introduction | Neural networks as function approximations |
| 2. Perceptron | Definition, and a proof by cases that a single-layer perceptron cannot represent XOR (Theorem 2.4, following Géron) |  
| 3. Multilayer Perceptron | Proof that an MLP can represent XOR (Theorem 3.3) |
| 4. How to Train an MLP | Backpropagation derived with the chain rule, the first update step computed by hand, and training results |
| 5. Applications | Image classification and AlphaGo Zero |

## Setup (Section 4)

- Network: 2 inputs → 2 hidden ReLU units → 1 sigmoid output
- Loss: mean squared error (MSE)
- Optimizer: stochastic gradient descent, learning rate η = 0.1
- Inputs presented in a fixed order: (0,0), (0,1), (1,0), (1,1)

## Results

| Updates | MSE |
|---:|---:|
| 1 | 0.2623 |
| 40 | 0.2547 |
| 400 | 0.2503 |
| 20,000 | **0.0005** |

Final outputs for (0,0), (0,1), (1,0), (1,1): **0.035, 0.984, 0.984, 0.014** (targets 0, 1, 1, 0).

## Code

The Java code is in [`Capstone_MLP_Java_recovered/`](Capstone_MLP_Java_recovered/). It was recovered in 2026 from the IntelliJ IDEA local history on the laptop used for the course, because the original project folder had been deleted. The files are unchanged from 2023.

| Path | What it is |
|---|---|
| `MoreLayer/src/MLP.java` | **The version that produced the results above.** Despite its name, it has one hidden layer (2-2-1). |
| `XOR_Scratch/src/MLP.java` | A batch variant that averages the four gradients before each step. Its output stays at 0.5, so it does not learn XOR. |
| `MLP_Scratch/src/MLP.java` | An earlier variant that draws the inputs at random. |
| `버전기록/` | 236 earlier saves from 2023-05-10 to 2023-05-16, named by save time ("버전기록" means "version history"). |
| `README.txt` | A recovery note written in 2026, in Korean. It is not part of the 2023 code. |

To run the version used in the paper (any recent JDK):

```bash
cd Capstone_MLP_Java_recovered/MoreLayer/src
javac MLP.java
java MLP | tail -n 3
```

Re-running it with OpenJDK 27 in December 2026 reproduces the paper's numbers:

- Before the first update: MSE 0.2623 (errors 0.25, 0.1461, 0.1770, 0.4761 for the four inputs)
- After 400 updates: MSE 0.2503
- After 19,999 updates: MSE 0.00048 (errors 0.0012, 0.0003, 0.0003, 0.0002)

The program prints the MSE before each update. So the paper's "1" row is the starting error, and the 0.2547 in the "40" row is the value printed after 36 updates.

## Notes (2026)

- **Uploaded in 2026.** Only typos were fixed. The content is unchanged from 2023.
- **Terminology:** the paper calls each single-example update an "epoch." In standard usage, 20,000 such updates are 5,000 epochs (passes over the four XOR inputs).
- **Errata:** Section 5 says image classifiers have 2–3 hidden layers. Modern convolutional networks typically have dozens to hundreds of layers.

## References

1. A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 2nd ed., O'Reilly, 2019.
2. M. Mazur, "A Step by Step Backpropagation Example," 2015.
