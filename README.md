# Physics-Informed Convolutional Networks for Image Reconstruction in Electrical Impedance Tomography (EIT)

This repository contains the implementation of **Physics-Informed Convolutional Networks (PICN)** applied to the forward problem of **Electrical Impedance Tomography (EIT)**. This project was developed as a final project for AI 222 (Spring 2024).

## Project Overview

Electrical Impedance Tomography (EIT) is a non-invasive imaging technique that reconstructs the internal conductivity distribution of a subject based on surface voltage measurements. Traditional numerical methods (like Finite Element Method - FEM) and standard Physics-Informed Neural Networks (PINNs) often face challenges such as high computational costs or slow convergence.

This research applies the **PICN architecture** to solve the EIT forward problem. Unlike standard PINNs, PICN leverages the grid-like structure of convolutional layers and uses finite-difference kernels to estimate spatial derivatives, leading to faster convergence and better capture of high-frequency components.

### Key Features
- **Physics-Informed Architecture**: Directly incorporates the governing Laplace equation ($\nabla \cdot (\sigma \nabla \phi) = 0$) into the neural network loss function.
- **PICN Framework**: Utilizes deconvolutional layers for upsampling and convolutional layers with predefined finite-difference kernels ($u_x, u_y, u_{xx}, u_{yy}, \Delta u$) for derivative estimation.
- **Multi-Scenario Simulation**: Evaluates performance across uniform and piecewise (circular anomaly) conductivity distributions.
- **Quantitative Benchmark**: Results are validated against Finite Element Method (FEM) simulations generated using FreeFEM++.

## Methodology

The PICN model approximates the electric potential field $\phi(x,y)$ by minimizing a composite loss function:
$$L = k_G L_G + k_B L_B$$
Where:
- $L_G$ is the **Governing Equation Loss** (PDE residual).
- $L_B$ is the **Boundary Condition Loss** (Neumann boundary conditions).

### Architecture Detail
1. **Input**: A uniform scalar field.
2. **Field Generation**: A deconvolutional layer upsamples the input to a $104 \times 104$ grid, followed by a $3 \times 3$ convolutional layer to refine the potential field $\phi$.
3. **Differential Fields**: Pre-trained convolutional filters (kernels) compute the gradients and Laplacian of the generated field to calculate the PDE residual.

## Repository Structure

- `PICN_for_EIT.ipynb`: The main Jupyter notebook containing the implementation, training loop, and visualization of results.
- `AI-222-PICN-paper.tex`: The LaTeX source for the research paper detailing the study.
- `AI-222-PICN-presentation.tex`: The LaTeX source for the project presentation slides.

## Requirements

The project is implemented in Python using TensorFlow/Keras. To run the notebook, you will need:
- Python 3.x
- TensorFlow 2.x
- NumPy
- SciPy
- Matplotlib
- scikit-image

## Results

Numerical experiments demonstrate that PICN achieves high fidelity in reconstructing electric potentials. For a 1-circle conductivity anomaly scenario (using $\Delta = 0.005$), the model achieved:
- **SSIM**: 0.9109
- **MSE**: 0.0244
- **PSNR**: 147.97 dB

The study found that a balanced weighting of governing and boundary losses ($k_G = k_B = 0.5$) yields the most stable and accurate reconstructions.

## Authors

- **Margaret Esther Cruz** - University of the Philippines Diliman
- **James Benedict Janda** - University of the Philippines Diliman

## Acknowledgments

This work builds upon the PICN framework introduced by Shi et al. in *"Physics-informed ConvNet: A streamlined enhancement of existing CNN-based deep learning techniques for scientific computing"*.
