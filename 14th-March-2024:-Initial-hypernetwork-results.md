# Motivation

We want to investigate a hypernetwork approach for pressure trace prediction given laser parameters. This is essentially fancy interpolation between pressure traces in the input space. It could be used as a surrogate model for pressure traces, and in future we would like to investigate incorporating uncertainty in these pressure trace predictions, perhaps through a bootstrap or a probabilistic hypernetwork.

# Method

The hyper-network is a small fully-connected architecture which predicts the weights of a second network (the hypo-network). The hyper-network takes 3 laser parameters as input (radial position, streamwise position, and energy). The hypo-network takes a single input, time, and predicts pressure at that time. The hypo-network does not have any trainable weights of it's own. The hyper-network weights are trained via Adam optimisation using 70% of the experimental data (134 runs) downsampled to 25 pressure observations per run. At present we conduct full-batch gradient descent.

# Results

Using sine activations (with the uniform initial weight distribution) this approach does not converge. On the other hand, good results were obtained using elu activations. In order to start understanding why this is the case, I have plotted some diagnostics from training these two approaches:

| Sine      | Elu |
| ----------- | ----------- |
| ![siren_predictions_omega30](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/86900cb2-c5ec-468f-b3e2-c1fdeedbc001)| ![elu_predictions](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/f705439f-620c-4d9f-98f9-432c83fa91a9)|
| ![siren_loss_omega30](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/9b117bd0-f9d2-4b19-98c6-6dce3565979c)  |     ![elu_loss_omega30](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/18674a88-e3ec-4221-9750-bcded5c5323a)   |
|  ![siren_error_vs_position](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/f1248da8-af61-4741-a6bd-052f52813b4c) |    ![elu_error_vs_position](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/fbfd70c9-235f-4bea-8df6-ad6f4a4b8856)    |
| ![siren_hyper_activations_omega30](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/1a6d3106-3065-4249-beb9-0e7fc71f6f9c)  |   ![elu_hyper_activations](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/881c35e7-a878-43bf-ad6c-b812dcdbfb15)     |
|  ![siren_hypo_activations_omega30](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/939702fb-94b2-421c-819a-0cfe48c784e5) |     ![elu_hypo_activations](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/b133726f-ce7c-4fdb-b767-e29ac8480145)   |
|   |        |


Note:
- The activation plots show the distribution of activation values at the input and output to each layer, plotted every 100 optimisation steps for 1000 steps total. The blue represents the distribution at the start of training, and pink at the end.
- It is still not clear why the sine activations fail to converge. Initially the hypo-network activations are close to zero, and smaller than $\pi$, similar to the regime in the paper.


## K-NN comparison

As one possible baseline, here are the results of k-NN regression using k=1,2. This approach is less effective. Other baselines could include direct prediction of p given t and chi, and polynomial interpolation.

![knn_1](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/6e9ae089-e07e-4904-84b2-939dd4c47200)
![knn_2](https://github.com/murraycutforth/hypernetwork_psaap/assets/11088372/7d205a75-3929-4f17-b122-e59c0ae15c87)












# Other notes

- It is probably redundant to predict dense weight matrices (since the hypernetwork weight matrices are small) and so instead we can predict LoRA-style low-rank approximations to the weight matrices with the hypernetwork to reduce the number of trainable parameters.
- Another regularisation idea which is possible here, is to penalise large dp/dt gradients.
