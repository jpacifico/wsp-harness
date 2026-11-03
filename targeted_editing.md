# How a targeted edit works

This note explains what Astra does during the `edit` step of the pipeline (see [README.md](README.md)). The method comes from the MIT CSAIL blog post [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

## In short

The weights do change, but not as in training. In fine-tuning, an algorithm adjusts all the weights a little, from examples, through gradients. Here, Astra **computes a few precise changes itself**, from what it understands of the network, and writes them as a small formula. It is closer to surgery than to retraining.

## The basic idea: directions in the residual stream

In Chocolatine (Qwen3-4B), each token is represented by a vector of 2560 numbers. This vector goes through the 36 layers, and each layer adds its contribution to it: this is the "residual stream".

Many behaviors turn out to correspond to a **direction** in this space, that is, a vector `d` of 2560 numbers. For example: "I am writing in English", or "I am looping". The stronger the projection of the residual stream onto `d`, the more the behavior is present.

The MLP of a layer writes into this stream through its `down_proj` matrix, of shape [2560, 9728]. Each of its 9728 columns is what one neuron adds to the stream when it fires.

## The steps, concretely

1. **Observe.** Astra has the model answer (`wsp run`) and spots the faulty answers, for example those that switch to English halfway through.

2. **Locate.** With `wsp trace --mode tokens`, it records the activations token by token, on texts that stay in French and on texts that switch. The mean difference between the two gives a candidate direction `d`. It then looks at which layers, and which `down_proj` columns, write the most along this direction. If the signal is concentrated in a few layers, that is a good sign: the problem is localized.

3. **Edit.** The classic edit removes the direction:

   ```
   W' = W − d · (dᵀ W)
   ```

   Each column `w_j` loses its component along `d`. Afterwards, this MLP can no longer push the stream along this direction, and the rest of what it writes is untouched. In the blog post (experiment 8, on Qwen3.5-0.8B), Astra did this on only 64 columns per layer, in two layers: 131,072 weights, or 0.016% of the model. MATH-500 went from 7.9% to 48.1%.

   In the pipeline, an edit is a small Python file applied with `wsp apply`:

   ```python
   import torch
   DESCRIPTION = "Remove one direction from the MLP output of layer 15"
   def edit(W):
       name = "model.layers.15.mlp.down_proj.weight"   # shape [hidden, intermediate]
       w = W[name]
       d = torch.load("/content/wsp/artifacts/direction.pt")   # vector [hidden], norm 1
       W[name] = w - torch.outer(d, d @ w)
   ```

   Other moves are possible:
   - dampening an attention head, by scaling its columns in `o_proj`;
   - turning off or reducing a few neurons;
   - strengthening a direction instead of removing it.

4. **Measure, keep or undo.** Astra runs the model again on its criterion prompts and on its control prompts. If the edit does not help, or if the control set degrades, it runs `wsp undo`. It has 35 model runs for this loop.

## What it can do, and what it cannot

- **It works for a blockage**: the model knows how to do it, but a parasitic mechanism prevents it. A loop, or a drift towards English or Chinese in long answers, falls into this category. Removing the mechanism frees the existing capability.
- **It does not work for a gap.** The blog post's negative result on Gemma 3 270M shows it: a missing capability cannot be added. If the model makes grammar mistakes because it never learned well, there is nothing to "unblock". This is why the audit classifies each criterion as a blockage, a gap or unknown.
- **The main risk is side effects.** The "English" direction may also be used when someone speaks English to the model. Removing it could push the model to answer English questions in French. This is exactly what the 10 English prompts of the language test check (`eval-language` step).

## Compared with fine-tuning

| | Fine-tuning | Targeted edit |
|---|---|---|
| How | Gradient computed on examples | Formula written by Astra after analysis |
| Weights touched | Almost all of them, a little | A tiny fraction, chosen on purpose |
| Readability | Hard to say what changed | A few lines of Python one can read |
| Going back | Start again from the checkpoint | `wsp undo`, exact |
| Can add a capability | Yes | No: it can only remove a blockage |
