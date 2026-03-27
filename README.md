# Practical Session — Simplified EvolveGCN

## Context

This practical session is designed for students in Metz to introduce dynamic graph neural networks using a simplified version of EvolveGCN.

The goal is to understand how graph models can evolve over time instead of using fixed parameters.

---

## Model

In a standard GCN:
H = A_hat X W

In EvolveGCN:
W_t = GRU(W_{t-1})

At each time step:
1. Update weights W_t
2. Apply GCN:
   H_t = A_hat_t X_t W_t

---

## Simplification

This implementation is simplified for teaching purposes:

- Uses a standard GRUCell instead of the matrix-GRU from the paper
- Only implements the O variant (no node-driven updates)
- Does not include TopK summarization

It captures the main idea but is not fully faithful to the original model.


---

## Task

You are given a sequence of graph snapshots

Objective:
- Learn node embeddings over time
- Perform a node-level prediction task (e.g., classification)

---

## Data

The dataset consists of:
- A temporal graph (sequence of adjacency matrices)
- Node features for each time step

Each snapshot represents the system at a given time.

---

## Important note on features

Some features may have been constructed using information that is temporally close to, or overlaps with, the prediction target.

This means there may be some degree of information leakage.

You should think about:
- Whether features are strictly causal
- How this might affect performance
- How to redesign features to avoid leakage

---

## Expected work

- Understand the model and code
- Train the model on the provided data
- Evaluate performance
- Reflect on temporal modeling and feature design

---

## Takeaway

EvolveGCN models dynamic graphs by evolving the GCN parameters over time.
