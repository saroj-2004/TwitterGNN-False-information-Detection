# ICP-BGCN Learning Playbook (Detailed + Theory Tutorials)

You know linear and logistic regression. This playbook starts from there and builds up to BERT, GCNs, and the full ICP-BGCN model in this repo. It is structured as a gentle, complete tutorial with small exercises.


## How to use this playbook
- Read each stage in order.
- Do the tiny exercises. They are short and force understanding.
- Only move on when you can explain the checkpoint in your own words.

Estimated total time: 2-4 weeks if you study 1-2 hours per day.


# Stage 0: Orientation (0.5-1 day)
Goal: know what this project does and how files connect.

### Big picture
This model predicts whether a Twitter thread is a rumor. It uses two kinds of signals:
- Text meaning (from BERT embeddings)
- How the conversation spreads (a graph of replies)

### What each file does
- README.md: project overview, commands
- data/README.txt: dataset format
- data_loader.py: parsing + BERT + dataset
- model.py: GCN and ICP-BGCN model definition
- trainer.py: training loop, metrics, cross-validation
- main.py: menu-driven launcher that puts everything together

Checkpoint:
- You can explain the data flow from raw files -> BERT -> GCN -> prediction.


# Stage 1: From Regression to Neural Nets (2-3 days)
Goal: bridge your knowledge to deep learning.

## Tutorial 1.1: Linear regression refresher
- Model: y = w^T x + b
- Loss: mean squared error
- Training: choose w and b to minimize loss

Exercise:
- Write a 2D example with x = [2, 3], w = [1, 4], b = 1. Compute y.

## Tutorial 1.2: Logistic regression refresher
- Model: p = sigmoid(w^T x + b)
- Loss: binary cross-entropy
- Prediction: if p > 0.5, predict class 1

Exercise:
- For z = 2, compute sigmoid(z).
- If the label is 1, what should happen to the loss as z increases?

## Tutorial 1.3: Multi-class classification
- Replace sigmoid with softmax
- Softmax outputs a probability per class

Softmax:
- p_i = exp(z_i) / sum_j exp(z_j)

Cross-entropy:
- L = -log(p_true_class)

Exercise:
- For z = [2, 1, 0], compute softmax roughly. Which class is most likely?

## Tutorial 1.4: Neural networks
- Stack multiple linear layers
- Add a non-linearity (ReLU)

ReLU:
- ReLU(z) = max(0, z)

Checkpoint:
- You can explain why we need a non-linearity to model complex data.


# Stage 2: Text to Numbers (BERT Embeddings) (2-3 days)
Goal: understand how text becomes vectors.

## Tutorial 2.1: Why embeddings
- ML models only work on numbers.
- We convert text into vectors that capture meaning.

## Tutorial 2.2: What BERT does
- BERT reads a sequence of tokens.
- It returns a vector for each token.
- The [CLS] token vector summarizes the whole sentence.

In this repo:
- Each tweet becomes a 768-dimensional vector.
- That vector is the node feature in the graph.

Exercise:
- If you have 10 tweets, and each embedding is 768-dim, what is the shape of the matrix?

Checkpoint:
- You can explain what the [CLS] vector is and why it is used.


# Stage 3: Graphs and Adjacency Matrices (2-3 days)
Goal: understand how reply trees become math.

## Tutorial 3.1: Graphs
- Nodes: tweets in a thread
- Edges: reply relationships

## Tutorial 3.2: Adjacency matrix
- A is N x N
- A[i, j] = 1 if i -> j

Example (3 nodes):
- 0 is source, 1 and 2 are replies to 0
- A =
  [ [0, 1, 1],
    [0, 0, 0],
    [0, 0, 0] ]

Exercise:
- If node 2 replies to node 1, what changes in A?

## Tutorial 3.3: Two directions
- Top-down: source to replies
- Bottom-up: replies to source
- Bottom-up adjacency is A^T

Checkpoint:
- You can explain why both directions matter in rumor detection.


# Stage 4: GCN Theory (3-5 days)
Goal: understand the math behind graph convolution.

## Tutorial 4.1: Neighbor averaging idea
- Each node updates itself using its neighbors
- Similar to how in regression we use features of x

## Tutorial 4.2: Self-loops
- Add identity: A~ = A + I
- This lets nodes keep their own information

## Tutorial 4.3: Normalization
- Degree matrix D has D[i, i] = sum_j A~[i, j]
- Normalized adjacency:
  A_norm = D^-1/2 * A~ * D^-1/2

## Tutorial 4.4: One GCN layer
- H = ReLU(A_norm X W)
- X: node features (BERT vectors)
- W: learnable weights
- H: updated node features

Exercise:
- If X is (N, 768) and W is (768, 64), what is the shape of H?

Checkpoint:
- You can describe each term in H = ReLU(A_norm X W).


# Stage 5: BiGCN and DropEdge (2-3 days)
Goal: understand the propagation model in this repo.

## Tutorial 5.1: Two directions
- Top-down models how rumors spread from source
- Bottom-up models how replies influence the source
- The model runs both and combines them

## Tutorial 5.2: Two GCN layers per direction
- Layer 1 mixes neighbors
- Layer 2 mixes again to capture 2-hop context

## Tutorial 5.3: Root feature injection
- The source tweet (node 0) is special
- Its features are concatenated into every node representation

## Tutorial 5.4: DropEdge
- Randomly removes edges during training
- Helps avoid overfitting

Checkpoint:
- You can explain why DropEdge is like a graph version of dropout.


# Stage 6: ICP-BGCN Fusion + Classification (2-3 days)
Goal: connect graph features and text features.

## Tutorial 6.1: Propagation features
- BiGCN outputs hp (graph propagation vector)

## Tutorial 6.2: Source semantics
- S = embedding of the source tweet

## Tutorial 6.3: Fusion
- F = concat(hp, S)
- F is fed to a classifier

## Tutorial 6.4: Final prediction
- Linear layer -> logits -> softmax
- Cross-entropy loss

Checkpoint:
- You can explain why using both hp and S might beat using only one of them.


# Stage 7: Training and Evaluation (2-3 days)
Goal: understand how training is done in this repo.

## Tutorial 7.1: Training loop
- Forward pass
- Compute loss
- Backward pass
- Update weights

## Tutorial 7.2: Metrics
- Accuracy: overall correctness
- F1 per class: handles imbalance
- Macro-F1: average of class F1

## Tutorial 7.3: Cross-validation
- 5 folds for robustness
- Train 4 folds, validate 1 fold
- Repeat 5 times

Exercise:
- If each fold has 200 samples, how many total samples are used across all folds?

Checkpoint:
- You can explain why cross-validation is used instead of a single split.


# Stage 8: End-to-End Run (1-2 days)
Goal: run the pipeline and interpret results.

Steps:
1) Install dependencies from requirements.txt
2) Run: python main.py
3) Choose Twitter15 or Twitter16 from the menu
4) Find the printed Accuracy and Macro-F1

Mini experiments:
- Choose the Custom settings menu option and change hidden_dim (e.g., 32, 64, 128)
- Choose the Custom settings menu option and change drop_edge (e.g., 0.0, 0.2, 0.4)
- Choose the Custom settings menu option and change dropout (e.g., 0.2, 0.5)

Checkpoint:
- You can describe how one hyperparameter affects results.


# File-by-file study plan (detailed)

## data_loader.py
What to learn:
- How labels are mapped to integers
- How tree files become edges
- How BERT embeddings are computed and cached
- How padding and masks work

Study order:
1) LABEL_STR_TO_INT and CLASS_NAMES
2) RumorEvent class
3) _parse_label_file
4) _parse_tree_file
5) load_dataset
6) compute_bert_embeddings
7) RumorDataset
8) make_loaders

Micro exercises:
- Print the number of posts and edges in one event.
- Verify that adj_bu is the transpose of adj_td.

## model.py
What to learn:
- DropEdge implementation
- Graph normalization math
- GCNLayer logic
- BiGCN and root feature injection
- ICPBGCN fusion and classifier

Micro exercises:
- Add a debug print of tensor shapes in BiGCN (temporary)
- Confirm that hp has shape (B, 2*(out_dim+hidden_dim))

## trainer.py
What to learn:
- Epoch loop structure
- Early stopping logic
- Metric computation
- Cross-validation aggregation

Micro exercises:
- Locate where Macro-F1 is computed
- Explain what no_improve_count does

## main.py
What to learn:
- CLI argument handling
- Device selection
- End-to-end data flow

Micro exercises:
- Change default batch size and observe training time change


# Theory Tutorials (standalone mini-lessons)
These lessons explain the theory used in the repo. Do these if you want a deeper understanding.

## Theory A: From Softmax to Cross-Entropy
1) Softmax turns logits into probabilities.
2) Cross-entropy penalizes low probability on the true class.
3) Minimizing cross-entropy increases correct class probability.

Practice:
- If the true class prob is 0.9, loss is small.
- If true class prob is 0.1, loss is large.

## Theory B: Why normalize adjacency
1) Without normalization, high-degree nodes dominate.
2) Normalization keeps scales stable during training.
3) D^-1/2 * A~ * D^-1/2 balances contributions.

## Theory C: Why two directions in BiGCN
1) Rumor spread is asymmetric (source -> replies).
2) Replies also provide evidence that can refute or confirm.
3) Two directions capture both patterns.

## Theory D: Why use BERT embeddings
1) Bag-of-words misses context.
2) BERT captures deeper semantic meaning.
3) A single [CLS] vector is a compact sentence summary.


# Capstone tasks (pick one)
1) Remove DropEdge and compare results
2) Remove bottom-up direction and compare results
3) Replace BERT with random embeddings and see performance drop


# Suggested next step
If you want, I can turn this playbook into day-by-day lessons with quizzes and coding tasks.
