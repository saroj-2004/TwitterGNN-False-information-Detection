# Presentation Script

## Slide 1: Title Slide
Time: 0:00-0:45

Speaker Notes:
Good morning everyone. I am Satyam Lamsal, and along with my partner Saroj Rawal, we are excited to present our minor project titled False Information Detection on Social Media using a Bidirectional Graph Convolutional Network. We represent the Department of Electronics and Computer Engineering at Pulchowk Campus. In an era where a single tweet can move markets or spark social unrest, the ability to distinguish truth from fiction is not just a technical challenge—it is a social necessity.

---

## Slides 2-4: Background and Motivation
Time: 0:45-2:00

Speaker Notes:
Social media has become the primary source of information for billions of people, but it has a major weakness: false information spreads faster, wider, and deeper than the truth. Information travels instantly through shares and comments, but that speed often leads to panic, social instability, and political manipulation. Our motivation is simple: if we can detect rumors early, we can reduce the harm they cause. Human fact-checking alone cannot keep up with the huge volume of content generated every second, which is why AI-based detection is necessary.

---

## Slides 5-6: Problem Statement and Objectives
Time: 2:00-3:15

Speaker Notes:
Existing methods do not always achieve the ideal balance between accuracy, robustness, and computational efficiency. We identified three major limitations in current approaches. First, many models rely on heavy BERT encoders that require large computational resources and slow down training. Second, they often fail to fuse textual content with propagation behavior effectively. Third, alternative graph neural network methods remain underexplored for rumor detection. Our main objective is to implement and improve a Bidirectional Graph Convolutional Network that combines message content with propagation-path features for high-precision detection.

---

## Slide 7: Literature Review
Time: 3:15-4:00

Speaker Notes:
We are not starting from scratch. The field has evolved from traditional machine learning methods using basic classifiers to convolutional and recurrent neural networks that capture textual patterns. Later, BERT improved contextual understanding significantly. However, the current gold standard is graph neural networks because rumors are not just text; they are networks of relationships. GNNs allow us to model how users interact and how information flows through the network.

---

## Slides 8-10: Proposed Methodology
Time: 4:00-5:30

Speaker Notes:
Our methodology follows an 8-step pipeline. We begin with the Twitter15 and Twitter16 datasets. After data cleaning, we construct propagation graphs by analyzing the retweet and reply tree of each event. This means we do not only look at the tweet itself; we also study how the information spreads. At the same time, we use a pre-trained BERT model to extract semantic embeddings from the text. These two sources of information—the structure of propagation and the meaning of the content—are then passed into our Bidirectional GCN, which learns both top-down and bottom-up patterns.

---

## Slides 11-13: System Architecture
Time: 5:30-8:00

Speaker Notes:
This is the core of our system. It consists of three main modules. First, textual feature extraction uses BERT to convert social media posts and comments into numerical vectors. Second, propagation structure modeling uses a Bidirectional GCN. The top-down GCN captures how a rumor spreads from the source to other users, while the bottom-up GCN captures how users respond back toward the source. Third, feature fusion and detection use an attention mechanism to focus on the most important parts of the graph and text. Finally, an MLP classifier assigns the event to one of four categories: Non-Rumor, False Rumor, True Rumor, or Unverified Rumor.

---

## Slide 14: Dataset and Evaluation
Time: 8:00-8:45

Speaker Notes:
To evaluate our work, we use the benchmark Twitter15 and Twitter16 datasets, which contain 1,490 and 818 events respectively. We do not rely only on accuracy. We also measure precision, recall, and F1 score to ensure that the model performs reliably across all four rumor categories, especially in identifying harmful false rumors.

---

## Slides 15-16: Expected Outcomes
Time: 8:45-9:30

Speaker Notes:
At the end of this 8-week project, we expect to deliver a functional framework for end-to-end evaluation, improved accuracy compared to baseline models, reduced training time through architectural improvements, and a rigorous comparison with state-of-the-art methods.

---

## Slides 17-18: Project Timeline
Time: 9:30-9:50

Speaker Notes:
We have planned this project over 8 weeks. The initial research phase has been completed. We are currently in the implementation phase, where we are developing the model code. This will be followed by training and testing, and the project will conclude with final documentation and evaluation.

---

## Slides 19-20: Conclusion and Q&A
Time: 9:50-10:00

Speaker Notes:
In conclusion, our BGCN approach is not only about better mathematics; it is about understanding the structure of how information travels. Thank you for your time. We are now open to any questions.

---

# Q&A Support Notes

## Category 1: Motivation and Problem Rationale

### Q: Why is “Bidirectional” modeling necessary? Why not just use a standard GCN?
A: Information on social media is not a one-way process. A standard GCN mainly captures diffusion in one direction, while a bidirectional model captures both the flow from the source to the crowd and the response from the crowd back toward the source. This dual perspective is helpful for detecting rumors that may appear credible but receive strong community pushback.

### Q: You mentioned BERT is a heavy bottleneck. Why use it at all?
A: BERT provides strong contextual understanding, including slang and sarcasm, which older approaches often miss. Although it is resource-intensive, it improves the semantic representation of the text, while the graph network handles the relational structure efficiently.

---

## Category 2: Technical Architecture and Methodology

### Q: How does the attention mechanism work in the feature fusion module?
A: The attention mechanism acts like a filter. It assigns different weights to different features so that the model can decide which parts of the text or propagation structure are most important for a given event.

### Q: How do you construct a propagation graph from raw Twitter data?
A: We transform each event into a tree structure where the source post is the root and all replies or retweets become connected nodes. This allows us to analyze the spread of information as a network rather than as isolated text.

### Q: What is the role of the MLP at the end?
A: After the bidirectional graph model and attention module extract the key features, the MLP acts as the final decision layer and maps the combined representation into one of the four rumor categories.

---

## Category 3: Data and Evaluation

### Q: Why choose Twitter15 and Twitter16 instead of newer datasets?
A: These datasets are widely used benchmarks in rumor detection research. They are carefully labeled and contain the reply and retweet metadata needed to build propagation graphs, which newer datasets often lack due to API restrictions.

### Q: Why include “Unverified Rumor” as a class?
A: In real life, many claims are not immediately confirmed or debunked. Detecting unverified rumors is important for early warning systems because it helps moderators identify potentially harmful claims before they are officially labeled false.

### Q: How do you measure computational efficiency?
A: We evaluate efficiency by monitoring training time and resource demand. A successful model should be accurate while also being practical enough to run in real-world settings without excessive computing costs.

---

## Category 4: Challenges and Future Outlook

### Q: What is the biggest challenge in the 8-week timeline?
A: The main challenge is integrating a heavy transformer such as BERT with a complex graph-based model while preserving all important information during feature fusion.

### Q: How does the model support early detection?
A: Because it analyzes the structure of information spread, the model can identify suspicious patterns even before the text alone provides enough evidence. Rumors often spread in distinctive structural ways, and the graph model is designed to detect that early.
