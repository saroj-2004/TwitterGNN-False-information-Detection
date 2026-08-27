import { useState } from 'react'

const STEPS = [
  {
    icon: '🐦', name: 'Source Tweet', desc: 'Raw text',
    detail: 'The original source post text from Twitter16. Only the source has text — reply nodes carry no text in this dataset.',
  },
  {
    icon: '🤗', name: 'Twitter-RoBERTa', desc: 'cardiffnlp',
    detail: 'The source tweet is tokenised and encoded by cardiffnlp/twitter-roberta-base (768-dim). Mean-pooled over attention-masked tokens for robust sentence representation.',
  },
  {
    icon: '📐', name: '768-D Semantic', desc: 'Mean pooling',
    detail: 'Attention-masked mean pooling over the last hidden state produces a 768-dimensional semantic vector representing the source post content.',
  },
  {
    icon: '🌳', name: 'Propagation Tree', desc: 'Node features',
    detail: '16-dimensional per-node structural/temporal features: log-time, depth, out-degree, subtree size, response delay, inter-arrival gap, user repetition, etc.',
  },
  {
    icon: '⬆️', name: 'Top-Down GCN/GAT', desc: 'TD pass',
    detail: '3-layer top-down HYBRID (ASAG) message passing: each node aggregates information from its parent nodes, propagating the source signal down the tree.',
  },
  {
    icon: '⬇️', name: 'Bottom-Up GCN/GAT', desc: 'BU pass',
    detail: '3-layer bottom-up HYBRID message passing: leaf replies propagate their structural signal upward to the root, capturing overall response patterns.',
  },
  {
    icon: '⚡', name: 'ASAG Fusion', desc: 'Adaptive gate',
    detail: 'Adaptive Structural-Attentional Gate (ASAG): a per-node learned gate g∈(0,1) blends GCN structure (g→0) and GAT attention (g→1) based on node context.',
  },
  {
    icon: '🔀', name: 'Cross-Attention', desc: 'Content+Graph',
    detail: 'Gated cross-attention fuses the propagation representation (2×128-D) with the RoBERTa content representation (768-D→256-D). Global cascade stats (12-D) are appended.',
  },
  {
    icon: '🎯', name: '4-Class Output', desc: 'Softmax',
    detail: 'MLP classifier produces logits for: Non-Rumor, False Rumor, True Rumor, Unverified. Softmax converts to probabilities.',
  },
]

export default function ModelPipeline({ activeStep }) {
  const [hoveredStep, setHoveredStep] = useState(null)

  return (
    <div>
      <div className="pipeline-scroll">
        <div className="pipeline-track">
          {STEPS.map((step, i) => {
            const isActive = i === activeStep
            const isHovered = i === hoveredStep
            return (
              <>
                <div
                  key={step.name}
                  className={`pipeline-step ${isActive ? 'animated' : ''}`}
                  onMouseEnter={() => setHoveredStep(i)}
                  onMouseLeave={() => setHoveredStep(null)}
                  style={{ opacity: activeStep >= 0 && !isActive ? 0.5 : 1 }}
                >
                  <div className="step-icon">{step.icon}</div>
                  <div className="step-name">{step.name}</div>
                  <div className="step-desc">{step.desc}</div>
                  {isHovered && (
                    <div className="step-tooltip">{step.detail}</div>
                  )}
                </div>
                {i < STEPS.length - 1 && (
                  <div key={`arrow-${i}`} className="pipeline-arrow">→</div>
                )}
              </>
            )
          })}
        </div>
      </div>
      <div style={{ fontSize: '0.68rem', color: '#475569', marginTop: '0.5rem', textAlign: 'center' }}>
        Hover each stage for details · Stages pulse during active inference
      </div>
    </div>
  )
}
