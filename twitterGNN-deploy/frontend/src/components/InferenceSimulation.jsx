import { useState } from 'react'

const STAGES_DATA = [
  {
    id: 'source',
    step: 0,
    icon: '🐦',
    name: 'Source Tweet',
    sub: 'Raw Text Input',
    detail: 'Raw text of the rumour claim extracted from the root Twitter post.',
  },
  {
    id: 'roberta',
    step: 1,
    icon: '🤗',
    name: 'Twitter-RoBERTa',
    sub: 'cardiffnlp/twitter-roberta-base',
    detail: 'Domain-pretrained 12-layer Transformer extracting contextual token representations.',
  },
  {
    id: 'embed',
    step: 2,
    icon: '📐',
    name: '768-D Semantic Vector',
    sub: 'Attention-Masked Mean Pooling',
    detail: 'Non-padding token embeddings averaged into a dense 768-dimensional content embedding.',
  },
  {
    id: 'tree',
    step: 3,
    icon: '🕸️',
    name: 'Propagation Tree',
    sub: 'Adjacency & Hierarchy',
    detail: 'Directed parent-child structure parsed into Top-Down (A_td) and Bottom-Up (A_bu) sparse matrices.',
  },
  {
    id: 'features',
    step: 4,
    icon: '⏱️',
    name: 'Node Features (16-D)',
    sub: 'Structural & Timing Vector',
    detail: '16 features per node (depth, post delay, degree, subtree size, arrival gap, repeat ratio).',
  },
  {
    id: 'td',
    step: 5,
    icon: '⬇️',
    name: 'Top-Down GCN+GAT',
    sub: 'Root → Cascade Leaves',
    detail: '3-layer Top-Down message passing propagates root claim authority and sentiment down retweet paths.',
  },
  {
    id: 'bu',
    step: 6,
    icon: '⬆️',
    name: 'Bottom-Up GCN+GAT',
    sub: 'Leaves → Source Root',
    detail: '3-layer Bottom-Up message passing aggregates crowd reactions and subtree consensus back to root.',
  },
  {
    id: 'asag',
    step: 7,
    icon: '⚡',
    name: 'ASAG Adaptive Fusion',
    sub: 'g · GAT + (1 - g) · GCN',
    detail: 'Adaptive Structural-Attentional Gate balances GCN degree smoothing with GAT attention focus per node.',
  },
  {
    id: 'fusion',
    step: 8,
    icon: '🔀',
    name: 'Cross-Attention + Global Features',
    sub: 'Prop (256-D) ⊗ Content (256-D) ⊕ Global (12-D)',
    detail: 'Gated cross-attention fuses propagation representation with RoBERTa text and 12 cascade-level metrics.',
  },
  {
    id: 'clf',
    step: 9,
    icon: '🎯',
    name: '4-Class Classifier Head',
    sub: 'Non-Rumor · False · True · Unverified',
    detail: 'MLP projection with LayerNorm and GELU outputs logits, converted to probabilities via Softmax.',
  }
]

export default function InferenceSimulation({ activeStep, isAnalyzing, result }) {
  const [hoveredId, setHoveredId] = useState(null)

  const isDone = (step) => (result && !isAnalyzing) || (activeStep > step)
  const isActive = (step) => activeStep === step

  const renderCard = (st, customWidth = null) => {
    const done = isDone(st.step)
    const active = isActive(st.step)
    const isHovered = hoveredId === st.id

    return (
      <div
        key={st.id}
        className={`flow-card ${active ? 'active' : ''} ${done ? 'done' : ''}`}
        style={customWidth ? { minWidth: customWidth } : {}}
        onMouseEnter={() => setHoveredId(st.id)}
        onMouseLeave={() => setHoveredId(null)}
      >
        <div className="flow-icon">{st.icon}</div>
        <div className="flow-name">{st.name}</div>
        <div className="flow-sub">{st.sub}</div>
        {done && <span className="flow-check">✓</span>}

        {isHovered && (
          <div className="flow-floating-tooltip">
            {st.detail}
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="sim-flow-center-container">
      <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', textAlign: 'center', marginBottom: '0.6rem' }}>
        Interactive GNN architecture simulation · Stages illuminate in real time during inference
      </div>

      {/* Row 1: Content (Source -> RoBERTa -> 768-D) */}
      <div className="flow-row">
        {renderCard(STAGES_DATA[0])}
        <span className="flow-arrow-h">→</span>
        {renderCard(STAGES_DATA[1])}
        <span className="flow-arrow-h">→</span>
        {renderCard(STAGES_DATA[2])}
      </div>

      <div className="flow-arrow-v">↓</div>

      {/* Row 2: Graph (Tree -> Node Features) */}
      <div className="flow-row">
        {renderCard(STAGES_DATA[3], '190px')}
        <span className="flow-arrow-h">→</span>
        {renderCard(STAGES_DATA[4], '190px')}
      </div>

      <div className="flow-arrow-v">↓</div>

      {/* Row 3: Parallel Message Passing (TD + BU) */}
      <div className="flow-row">
        {renderCard(STAGES_DATA[5], '190px')}
        <span className="flow-plus">+</span>
        {renderCard(STAGES_DATA[6], '190px')}
      </div>

      <div className="flow-arrow-v">↓</div>

      {/* Row 4: ASAG Adaptive Fusion */}
      <div className="flow-row">
        {renderCard(STAGES_DATA[7], '300px')}
      </div>

      <div className="flow-arrow-v">↓</div>

      {/* Row 5: Cross-Attention + Global */}
      <div className="flow-row">
        {renderCard(STAGES_DATA[8], '360px')}
      </div>

      <div className="flow-arrow-v">↓</div>

      {/* Row 6: 4-Class Classifier Head */}
      <div className="flow-row">
        {renderCard(STAGES_DATA[9], '280px')}
      </div>
    </div>
  )
}