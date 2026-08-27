const PRED_COLORS = {
  'Non-Rumor': '#10b981',
  'False Rumor': '#f43f5e',
  'True Rumor': '#38bdf8',
  'Unverified': '#f59e0b',
}

export default function AnalysisSummary({ result, onReplay }) {
  if (!result) return null

  const isMatch = result.prediction === result.ground_truth_label
  const predColor = PRED_COLORS[result.prediction] || '#38bdf8'
  const gtColor = PRED_COLORS[result.ground_truth_label] || '#94a3b8'
  const stats = result.statistics || {}

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
      <div className="summary-strip">
        {/* Event ID */}
        <div className="summary-card-cell">
          <div className="summary-card-cell-label">Event Target</div>
          <div className="summary-card-cell-val" style={{ color: 'var(--sky)', fontSize: '0.85rem' }}>
            {result.event_id}
          </div>
        </div>

        {/* Prediction */}
        <div className="summary-card-cell">
          <div className="summary-card-cell-label">GNN Prediction</div>
          <div className="summary-card-cell-val" style={{ color: predColor }}>
            {result.prediction} <span style={{ fontSize: '0.75rem', opacity: 0.8 }}>({(result.confidence * 100).toFixed(1)}%)</span>
          </div>
        </div>

        {/* Reference Label */}
        <div className="summary-card-cell">
          <div className="summary-card-cell-label">Dataset Reference</div>
          <div className="summary-card-cell-val" style={{ color: gtColor }}>
            {result.ground_truth_label}
            <span style={{
              marginLeft: '0.4rem',
              fontSize: '0.65rem',
              color: isMatch ? '#10b981' : '#f43f5e',
              background: isMatch ? 'rgba(16, 185, 129, 0.12)' : 'rgba(244, 63, 94, 0.12)',
              padding: '0.1rem 0.35rem',
              borderRadius: '4px'
            }}>
              {isMatch ? '✓ Match' : '✗ Mismatch'}
            </span>
          </div>
        </div>

        {/* Topology */}
        <div className="summary-card-cell">
          <div className="summary-card-cell-label">Cascade Topology</div>
          <div className="summary-card-cell-val" style={{ color: 'var(--text-main)' }}>
            {stats.num_nodes} nodes · Depth {stats.depth}
          </div>
        </div>
      </div>

      {/* Replay Simulation Button */}
      <button className="btn-primary" style={{ marginTop: '0.2rem' }} onClick={onReplay}>
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
          <polygon points="5 3 19 12 5 21 5 3" />
        </svg>
        <span>Replay GNN Propagation & Neural Forward Pass</span>
      </button>
    </div>
  )
}