const PRED_CONFIG = {
  'Non-Rumor': { color: '#10b981', classKey: 'nonrumor' },
  'False Rumor': { color: '#f43f5e', classKey: 'falserumor' },
  'True Rumor': { color: '#38bdf8', classKey: 'truerumor' },
  'Unverified': { color: '#f59e0b', classKey: 'unverified' },
}

export default function PredictionCard({ result }) {
  if (!result) return null

  const cfg = PRED_CONFIG[result.prediction] || { color: '#94a3b8', classKey: 'truerumor' }
  const gtCfg = PRED_CONFIG[result.ground_truth_label] || { color: '#94a3b8' }
  const isMatch = result.prediction === result.ground_truth_label

  return (
    <div className="prediction-main-card">
      {/* Primary Hero Outcome */}
      <div className={`pred-hero ${cfg.classKey}`}>
        <div className="pred-badge-group">
          <span className="pred-eyebrow">Classified Output</span>
          <span className="pred-headline" style={{ color: cfg.color }}>
            {result.prediction}
          </span>
        </div>

        <div className="pred-conf-wrapper">
          <div className="pred-conf-number" style={{ color: cfg.color }}>
            {(result.confidence * 100).toFixed(1)}%
          </div>
          <div className="pred-conf-label">Confidence</div>
        </div>
      </div>

      {/* Dataset Ground-Truth Comparison Bar */}
      <div className="eval-comparison-bar">
        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <span style={{ fontSize: '0.62rem', fontWeight: 600, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Ground-Truth
          </span>
          <span style={{ fontSize: '0.82rem', fontWeight: 700, color: gtCfg.color, marginTop: '0.1rem' }}>
            {result.ground_truth_label}
          </span>
        </div>

        <span className={`eval-tag ${isMatch ? 'match' : 'mismatch'}`}>
          {isMatch ? (
            <>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                <polyline points="20 6 9 17 4 12" />
              </svg>
              <span>Verified Match</span>
            </>
          ) : (
            <>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
              <span>Evaluation Mismatch</span>
            </>
          )}
        </span>
      </div>
    </div>
  )
}