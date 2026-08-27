const CLASS_THEMES = {
  'Non-Rumor': { color: '#10b981', gradient: 'linear-gradient(90deg, #059669, #10b981)' },
  'False Rumor': { color: '#f43f5e', gradient: 'linear-gradient(90deg, #e11d48, #f43f5e)' },
  'True Rumor': { color: '#38bdf8', gradient: 'linear-gradient(90deg, #0284c7, #38bdf8)' },
  'Unverified': { color: '#f59e0b', gradient: 'linear-gradient(90deg, #d97706, #f59e0b)' },
}

export default function ConfidenceChart({ result }) {
  if (!result) return null
  const probs = result.probabilities || {}

  return (
    <div className="conf-bars-container">
      {Object.entries(probs).map(([cls, prob]) => {
        const pct = (prob * 100).toFixed(1)
        const isTop = cls === result.prediction
        const theme = CLASS_THEMES[cls] || { color: '#94a3b8', gradient: '#94a3b8' }

        return (
          <div className="prob-meter-row" key={cls}>
            <div className="prob-meter-header">
              <span className={`prob-meter-name ${isTop ? 'highlighted' : ''}`}>
                {isTop && (
                  <span style={{ color: theme.color, fontSize: '0.65rem' }}>●</span>
                )}
                {cls}
              </span>
              <span className={`prob-meter-pct ${isTop ? 'highlighted' : ''}`}>
                {pct}%
              </span>
            </div>

            <div className="prob-track">
              <div
                className="prob-fill"
                style={{
                  width: `${pct}%`,
                  background: isTop ? theme.gradient : 'rgba(255, 255, 255, 0.1)',
                }}
              />
            </div>
          </div>
        )
      })}
    </div>
  )
}