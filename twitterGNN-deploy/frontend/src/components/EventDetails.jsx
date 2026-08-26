const LABEL_COLORS = {
  'Non-Rumor':  { color: '#10b981' },
  'False Rumor':{ color: '#f43f5e' },
  'True Rumor': { color: '#38bdf8' },
  'Unverified': { color: '#f59e0b' },
}

export default function EventDetails({ meta, result }) {
  const data = result || meta

  if (!data) return (
    <div className="post-card-container">
      <div className="tweet-embed" style={{minHeight:'140px', display:'flex', alignItems:'center', justifyContent:'center'}}>
        <div className="tweet-text-placeholder">
          Select an event from the left panel to inspect the source tweet...
        </div>
      </div>
    </div>
  )

  const stats = data.statistics || {}
  const refColor = LABEL_COLORS[data.ground_truth_label]?.color || '#94a3b8'

  return (
    <div className="post-card-container">
      {/* 1. Tweet Post Card */}
      <div className="tweet-embed">
        <div className="tweet-meta-header">
          <div className="tweet-author">
            <div className="tweet-avatar">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
                <path d="M24 4.557c-.883.392-1.832.656-2.828.775 1.017-.609 1.798-1.574 2.165-2.724-.951.564-2.005.974-3.127 1.195-.897-.957-2.178-1.555-3.594-1.555-3.179 0-5.515 2.966-4.797 6.045-4.091-.205-7.719-2.165-10.148-5.144-1.29 2.213-.669 5.108 1.523 6.574-.806-.026-1.566-.247-2.229-.616-.054 2.281 1.581 4.415 3.949 4.89-.693.188-1.452.232-2.224.084.626 1.956 2.444 3.379 4.6 3.419-2.07 1.623-4.678 2.348-7.29 2.04 2.179 1.397 4.768 2.212 7.548 2.212 9.142 0 14.307-7.721 13.995-14.646.962-.695 1.797-1.562 2.457-2.549z"/>
              </svg>
            </div>
            <div>
              <div className="tweet-name">Source Post Root</div>
              <div className="tweet-handle">Tweet ID: {data.event_id}</div>
            </div>
          </div>
          <span className="dag-tensor-badge">768-D Semantic Input</span>
        </div>

        <div className="tweet-text-content">
          "{data.source_text || 'Source text not available'}"
        </div>
      </div>

      {/* 2. Key Metadata Cells */}
      <div className="meta-stats-row">
        <div className="meta-box">
          <div className="meta-box-label">Cascade Size</div>
          <div className="meta-box-val">{stats.num_nodes ?? '—'} <span style={{fontSize:'0.65rem', color:'var(--text-dim)'}}>nodes</span></div>
        </div>
        <div className="meta-box">
          <div className="meta-box-label">Max Depth</div>
          <div className="meta-box-val">{stats.depth ?? '—'} <span style={{fontSize:'0.65rem', color:'var(--text-dim)'}}>layers</span></div>
        </div>
        <div className="meta-box">
          <div className="meta-box-label">Connections</div>
          <div className="meta-box-val">{stats.num_edges ?? '—'} <span style={{fontSize:'0.65rem', color:'var(--text-dim)'}}>edges</span></div>
        </div>
        <div className="meta-box">
          <div className="meta-box-label">Benchmark</div>
          <div className="meta-box-val" style={{color:'var(--sky)'}}>Twitter16</div>
        </div>
      </div>

      {/* 3. Reference Label Strip */}
      <div className="reference-banner">
        <div className="ref-info">
          <span className="ref-title">Dataset Reference Ground-Truth</span>
          <span className="ref-sub">Stored label for post-inference evaluation</span>
        </div>
        <span
          className="ref-pill"
          style={{
            background: `${refColor}18`,
            color: refColor,
            border: `1px solid ${refColor}35`
          }}
        >
          {data.ground_truth_label}
        </span>
      </div>
    </div>
  )
}