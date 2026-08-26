function formatDuration(mins) {
  if (mins == null || mins === 0) return '0m'
  const totalM = Math.round(mins)
  const d = Math.floor(totalM / 1440)
  const h = Math.floor((totalM % 1440) / 60)
  const m = totalM % 60

  if (d > 0) return `${d}d ${h}h ${m}m`
  if (h > 0) return `${h}h ${m}m`
  return `${m}m`
}

export default function GraphStatistics({ result }) {
  if (!result) return null
  const s = result.statistics || {}

  const metrics = [
    { label: 'Nodes', val: s.num_nodes ?? '—', sub: 'Total vertices' },
    { label: 'Edges', val: s.num_edges ?? '—', sub: 'Cascade links' },
    { label: 'Tree Depth', val: s.depth ?? '—', sub: 'Max distance' },
    { label: 'Avg Branching', val: s.avg_branching ?? '—', sub: 'Degree ratio' },
    { label: 'Cascade Lifetime', val: formatDuration(s.cascade_duration), sub: s.cascade_duration ? `${s.cascade_duration.toFixed(1)}m` : '0m' },
    { label: 'GNN Backbone', val: 'HYBRID', sub: 'ASAG Blended' },
  ]

  return (
    <div style={{display:'flex', flexDirection:'column', gap:'0.85rem'}}>
      {/* Metrics Cells */}
      <div className="stats-metric-grid">
        {metrics.map(m => (
          <div className="metric-cell" key={m.label}>
            <div className="metric-cell-val">{m.val}</div>
            <div className="metric-cell-sub">{m.sub}</div>
            <div className="metric-cell-label">{m.label}</div>
          </div>
        ))}
      </div>

      {/* Dataset & Experiment Card */}
      <div className="evidence-sub-card">
        <div className="evidence-sub-title">Experiment Specifications</div>
        <div style={{display:'grid', gridTemplateColumns:'1fr 1fr', gap:'0.5rem', fontSize:'0.72rem'}}>
          <div style={{display:'flex', flexDirection:'column', gap:'0.1rem'}}>
            <span style={{fontSize:'0.6rem', color:'var(--text-dim)', textTransform:'uppercase'}}>Training Dataset</span>
            <span style={{fontWeight:600, color:'var(--sky)'}}>Twitter15 (5-Fold CV)</span>
          </div>
          <div style={{display:'flex', flexDirection:'column', gap:'0.1rem'}}>
            <span style={{fontSize:'0.6rem', color:'var(--text-dim)', textTransform:'uppercase'}}>Inference Target</span>
            <span style={{fontWeight:600, color:'var(--violet)'}}>Twitter16 (818 Cascades)</span>
          </div>
          <div style={{display:'flex', flexDirection:'column', gap:'0.1rem'}}>
            <span style={{fontSize:'0.6rem', color:'var(--text-dim)', textTransform:'uppercase'}}>CV Accuracy</span>
            <span style={{fontWeight:600, color:'var(--emerald)'}}>81.74% ± 1.58%</span>
          </div>
          <div style={{display:'flex', flexDirection:'column', gap:'0.1rem'}}>
            <span style={{fontSize:'0.6rem', color:'var(--text-dim)', textTransform:'uppercase'}}>Macro-F1 Score</span>
            <span style={{fontWeight:600, color:'var(--emerald)'}}>0.8179 ± 0.0158</span>
          </div>
        </div>
      </div>
    </div>
  )
}