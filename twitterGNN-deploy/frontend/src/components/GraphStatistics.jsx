import { useState } from 'react'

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

export default function GraphStatistics({ result, onReplay }) {
  const [showGating, setShowGating] = useState(false)
  if (!result) return null

  const s = result.statistics || {}
  const gate = result.explainability || {}
  const gates = gate.gate_values || {}
  const tdGates = Object.entries(gates).filter(([k]) => k.includes('.td_'))
  const buGates = Object.entries(gates).filter(([k]) => k.includes('.bu_'))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
      {/* 1. Compact 4-Cell Telemetry Row */}
      <div className="summary-strip">
        <div className="summary-card-cell">
          <div className="summary-card-cell-label">Cascade Size</div>
          <div className="summary-card-cell-val" style={{ color: 'var(--sky)' }}>
            {s.num_nodes ?? '—'} <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>nodes</span> · {s.num_edges ?? '—'} <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>links</span>
          </div>
        </div>

        <div className="summary-card-cell">
          <div className="summary-card-cell-label">Depth & Lifetime</div>
          <div className="summary-card-cell-val" style={{ color: 'var(--text-main)' }}>
            Depth {s.depth ?? '—'} · <span style={{ color: 'var(--text-muted)' }}>{formatDuration(s.cascade_duration)}</span>
          </div>
        </div>

        <div className="summary-card-cell">
          <div className="summary-card-cell-label">5-Fold Benchmark</div>
          <div className="summary-card-cell-val" style={{ color: 'var(--emerald)' }}>
            81.74% <span style={{ fontSize: '0.68rem', color: 'var(--text-dim)' }}>CV Acc (±1.58%)</span>
          </div>
        </div>

        <div className="summary-card-cell">
          <div className="summary-card-cell-label">Model Backbone</div>
          <div className="summary-card-cell-val" style={{ color: 'var(--violet)' }}>
            BiGCN + BiGAT <span style={{ fontSize: '0.68rem', color: 'var(--text-dim)' }}>ASAG</span>
          </div>
        </div>
      </div>

      {/* 2. Collapsible ASAG Gating Details */}
      <div style={{ background: 'rgba(2, 6, 23, 0.4)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-sm)', padding: '0.5rem 0.75rem' }}>
        <button
          onClick={() => setShowGating(v => !v)}
          style={{
            background: 'transparent',
            border: 'none',
            color: 'var(--text-muted)',
            fontSize: '0.72rem',
            fontWeight: 600,
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            width: '100%',
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" style={{ transform: showGating ? 'rotate(90deg)' : 'none', transition: 'transform 0.15s ease' }}>
              <polyline points="9 18 15 12 9 6" />
            </svg>
            ASAG Neural Layer Gating Telemetry
          </span>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.65rem', color: 'var(--sky)' }}>
            {showGating ? 'Hide Details' : 'View Layer Weights'}
          </span>
        </button>

        {showGating && (
          <div style={{ marginTop: '0.65rem', paddingTop: '0.55rem', borderTop: '1px solid var(--border-subtle)', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
            {/* Top-Down */}
            <div>
              <div style={{ fontSize: '0.62rem', fontWeight: 700, color: 'var(--sky)', textTransform: 'uppercase', marginBottom: '0.3rem' }}>
                Top-Down Layers
              </div>
              {tdGates.map(([name, val]) => {
                const pct = Math.min(Math.max(val * 100, 0), 100)
                const layerNum = name.split('td_gcn')[1] || '1'
                return (
                  <div className="asag-gate-row" key={name} style={{ marginBottom: '0.25rem' }}>
                    <span className="asag-gate-name" style={{ fontSize: '0.65rem' }}>Layer {layerNum}</span>
                    <div className="asag-gate-track" style={{ height: '4px' }}>
                      <div className="asag-gate-fill" style={{ width: `${pct}%`, background: 'linear-gradient(90deg, #0284c7, #38bdf8)' }} />
                    </div>
                    <span className="asag-gate-val" style={{ fontSize: '0.68rem' }}>{val.toFixed(3)}</span>
                  </div>
                )
              })}
            </div>

            {/* Bottom-Up */}
            <div>
              <div style={{ fontSize: '0.62rem', fontWeight: 700, color: 'var(--violet)', textTransform: 'uppercase', marginBottom: '0.3rem' }}>
                Bottom-Up Layers
              </div>
              {buGates.map(([name, val]) => {
                const pct = Math.min(Math.max(val * 100, 0), 100)
                const layerNum = name.split('bu_gcn')[1] || '1'
                return (
                  <div className="asag-gate-row" key={name} style={{ marginBottom: '0.25rem' }}>
                    <span className="asag-gate-name" style={{ fontSize: '0.65rem' }}>Layer {layerNum}</span>
                    <div className="asag-gate-track" style={{ height: '4px' }}>
                      <div className="asag-gate-fill" style={{ width: `${pct}%`, background: 'linear-gradient(90deg, #7c3aed, #a78bfa)' }} />
                    </div>
                    <span className="asag-gate-val" style={{ fontSize: '0.68rem' }}>{val.toFixed(3)}</span>
                  </div>
                )
              })}
            </div>
          </div>
        )}
      </div>

      {/* 3. Replay Button */}
      {onReplay && (
        <button className="btn-primary" onClick={onReplay} style={{ padding: '0.55rem 1rem', fontSize: '0.78rem' }}>
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <polygon points="5 3 19 12 5 21 5 3" />
          </svg>
          <span>Replay GNN Propagation & Neural Forward Pass</span>
        </button>
      )}
    </div>
  )
}