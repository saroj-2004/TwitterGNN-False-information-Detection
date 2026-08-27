export default function ModelEvidence({ result }) {
  if (!result) return null

  const gate = result.explainability || {}
  const stats = result.statistics || {}
  const gates = gate.gate_values || {}

  const tdGates = Object.entries(gates).filter(([k]) => k.includes('.td_'))
  const buGates = Object.entries(gates).filter(([k]) => k.includes('.bu_'))

  return (
    <div className="evidence-content-block">
      {/* 1. ASAG Gate Values */}
      <div className="evidence-sub-card">
        <div className="evidence-sub-title">
          <span>ASAG Gate Allocation (GAT vs GCN)</span>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.6rem', color: 'var(--sky)' }}>g ∈ (0, 1)</span>
        </div>

        {gate.available && Object.keys(gates).length > 0 ? (
          <div>
            {tdGates.length > 0 && (
              <div style={{ marginBottom: '0.6rem' }}>
                <div style={{ fontSize: '0.62rem', fontWeight: 600, color: 'var(--sky)', textTransform: 'uppercase', marginBottom: '0.3rem' }}>
                  Top-Down Message Passing Layers
                </div>
                {tdGates.map(([name, val]) => {
                  const pct = Math.min(Math.max(val * 100, 0), 100)
                  const layerNum = name.split('td_gcn')[1] || '1'
                  return (
                    <div className="asag-gate-row" key={name}>
                      <span className="asag-gate-name">Layer {layerNum}</span>
                      <div className="asag-gate-track">
                        <div className="asag-gate-fill" style={{ width: `${pct}%`, background: 'linear-gradient(90deg, #0284c7, #38bdf8)' }} />
                      </div>
                      <span className="asag-gate-val">{val.toFixed(3)}</span>
                    </div>
                  )
                })}
              </div>
            )}

            {buGates.length > 0 && (
              <div>
                <div style={{ fontSize: '0.62rem', fontWeight: 600, color: 'var(--violet)', textTransform: 'uppercase', marginBottom: '0.3rem' }}>
                  Bottom-Up Message Passing Layers
                </div>
                {buGates.map(([name, val]) => {
                  const pct = Math.min(Math.max(val * 100, 0), 100)
                  const layerNum = name.split('bu_gcn')[1] || '1'
                  return (
                    <div className="asag-gate-row" key={name}>
                      <span className="asag-gate-name">Layer {layerNum}</span>
                      <div className="asag-gate-track">
                        <div className="asag-gate-fill" style={{ width: `${pct}%`, background: 'linear-gradient(90deg, #7c3aed, #a78bfa)' }} />
                      </div>
                      <span className="asag-gate-val">{val.toFixed(3)}</span>
                    </div>
                  )
                })}
              </div>
            )}

            <div style={{ fontSize: '0.62rem', color: 'var(--text-dim)', marginTop: '0.5rem', lineHeight: 1.5, padding: '0.45rem 0.6rem', background: 'rgba(255,255,255,0.02)', borderRadius: '4px', borderLeft: '2px solid var(--sky)' }}>
              <strong>Gate Interpretation:</strong> Gate values $g \rightarrow 1.0$ indicate the network favored <em>GAT selective attention</em> on pivotal replies; $g \rightarrow 0.0$ indicates <em>GCN symmetric degree averaging</em> was used to dampen retweet flooding.
            </div>
          </div>
        ) : (
          <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', fontStyle: 'italic' }}>
            ASAG gate telemetry not available for this forward pass.
          </div>
        )}
      </div>

      {/* 2. Global Cascade Signatures */}
      <div className="evidence-sub-card">
        <div className="evidence-sub-title">Whole-Cascade Global Features (12-D)</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '0.4rem' }}>
          <div style={{ padding: '0.45rem', background: 'rgba(2, 6, 23, 0.4)', borderRadius: '4px', border: '1px solid var(--border-subtle)' }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85rem', fontWeight: 700, color: 'var(--sky)' }}>{stats.num_nodes ?? '—'}</div>
            <div style={{ fontSize: '0.6rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>Cascade Size (Nodes)</div>
          </div>
          <div style={{ padding: '0.45rem', background: 'rgba(2, 6, 23, 0.4)', borderRadius: '4px', border: '1px solid var(--border-subtle)' }}>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85rem', fontWeight: 700, color: 'var(--sky)' }}>{stats.depth ?? '—'}</div>
            <div style={{ fontSize: '0.6rem', color: 'var(--text-dim)', textTransform: 'uppercase' }}>Max Tree Depth</div>
          </div>
        </div>
      </div>
    </div>
  )
}