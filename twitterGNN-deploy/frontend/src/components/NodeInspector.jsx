export default function NodeInspector({ node, sourceText, onClose }) {
  if (!node) return null

  const isSource = node.is_source

  return (
    <div className="node-inspector">
      <button className="ni-close" onClick={onClose} title="Close inspector">✕</button>
      <div className="ni-title">
        {isSource ? '★ Source Node' : '⬡ Propagation Node'}
      </div>

      <div className="ni-row">
        <div className="ni-label">Node ID</div>
        <div className="ni-value">#{node.id}</div>
      </div>

      <div className="ni-row">
        <div className="ni-label">Node Type</div>
        <div style={{ marginTop: '0.2rem' }}>
          <span className={`ni-tag ${isSource ? 'ni-tag-source' : 'ni-tag-prop'}`}>
            {isSource ? 'SOURCE ROOT' : 'REPLY / PROPAGATION'}
          </span>
        </div>
      </div>

      <div className="ni-row">
        <div className="ni-label">Tree Depth</div>
        <div className="ni-value">{node.depth}</div>
      </div>

      <div className="ni-row">
        <div className="ni-label">Relative Post Time</div>
        <div className="ni-value">{node.relative_time != null ? `${node.relative_time} min` : '0.0 min'}</div>
      </div>

      <div className="ni-row">
        <div className="ni-label">Out-Degree / Direct Replies</div>
        <div className="ni-value">{node.out_degree ?? 0}</div>
      </div>

      <div className="ni-row" style={{ marginTop: '0.75rem', paddingTop: '0.5rem', borderTop: '1px solid var(--border)' }}>
        <div className="ni-label">Structural Features</div>
        <div style={{ fontSize: '0.65rem', color: '#86efac', marginTop: '0.15rem' }}>
          ✓ 16-D Engineered Vector (Timing, Depth, Degree, Subtree, Response Delay)
        </div>
      </div>

      <div className="ni-row" style={{ marginTop: '0.5rem' }}>
        <div className="ni-label">Text Representation</div>
        {isSource ? (
          <div>
            <div style={{ fontSize: '0.65rem', color: '#93c5fd', marginTop: '0.15rem' }}>
              ✓ 768-D Twitter-RoBERTa (Mean Pooled)
            </div>
            <div className="ni-source-text" style={{ maxHeight: '110px', overflowY: 'auto', background: 'rgba(0,0,0,0.3)', padding: '0.4rem', borderRadius: '4px', marginTop: '0.3rem' }}>
              "{sourceText}"
            </div>
          </div>
        ) : (
          <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginTop: '0.15rem', fontStyle: 'italic' }}>
            Not available for reply node (Twitter15/16 dataset contains only source tweet text)
          </div>
        )}
      </div>
    </div>
  )
}