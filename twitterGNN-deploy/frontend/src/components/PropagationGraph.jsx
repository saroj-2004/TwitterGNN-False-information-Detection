import { useEffect, useRef, useState, useCallback } from 'react'
import NodeInspector from './NodeInspector.jsx'

const PRED_COLORS = {
  'Non-Rumor': '#10b981',
  'False Rumor': '#f43f5e',
  'True Rumor': '#38bdf8',
  'Unverified': '#f59e0b',
}

export default function PropagationGraph({ result, replayTrigger }) {
  const svgRef = useRef(null)
  const [tooltip, setTooltip] = useState(null)
  const [selectedNode, setSelectedNode] = useState(null)
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [directionView, setDirectionView] = useState('both')

  const [isReplaying, setIsReplaying] = useState(false)
  const [replayDepthLimit, setReplayDepthLimit] = useState(999)
  const [activeMessageRound, setActiveMessageRound] = useState(-1)
  const [maxDepth, setMaxDepth] = useState(1)
  const [timelineProgress, setTimelineProgress] = useState(100)

  const nodes = result?.graph?.nodes || []
  const edges = result?.graph?.edges || []
  const predColor = PRED_COLORS[result?.prediction] || '#38bdf8'
  const sourceText = result?.source_text || ''

  useEffect(() => {
    if (nodes.length > 0) {
      const calculatedMaxDepth = Math.max(...nodes.map(n => n.depth), 1)
      setMaxDepth(calculatedMaxDepth)
      setReplayDepthLimit(calculatedMaxDepth)
      setTimelineProgress(100)
    }
  }, [result, nodes])

  const handleReplay = useCallback(async () => {
    if (isReplaying || nodes.length === 0) return
    setIsReplaying(true)
    setSelectedNode(null)
    setActiveMessageRound(-1)

    const maxD = Math.max(...nodes.map(n => n.depth), 1)
    for (let d = 0; d <= maxD; d++) {
      setReplayDepthLimit(d)
      setTimelineProgress(Math.round(((d + 1) / (maxD + 1)) * 100))
      await new Promise(resolve => setTimeout(resolve, 550))
    }
    setReplayDepthLimit(maxD)
    setTimelineProgress(100)
    setIsReplaying(false)
  }, [isReplaying, nodes])

  useEffect(() => {
    if (replayTrigger > 0) {
      handleReplay()
    }
  }, [replayTrigger, handleReplay])

  const handleMessagePassing = useCallback(async () => {
    if (isReplaying || nodes.length === 0) return
    setIsReplaying(true)
    setReplayDepthLimit(maxDepth)
    setTimelineProgress(100)

    const rounds = Math.min(maxDepth, 3)
    for (let r = 1; r <= rounds; r++) {
      setActiveMessageRound(r)
      await new Promise(resolve => setTimeout(resolve, 750))
    }
    setActiveMessageRound(-1)
    setIsReplaying(false)
  }, [isReplaying, nodes, maxDepth])

  const renderGraph = useCallback(() => {
    const svg = svgRef.current
    if (!svg || nodes.length === 0) return

    while (svg.firstChild) svg.removeChild(svg.firstChild)

    const W = svg.clientWidth || 700
    const H = svg.clientHeight || 480

    const childMap = {}
    const parentMap = {}
    nodes.forEach(n => { childMap[n.id] = []; parentMap[n.id] = null })
    edges.forEach(e => {
      if (childMap[e.source] !== undefined) childMap[e.source].push(e.target)
      if (parentMap[e.target] !== undefined) parentMap[e.target] = e.source
    })

    const byDepth = {}
    nodes.forEach(n => {
      const d = n.depth
      if (!byDepth[d]) byDepth[d] = []
      byDepth[d].push(n)
    })

    const pos = {}
    const layerH = Math.min(95, (H - 90) / (maxDepth + 1))
    Object.entries(byDepth).forEach(([d, layerNodes]) => {
      const count = layerNodes.length
      layerNodes.forEach((n, i) => {
        pos[n.id] = {
          x: W * 0.08 + (W * 0.84) * (i + 1) / (count + 1),
          y: 48 + parseInt(d) * layerH,
        }
      })
    })

    const mkEl = tag => document.createElementNS('http://www.w3.org/2000/svg', tag)
    const defs = mkEl('defs')

    // Top-down marker
    const markerTD = mkEl('marker')
    markerTD.setAttribute('id', 'arrow-td')
    markerTD.setAttribute('markerWidth', '6')
    markerTD.setAttribute('markerHeight', '6')
    markerTD.setAttribute('refX', '5')
    markerTD.setAttribute('refY', '3')
    markerTD.setAttribute('orient', 'auto')
    const mPathTD = mkEl('path')
    mPathTD.setAttribute('d', 'M0,0 L0,6 L6,3 z')
    mPathTD.setAttribute('fill', '#38bdf8')
    markerTD.appendChild(mPathTD)
    defs.appendChild(markerTD)

    // Bottom-up marker
    const markerBU = mkEl('marker')
    markerBU.setAttribute('id', 'arrow-bu')
    markerBU.setAttribute('markerWidth', '6')
    markerBU.setAttribute('markerHeight', '6')
    markerBU.setAttribute('refX', '1')
    markerBU.setAttribute('refY', '3')
    markerBU.setAttribute('orient', 'auto')
    const mPathBU = mkEl('path')
    mPathBU.setAttribute('d', 'M6,0 L6,6 L0,3 z')
    mPathBU.setAttribute('fill', '#818cf8')
    markerBU.appendChild(mPathBU)
    defs.appendChild(markerBU)

    // Glow filter
    const filter = mkEl('filter')
    filter.setAttribute('id', 'glow-source')
    const blur = mkEl('feGaussianBlur')
    blur.setAttribute('stdDeviation', '4')
    blur.setAttribute('result', 'coloredBlur')
    const feMerge = mkEl('feMerge')
    const ref1 = mkEl('feMergeNode')
    ref1.setAttribute('in', 'coloredBlur')
    const ref2 = mkEl('feMergeNode')
    ref2.setAttribute('in', 'SourceGraphic')
    feMerge.appendChild(ref1); feMerge.appendChild(ref2)
    filter.appendChild(blur); filter.appendChild(feMerge)
    defs.appendChild(filter)
    svg.appendChild(defs)

    // Render Edges
    const edgeGroup = mkEl('g')
    edges.forEach(e => {
      const sourceNode = nodes.find(n => n.id === e.source)
      const targetNode = nodes.find(n => n.id === e.target)
      if (!sourceNode || !targetNode || !pos[e.source] || !pos[e.target]) return

      if (sourceNode.depth > replayDepthLimit || targetNode.depth > replayDepthLimit) return

      const isRoundActive = activeMessageRound > 0 && (
        (directionView === 'td' && targetNode.depth === activeMessageRound) ||
        (directionView === 'bu' && sourceNode.depth === activeMessageRound - 1) ||
        (directionView === 'both' && (targetNode.depth === activeMessageRound || sourceNode.depth === activeMessageRound - 1))
      )

      const line = mkEl('line')
      line.setAttribute('x1', pos[e.source].x)
      line.setAttribute('y1', pos[e.source].y)
      line.setAttribute('x2', pos[e.target].x)
      line.setAttribute('y2', pos[e.target].y)

      if (isRoundActive) {
        line.setAttribute('stroke', '#38bdf8')
        line.setAttribute('stroke-width', '2.5')
        line.setAttribute('stroke-dasharray', '4,2')
      } else if (directionView === 'bu') {
        line.setAttribute('stroke', 'rgba(129, 140, 248, 0.4)')
        line.setAttribute('stroke-width', '1.5')
        line.setAttribute('marker-start', 'url(#arrow-bu)')
      } else if (directionView === 'td') {
        line.setAttribute('stroke', 'rgba(56, 189, 248, 0.4)')
        line.setAttribute('stroke-width', '1.5')
        line.setAttribute('marker-end', 'url(#arrow-td)')
      } else {
        line.setAttribute('stroke', 'rgba(148, 163, 184, 0.25)')
        line.setAttribute('stroke-width', '1.2')
        line.setAttribute('marker-end', 'url(#arrow-td)')
      }

      edgeGroup.appendChild(line)
    })
    svg.appendChild(edgeGroup)

    // Render Nodes
    const nodeGroup = mkEl('g')
    nodes.forEach(n => {
      if (!pos[n.id] || n.depth > replayDepthLimit) return

      const p = pos[n.id]
      const isSource = n.is_source
      const isSelected = selectedNode?.id === n.id
      const isRoundNode = activeMessageRound > 0 && n.depth === activeMessageRound

      const circle = mkEl('circle')
      circle.setAttribute('cx', p.x)
      circle.setAttribute('cy', p.y)

      const radius = isSource ? 14 : Math.max(5, 9 - n.depth)
      circle.setAttribute('r', isSelected ? radius + 4 : radius)

      if (isSource) {
        circle.setAttribute('fill', predColor)
        circle.setAttribute('stroke', '#ffffff')
        circle.setAttribute('stroke-width', isSelected ? '3' : '2')
        circle.setAttribute('filter', 'url(#glow-source)')
      } else if (isRoundNode) {
        circle.setAttribute('fill', '#38bdf8')
        circle.setAttribute('stroke', '#ffffff')
        circle.setAttribute('stroke-width', '2')
      } else {
        circle.setAttribute('fill', isSelected ? '#38bdf8' : 'rgba(56, 189, 248, 0.35)')
        circle.setAttribute('stroke', isSelected ? '#ffffff' : 'rgba(56, 189, 248, 0.7)')
        circle.setAttribute('stroke-width', isSelected ? '2' : '1')
      }

      circle.style.cursor = 'pointer'
      circle.style.transition = 'all 0.15s ease'

      circle.addEventListener('mouseenter', (ev) => {
        circle.setAttribute('r', (isSource ? 14 : Math.max(5, 9 - n.depth)) + 3)
        const rect = svg.getBoundingClientRect()
        setTooltip({
          x: ev.clientX - rect.left + 12,
          y: ev.clientY - rect.top - 10,
          node: n,
        })
      })

      circle.addEventListener('mouseleave', () => {
        circle.setAttribute('r', isSelected ? radius + 4 : radius)
        setTooltip(null)
      })

      circle.addEventListener('click', (ev) => {
        ev.stopPropagation()
        setSelectedNode(n)
      })

      nodeGroup.appendChild(circle)

      if (isSource) {
        const lbl = mkEl('text')
        lbl.setAttribute('x', p.x)
        lbl.setAttribute('y', p.y - 18)
        lbl.setAttribute('text-anchor', 'middle')
        lbl.setAttribute('fill', predColor)
        lbl.setAttribute('font-size', '10')
        lbl.setAttribute('font-family', 'var(--font-sans)')
        lbl.setAttribute('font-weight', '800')
        lbl.setAttribute('letter-spacing', '0.08em')
        lbl.textContent = 'SOURCE'
        nodeGroup.appendChild(lbl)
      }
    })
    svg.appendChild(nodeGroup)
  }, [nodes, edges, maxDepth, replayDepthLimit, activeMessageRound, directionView, selectedNode, predColor])

  useEffect(() => {
    renderGraph()
  }, [renderGraph, zoom, pan])

  const handleZoomIn = () => setZoom(z => Math.min(z + 0.2, 3))
  const handleZoomOut = () => setZoom(z => Math.max(z - 0.2, 0.3))
  const handleReset = () => { setZoom(1); setPan({ x: 0, y: 0 }); setSelectedNode(null) }

  if (nodes.length === 0) return (
    <div className="graph-canvas-frame" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-dim)', fontSize: '0.82rem' }}>
      No graph cascade data available
    </div>
  )

  return (
    <div className="graph-stage-wrapper">
      {/* Refined Toolbar */}
      <div className="graph-top-controls">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <span style={{ fontSize: '0.65rem', fontWeight: 600, color: 'var(--text-dim)', textTransform: 'uppercase' }}>Flow:</span>
          <div className="btn-group-pill">
            <button
              className={`pill-toggle-btn ${directionView === 'td' ? 'active' : ''}`}
              onClick={() => setDirectionView('td')}
            >
              Top-Down
            </button>
            <button
              className={`pill-toggle-btn ${directionView === 'bu' ? 'active' : ''}`}
              onClick={() => setDirectionView('bu')}
            >
              Bottom-Up
            </button>
            <button
              className={`pill-toggle-btn ${directionView === 'both' ? 'active' : ''}`}
              onClick={() => setDirectionView('both')}
            >
              Bidirectional
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <button className="action-btn-pill" onClick={handleReplay} disabled={isReplaying}>
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <polygon points="5 3 19 12 5 21 5 3" />
            </svg>
            <span>{isReplaying ? 'Replaying...' : 'Replay Cascade'}</span>
          </button>

          <button className="action-btn-pill" onClick={handleMessagePassing} disabled={isReplaying}>
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
            </svg>
            <span>Message Passing</span>
          </button>
        </div>
      </div>

      {/* Main Canvas Frame */}
      <div className="graph-canvas-frame" onClick={() => setSelectedNode(null)}>
        <svg
          ref={svgRef}
          className="graph-svg"
          style={{
            transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)`,
            transformOrigin: 'center center',
          }}
        />

        {/* Hover Tooltip */}
        {tooltip && (
          <div className="tooltip" style={{ left: tooltip.x, top: tooltip.y }}>
            <div style={{ fontWeight: 700, color: '#38bdf8', marginBottom: '0.2rem' }}>
              {tooltip.node.is_source ? '★ Source Root Node' : `Node #${tooltip.node.id}`}
            </div>
            <div>Tree Depth: <strong>{tooltip.node.depth}</strong></div>
            <div>Relative Delay: <strong>{tooltip.node.relative_time != null ? `${tooltip.node.relative_time}m` : '0.0m'}</strong></div>
            <div>Replies: <strong>{tooltip.node.out_degree ?? 0}</strong></div>
            <div style={{ fontSize: '0.6rem', color: 'var(--text-dim)', marginTop: '0.25rem', borderTop: '1px solid var(--border-subtle)', paddingTop: '0.2rem' }}>
              Click to inspect details
            </div>
          </div>
        )}

        {/* Node Inspector Drawer */}
        {selectedNode && (
          <div onClick={e => e.stopPropagation()}>
            <NodeInspector
              node={selectedNode}
              sourceText={sourceText}
              onClose={() => setSelectedNode(null)}
            />
          </div>
        )}

        {/* Zoom Controls */}
        <div className="canvas-zoom-stack">
          <button className="zoom-btn" onClick={handleZoomIn} title="Zoom in">+</button>
          <button className="zoom-btn" onClick={handleZoomOut} title="Zoom out">−</button>
          <button className="zoom-btn" onClick={handleReset} title="Reset view">⊙</button>
        </div>

        {/* Legend */}
        <div className="canvas-legend-box">
          <div className="legend-row">
            <span className="legend-dot-indicator" style={{ background: predColor, boxShadow: `0 0 6px ${predColor}` }} />
            <span>Source Claim</span>
          </div>
          <div className="legend-row">
            <span className="legend-dot-indicator" style={{ background: 'rgba(56, 189, 248, 0.7)' }} />
            <span>Reply / Comment</span>
          </div>
          <div style={{ color: 'var(--text-dim)', marginTop: '0.2rem', fontSize: '0.6rem', fontFamily: 'var(--font-mono)' }}>
            {nodes.length} nodes · Depth {maxDepth}
          </div>
        </div>
      </div>
    </div>
  )
}