import { useState, useEffect } from 'react'
import LoadingState from './LoadingState.jsx'
import ErrorState from './ErrorState.jsx'

const LABEL_COLORS = {
  'Non-Rumor':  '#10b981', 
  'False Rumor':'#f43f5e',
  'True Rumor': '#38bdf8', 
  'Unverified': '#f59e0b'
}

export default function EventSelector({ apiBase, onAnalyze, selectedId, setSelectedId, disabled, onReset }) {
  const [events, setEvents] = useState([])
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [demoLoading, setDemoLoading] = useState(false)

  useEffect(() => {
    fetch(`${apiBase}/api/events`)
      .then(r => { if (!r.ok) throw new Error('Failed to load events'); return r.json() })
      .then(d => { setEvents(d.events || []); setLoading(false) })
      .catch(e => { setError(e.message); setLoading(false) })
  }, [apiBase])

  const filtered = search.trim()
    ? events.filter(e =>
        e.event_id.includes(search.trim()) ||
        e.ground_truth_label.toLowerCase().includes(search.toLowerCase())
      )
    : events

  const selectedEvent = events.find(e => e.event_id === selectedId)

  const handleDemo = async (mode) => {
    setDemoLoading(true)
    try {
      const res = await fetch(`${apiBase}/api/events/random?mode=${mode}`)
      if (!res.ok) throw new Error('Failed to fetch demo event')
      const data = await res.json()
      setSelectedId(data.event_id)
      if (onAnalyze) {
        onAnalyze(data.event_id)
      }
    } catch(e) {
      console.error('Demo fetch error:', e)
    } finally {
      setDemoLoading(false)
    }
  }

  if (loading) return <LoadingState message="Loading benchmark index..." />
  if (error)   return <ErrorState message={error} />

  return (
    <div className="event-selector">
      {/* 1. Quick Test Controls */}
      <div>
        <div className="control-label">
          <span>Demo Controls</span>
          {demoLoading && <span style={{color:'var(--sky)', fontSize:'0.65rem'}}>Evaluating...</span>}
        </div>
        <div className="segmented-demo">
          <button className="seg-btn" onClick={() => handleDemo('any')} disabled={disabled||demoLoading} title="Select random event">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <rect x="2" y="2" width="20" height="20" rx="5" ry="5"/>
              <circle cx="8.5" cy="8.5" r="1.5"/>
              <circle cx="15.5" cy="15.5" r="1.5"/>
            </svg>
            <span>Random</span>
          </button>
          <button className="seg-btn correct" onClick={() => handleDemo('correct')} disabled={disabled||demoLoading} title="Demonstrate verified ground-truth match">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <polyline points="20 6 9 17 4 12"/>
            </svg>
            <span>Correct Ex.</span>
          </button>
          <button className="seg-btn mismatch" onClick={() => handleDemo('incorrect')} disabled={disabled||demoLoading} title="Demonstrate error or boundary case">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <line x1="18" y1="6" x2="6" y2="18"/>
              <line x1="6" y1="6" x2="18" y2="18"/>
            </svg>
            <span>Mismatch Ex.</span>
          </button>
        </div>
      </div>

      {/* 2. Search & Select Input */}
      <div>
        <div className="control-label">Search Event ID</div>
        <div className="input-with-icon">
          <svg className="input-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="11" cy="11" r="8"/>
            <line x1="21" y1="21" x2="16.65" y2="16.65"/>
          </svg>
          <input
            className="search-input"
            placeholder="Type ID or category..."
            value={search}
            onChange={e => setSearch(e.target.value)}
          />
        </div>
      </div>

      <div>
        <div className="control-label">
          <span>Select from Twitter16</span>
          <span style={{fontFamily:'var(--font-mono)', fontSize:'0.65rem', color:'var(--text-dim)'}}>
            {filtered.length} / {events.length}
          </span>
        </div>
        <div className="select-wrapper">
          <select
            id="event-select"
            value={selectedId || ''}
            onChange={e => setSelectedId(e.target.value)}
          >
            <option value="">— Choose an event ID —</option>
            {filtered.map(ev => (
              <option key={ev.event_id} value={ev.event_id}>{ev.event_id}</option>
            ))}
          </select>
          <svg className="select-chevron" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </div>
      </div>

      {/* 3. Reference Label Badge (If Selected) */}
      {selectedEvent && (
        <div className="reference-banner">
          <div className="ref-info">
            <span className="ref-title">Dataset Reference</span>
            <span className="ref-sub">Not provided to model</span>
          </div>
          <span
            className="ref-pill"
            style={{
              background: `${LABEL_COLORS[selectedEvent.ground_truth_label]}18`,
              color: LABEL_COLORS[selectedEvent.ground_truth_label],
              border: `1px solid ${LABEL_COLORS[selectedEvent.ground_truth_label]}35`
            }}
          >
            {selectedEvent.ground_truth_label}
          </span>
        </div>
      )}

      {/* 4. Action Buttons */}
      <div style={{display:'flex', flexDirection:'column', gap:'0.4rem', marginTop:'0.2rem'}}>
        <button
          id="btn-analyze"
          className="btn-primary"
          onClick={() => onAnalyze(selectedId)}
          disabled={disabled || !selectedId}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>
          </svg>
          <span>{disabled ? 'Executing Simulation...' : 'Run GNN Inference'}</span>
        </button>

        {selectedId && (
          <button className="btn-ghost" onClick={onReset} disabled={disabled}>
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>
              <path d="M3 3v5h5"/>
            </svg>
            <span>Reset View</span>
          </button>
        )}
      </div>
    </div>
  )
}