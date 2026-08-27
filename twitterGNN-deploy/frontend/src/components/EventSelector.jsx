import { useState, useEffect } from 'react'
import LoadingState from './LoadingState.jsx'
import ErrorState from './ErrorState.jsx'

const LABEL_COLORS = {
  'Non-Rumor': '#10b981',
  'False Rumor': '#f43f5e',
  'True Rumor': '#38bdf8',
  'Unverified': '#f59e0b'
}

export default function EventSelector({ apiBase, onAnalyze, selectedId, setSelectedId, disabled, onReset }) {
  const [events, setEvents] = useState([])
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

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

  if (loading) return <LoadingState message="Loading benchmark index..." />
  if (error) return <ErrorState message={error} />

  return (
    <div className="event-selector">


      {/* 2. Search & Select Input */}
      <div>
        <div className="control-label">Search Event ID</div>
        <div className="input-with-icon">
          <svg className="input-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="11" cy="11" r="8" />
            <line x1="21" y1="21" x2="16.65" y2="16.65" />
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
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.65rem', color: 'var(--text-dim)' }}>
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
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </div>
      </div>

      {/* 4. Action Buttons */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem', marginTop: '0.2rem' }}>
        <button
          id="btn-analyze"
          className="btn-primary"
          onClick={() => onAnalyze(selectedId)}
          disabled={disabled || !selectedId}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
          </svg>
          <span>{disabled ? 'Executing Simulation...' : 'Run GNN Inference'}</span>
        </button>

        {selectedId && (
          <button className="btn-ghost" onClick={onReset} disabled={disabled}>
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
              <path d="M3 3v5h5" />
            </svg>
            <span>Reset View</span>
          </button>
        )}
      </div>
    </div>
  )
}